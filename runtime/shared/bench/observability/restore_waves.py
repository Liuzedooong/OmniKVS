"""Bounded GPU frame staging for a complete GG cache restore."""

from dataclasses import dataclass, replace
import time


_FRAME_ALIGNMENT = 8


@dataclass(frozen=True)
class _Target:
    rows: object
    layers: tuple


@dataclass
class _Frame:
    source: object
    targets: list

    @property
    def bytes(self):
        return self.source.value.numel() * self.source.value.element_size()


def _waves(frames, budget):
    """Lay out unique encoded inputs in a reusable, aligned workspace."""
    if budget <= 0:
        raise ValueError("no bytes remain for restore inputs after decode scratch")
    wave = []
    end = 0
    for frame in frames:
        start = (end + _FRAME_ALIGNMENT - 1) // _FRAME_ALIGNMENT * _FRAME_ALIGNMENT
        if start + frame.bytes > budget:
            if not wave or frame.bytes > budget:
                raise ValueError("one restore frame exceeds the wave credit")
            yield wave, end
            wave = []
            start = 0
        wave.append((frame, start))
        end = start + frame.bytes
    if wave:
        yield wave, end


def _plan(v9, resolved, prepared, layer_count):
    transfers = []
    for transfer in resolved:
        if transfer.is_draft:
            raise ValueError("restore waves do not support draft transfers")
        mapping = tuple(
            transfer.layer_mapper(layer) if transfer.layer_mapper else layer
            for layer in range(layer_count)
        )
        layers = tuple(layer for layer in mapping if layer is not None)
        if not layers:
            raise ValueError("restore wave transfer maps no layers")
        first = next(index for index, layer in enumerate(mapping) if layer is not None)
        transfers.append((first, transfer, layers))

    # The two native Mamba destinations can share one encoded read and workspace
    # slice. Retain both sets of destination indices for scatter.
    frames = {}
    raw_peak = 0
    for _, transfer, layers in sorted(transfers, key=lambda item: item[0]):
        for group in v9.rows_for(transfer.host_pool, transfer.host_indices,
                                 transfer.device_pool, transfer.device_indices):
            if not group.slots:
                continue
            local_layers = tuple(
                layer for layer in layers
                if 0 <= layer - group.first_layer < len(group.layers)
            )
            if not local_layers:
                raise RuntimeError("restore frame has no native scatter targets")
            for layer in local_layers:
                dest = (group.layers[layer] if group.page_size > 1
                        else group.layers[layer - group.first_layer])
                raw_peak = max(raw_peak,
                               dest[0].numel() * dest.element_size() * group.page_size)
            for offset, slot in enumerate(group.slots):
                key = v9.frame_key(group, slot)
                source = prepared.get(key)
                if source is None or source.representation not in ("int4", "raw_exact"):
                    raise RuntimeError("wave input is not a validated GG frame")
                begin = offset * group.page_size
                indices = group.device_indices[begin:begin + group.page_size]
                if len(indices) != group.page_size:
                    raise RuntimeError("restore wave changed a native destination span")
                frame = frames.setdefault(key, _Frame(source, []))
                frame.targets.append(_Target(
                    replace(group, slots=[slot], device_indices=indices), local_layers
                ))
    if not frames or set(frames) != set(prepared):
        raise RuntimeError("native wave sources differ from the prepared restore")
    return list(frames.values()), raw_peak


def upload_waves(owner, engine, transfers, start_event, layer_count,
                 on_layer_done, window_bytes):
    """Scatter every frame to its native destination before publishing readiness.

    The first implementation serializes windows on the native transfer stream.
    Each next use of the encoded workspace follows a completed scatter fence.
    The wrapper retains responsibility for RestorePlan begin, failure and reap.
    """
    import torch
    import rev9_async_host as v9

    tickets = tuple(owner.active.values())
    if v9.MODE != "GG" or len(tickets) != 1 or window_bytes <= 0:
        raise ValueError("bounded restore requires one active GG ticket")
    prepared = tickets[0].future.result()
    stream = engine.host_to_device_stream
    submitted = time.perf_counter()
    copy_intervals = []

    with engine._submission(transfers, stream, "rev9_restore_waves", start_event) as (
        resolved, completion
    ):
        try:
            frames, raw_peak = _plan(v9, resolved, prepared, layer_count)
            waves = list(_waves(frames, window_bytes - raw_peak))
            input_peak = max(size for _, size in waves)
            device = frames[0].targets[0].rows.device_indices.device
            workspace = torch.empty(input_peak, dtype=torch.uint8, device=device)
            for wave, _ in waves:
                copied = []
                begin = v9.event(stream, timing=True)
                for frame, offset in wave:
                    source = frame.source.value
                    frame_buffer = workspace.narrow(0, offset, frame.bytes).view(source.dtype)
                    frame_buffer.copy_(source.view(-1), non_blocking=True)
                    batch = frame_buffer.unsqueeze(0)
                    owner._rev15_repr[batch.data_ptr()] = frame.source.representation
                    copied.append((frame, batch))
                copy_intervals.append((begin, v9.event(stream, timing=True)))
                for frame, batch in copied:
                    for target in frame.targets:
                        for lid in target.layers:
                            owner.scatter(target.rows, lid, [batch])
                # The workspace can alias the preceding wave only after all of
                # its decode/scatter operations on the native stream complete.
                v9.event(stream).synchronize()
                owner._rev15_repr.clear()
            if on_layer_done is not None:
                for layer in range(layer_count):
                    on_layer_done(layer)
        except BaseException:
            stream.synchronize()
            raise

    owner.active.clear()
    metadata = {
        "rids": [tickets[0].key[0]],
        "frames": len(frames),
        "layers": layer_count,
        "h2d_bytes": sum(frame.bytes for frame in frames),
        "submit_cpu_ms": (time.perf_counter() - submitted) * 1000,
        "restore_waves": len(waves),
        "wave_input_workspace_bytes": input_peak,
        "wave_decode_scratch_bound_bytes": raw_peak,
        "wave_cap_bytes": window_bytes,
    }
    owner.inflight.append((completion, copy_intervals, tickets, metadata))
    v9.trace(event="rev9_restore_submitted", mode=v9.MODE, **metadata)
    return completion
