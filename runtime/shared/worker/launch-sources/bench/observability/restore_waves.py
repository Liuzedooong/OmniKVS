"""Bounded GPU frame staging for a complete GG cache restore."""

from dataclasses import dataclass, replace
import time


_FRAME_ALIGNMENT = 8


@dataclass(frozen=True)
class _Target:
    rows: object
    layers: tuple
    group: object
    first_token: int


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
                    replace(group, slots=[slot], device_indices=indices), local_layers, group, begin
                ))
    if not frames or set(frames) != set(prepared):
        raise RuntimeError("native wave sources differ from the prepared restore")
    return list(frames.values()), raw_peak


def _direct_kv_target(frame, torch, layout):
    if len(frame.targets) != 1 or frame.source.representation != "int4":
        return None
    target = frame.targets[0]
    group = target.group
    if (group.code != 1 or group.page_size != 256 or group.dtype != torch.bfloat16
            or frame.source.value.dtype != torch.uint8 or frame.bytes % _FRAME_ALIGNMENT
            or not group.device_indices.is_contiguous()
            or group.device_indices.dtype != torch.int64
            or frame.bytes != layout(group.raw_bytes, 1).encoded_bytes):
        return None
    for lid in target.layers:
        dest = group.layers[lid]
        width = dest[0].numel()
        if (not dest.is_contiguous() or dest.dtype != torch.bfloat16
                or width % 256
                or (lid - group.first_layer + 1) * group.page_size * width * 2 > group.raw_bytes):
            return None
    return target


def _scatter_wave(owner, workspace, copied, torch, hq):
    """Batch only consecutive frames from the same native allocation/transfer."""
    from kv_direct import scatter

    direct_frames = direct_launches = legacy_calls = 0
    index = 0
    # Validate the native layout once per K/V group, not once per page.
    checked_groups = {}
    while index < len(copied):
        frame, batch, offset = copied[index]
        target = frame.targets[0]
        group = target.group
        key = (id(group), frame.source.representation, frame.source.value.dtype, frame.bytes)
        if key not in checked_groups:
            checked_groups[key] = hq and _direct_kv_target(frame, torch, hq.layout) is not None
        if not checked_groups[key] or len(frame.targets) != 1:
            for fallback in frame.targets:
                for lid in fallback.layers:
                    owner.scatter(fallback.rows, lid, [batch])
                    legacy_calls += 1
            index += 1
            continue

        stride = frame.bytes
        end = index + 1
        while end < len(copied):
            following, _, next_offset = copied[end]
            distance = end - index
            if (len(following.targets) != 1 or following.targets[0].group is not group
                    or following.targets[0].first_token != target.first_token + distance * group.page_size
                    or next_offset != offset + distance * stride
                    or following.bytes != stride
                    or following.source.representation != "int4"
                    or following.source.value.dtype != torch.uint8):
                break
            end += 1
        scatter(workspace, offset, end - index, stride, group, target.layers, target.first_token)
        direct_frames += end - index
        direct_launches += len(target.layers)
        index = end
    return direct_frames, direct_launches, legacy_calls


def _copy_spans(workspace, wave):
    """Merge only physically adjacent host views within the same live allocation."""
    import torch

    start = 0
    copies = 0
    while start < len(wave):
        frame, offset = wave[start]
        source = frame.source.value
        if source.device.type != 'cpu' or not source.is_contiguous():
            raise ValueError('invalid restore frame source')
        owner = source.untyped_storage()
        base = owner.data_ptr()
        first = source.data_ptr()
        size = frame.bytes
        end = start + 1
        while end < len(wave):
            other, next_offset = wave[end]
            value = other.source.value
            if (next_offset != offset + size or value.dtype != source.dtype
                    or value.data_ptr() != first + size or not value.is_contiguous()
                    or value.untyped_storage().data_ptr() != base):
                break
            size += other.bytes
            end += 1
        if first < base or first + size > base + owner.nbytes():
            raise RuntimeError('restore run exceeds its owning allocation')
        block = source.as_strided((size // source.element_size(),), (1,))
        workspace.narrow(0, offset, size).copy_(block.view(torch.uint8), non_blocking=True)
        copies += 1
        start = end
    return copies


COMPACT_INPUT_CAP = 22417408


def _plan_runs(frames, torch, hq):
    runs, fallback, eligible, tables = [], [], {}, {}
    for frame in frames:
        target = frame.targets[0]
        group = target.group
        key = (id(group), target.layers, len(frame.targets), frame.source.representation,
               frame.source.value.dtype, frame.bytes)
        if key not in eligible:
            good = bool(hq and _direct_kv_target(frame, torch, hq.layout))
            if good:
                layers = target.layers
                widths = {group.layers[i][0].numel() for i in layers}
                good = (len(widths) == 1 and tuple(layers) == tuple(range(layers[0], layers[-1] + 1)))
            eligible[key] = good
        src = frame.source.value
        if not (eligible[key] and src.device.type == 'cpu' and src.is_contiguous()):
            fallback.append(frame)
            continue
        if key not in tables:
            tables[key] = tuple(group.layers[lid].data_ptr() for lid in target.layers)
        if runs:
            prev_key, prev, storage, n = runs[-1]
            if (prev_key == key and target.first_token == prev.targets[0].first_token + n * group.page_size
                    and src.data_ptr() == prev.source.value.data_ptr() + n * frame.bytes
                    and src.untyped_storage().data_ptr() == storage):
                runs[-1] = (key, prev, storage, n + 1)
                continue
        runs.append((key, frame, src.untyped_storage().data_ptr(), 1))
    return runs, fallback, tables


def upload_waves(owner, engine, transfers, start_event, layer_count, on_layer_done, window_bytes):
    import torch
    import rev9_async_host as v9
    from natural_pressure import hq_service
    from kv_direct import scatter_layers

    tickets = tuple(owner.active.values())
    if v9.MODE != 'GG' or len(tickets) != 1 or window_bytes <= 0:
        raise ValueError('expected a bounded GG restore ticket')
    prepared = tickets[0].future.result()
    stream = engine.host_to_device_stream
    submitted = time.perf_counter()
    intervals = []
    direct_n = grid_n = legacy = copies = 0
    hq = hq_service if v9.decode_range_batch is hq_service.decode_range else None
    with engine._submission(transfers, stream, 'rev9_span_z', start_event) as (resolved, completion):
        copy_stream = None
        try:
            frames, raw_peak = _plan(v9, resolved, prepared, layer_count)
            runs, fallback, addresses = _plan_runs(frames, torch, hq)
            descriptor = sum(len(t) * 8 for t in addresses.values())
            cap = min(window_bytes - raw_peak, COMPACT_INPUT_CAP)
            # Allocate only useful storage, including a shared GPU-resident address table.
            budget = cap - descriptor
            fallback_waves = list(_waves(fallback, budget))
            halves = 2
            batch_limit = {key: min(n, budget // (halves * frame.bytes)) for key, frame, _, n in runs}
            if any(b < 1 for b in batch_limit.values()):
                halves = 1
            slot = max((min(n, budget // (halves * f.bytes)) * f.bytes for _, f, _, n in runs), default=0)
            if any(f.bytes > slot for _, f, _, _ in runs):
                raise ValueError('one encoded frame exceeds shared workspace')
            payload = max(halves * slot, max((b for _, b in fallback_waves), default=0))
            if descriptor + payload > cap or cap <= 0:
                raise ValueError('span workspace exceeds measured cap')
            device = frames[0].targets[0].group.device_indices.device
            raw_workspace = torch.empty(descriptor + payload, dtype=torch.uint8, device=device)
            raw_workspace.record_stream(stream)
            workspace = raw_workspace.narrow(0, descriptor, payload)
            offset = 0
            tables = {}
            if descriptor:
                host_ptrs = torch.tensor([ptr for vals in addresses.values() for ptr in vals],
                                         dtype=torch.int64, pin_memory=True)
                table_all = raw_workspace.narrow(0, 0, descriptor).view(torch.int64)
                begin = v9.event(stream, timing=True)
                table_all.copy_(host_ptrs, non_blocking=True)
                intervals.append((begin, v9.event(stream, timing=True)))
                for key, vals in addresses.items():
                    tables[key] = table_all.narrow(0, offset, len(vals))
                    offset += len(vals)
            for wave, _ in fallback_waves:
                begin = v9.event(stream, timing=True)
                copies += _copy_spans(workspace, wave)
                intervals.append((begin, v9.event(stream, timing=True)))
                staged = []
                for f, at in wave:
                    item = workspace.narrow(0, at, f.bytes).view(f.source.value.dtype).unsqueeze(0)
                    owner._rev15_repr[item.data_ptr()] = f.source.representation
                    staged.append((f, item, at))
                n, kernels, old = _scatter_wave(owner, workspace, staged, torch, hq)
                direct_n += n
                legacy += old
                grid_n += kernels
                owner._rev15_repr.clear()
            if runs:
                # Finish legacy writes before reusing their workspace as an input ring.
                copy_stream = torch.cuda.Stream(device=device) if halves == 2 else stream
                copy_stream.wait_stream(stream)
                raw_workspace.record_stream(copy_stream)
                ready = [torch.cuda.Event() for _ in range(halves)]
                consumed = [torch.cuda.Event() for _ in range(halves)]
            sequence = 0
            for key, f, storage, n in runs:
                target = f.targets[0]
                step = slot // f.bytes
                src = f.source.value
                if src.data_ptr() - storage + n * f.bytes > src.untyped_storage().nbytes():
                    raise RuntimeError('combined read exceeds native pinned source')
                contiguous = src.as_strided((n * f.bytes,), (1,))
                for first in range(0, n, step):
                    count = min(step, n - first)
                    ix = sequence % halves
                    stage = workspace.narrow(0, ix * slot, count * f.bytes)
                    with torch.cuda.stream(copy_stream):
                        if sequence >= halves:
                            copy_stream.wait_event(consumed[ix])
                        begin = v9.event(copy_stream, timing=True)
                        stage.copy_(contiguous.narrow(0, first * f.bytes, count * f.bytes), non_blocking=True)
                        end = v9.event(copy_stream, timing=True)
                        intervals.append((begin, end))
                        ready[ix].record(copy_stream)
                    stream.wait_event(ready[ix])
                    scatter_layers(stage, tables[key], target.group, target.layers, count, f.bytes,
                                   target.first_token + first * target.group.page_size)
                    consumed[ix].record(stream)
                    sequence += 1
                    grid_n += 1
                    copies += 1
                    direct_n += count
            if on_layer_done:
                for layer in range(layer_count):
                    on_layer_done(layer)
        except BaseException:
            if copy_stream is not None:
                copy_stream.synchronize()
            stream.synchronize()
            raise
    owner.active.clear()
    logical = sum(f.bytes for f in frames)
    metadata = dict(rids=[tickets[0].key[0]], frames=len(frames), layers=layer_count,
                    h2d_bytes=logical + descriptor, logical_frame_bytes=logical, descriptor_bytes=descriptor,
                    submit_cpu_ms=(time.perf_counter()-submitted)*1000,
                    bulk_copy_calls=copies, span_z_runs=len(runs), span_z_waves=sequence,
                    span_z_buffers=halves, span_z_host_table_bytes=descriptor,
                    restore_waves=len(fallback_waves)+sequence, wave_input_workspace_bytes=descriptor+payload,
                    wave_decode_scratch_bound_bytes=raw_peak, wave_cap_bytes=window_bytes,
                    direct_kv_frames=direct_n, direct_kv_launches=grid_n, legacy_scatter_calls=legacy)
    owner.inflight.append((completion, intervals, tickets, metadata))
    v9.trace(event='rev9_restore_submitted', mode=v9.MODE, **metadata)
    return completion
