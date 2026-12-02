"""Opt-in async HiCache transfers for the Qwen MHA + Mamba direct Host pools.

The scheduler owns all radix-tree mutations. A single backup worker processes
native write ACKs in order. Restore preparation completes before load-back is
committed, so forward never waits on an event that has yet to be recorded.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import groupby
import os
from pathlib import Path
import time

import torch

from rev3_host_compressed_pool import trace
import rev4_host_int4_paths as base
from rev9_int4_gpu import decode_range_batch
from rev9_int4_range import RangeDecoder

MIB = 1024**2
SUPPORTED = (base.OptimizedMHAHost, base.OptimizedMambaHost)
MODE = os.environ.get("REV9_CODEC", "GG")
WRITE_CREDITS = int(os.environ.get("REV9_WRITE_CREDITS", "64"))
RESTORE_CREDITS = int(os.environ.get("REV9_RESTORE_CREDITS", "4"))
RESTORE_BYTES = int(os.environ.get("REV9_RESTORE_MB", "768")) * MIB
EARLY_BYTES = int(os.environ.get("REV9_EARLY_RESTORE_MB", "0")) * MIB
BACKUP_BYTES = int(os.environ.get("REV9_BACKUP_MB", "384")) * MIB
CPU_DELAY = float(os.environ.get("REV9_TEST_BACKUP_DELAY_S", "0"))
RESTORE_DELAY = float(os.environ.get("REV9_TEST_RESTORE_DELAY_S", "0"))
PROFILE_STOP_FILE = os.environ.get("REV9_TEST_PROFILE_STOP_FILE")
BAD_CRC_RID = os.environ.get("REV9_TEST_BAD_CRC_RID")


def profile_range(name):
    if PROFILE_STOP_FILE:
        return torch.cuda.nvtx.range(name)
    return nullcontext()


def event(stream=None, *, timing=False):
    result = torch.cuda.Event(enable_timing=timing)
    result.record(stream)
    return result


@dataclass
class Rows:
    host: torch.Tensor
    layers: list
    slots: list[int]
    device_indices: torch.Tensor | None
    raw_bytes: int
    code: int
    page_size: int
    first_layer: int = 0

    @property
    def dtype(self):
        return self.layers[0].dtype if self.layers else (
            torch.float32 if self.code == 2 else torch.bfloat16
        )


def rows_for(pool, host_indices, device_pool=None, device_indices=None):
    if host_indices.is_cuda:
        raise RuntimeError("Rev9 direct transfers require CPU Host IDs")
    if isinstance(pool, base.OptimizedMHAHost):
        size = pool.page_size
        if len(host_indices) % size:
            raise ValueError("partial KV page in Rev9 transfer")
        slots = [i // size for i in host_indices[::size].tolist()]
        first = getattr(device_pool, "start_layer", 0)
        return [
            Rows(host, [] if device_pool is None else buffers, slots,
                 device_indices, pool._page_raw_bytes, 1, size, first)
            for host, buffers in (
                (pool.k_buffer, None if device_pool is None else device_pool.k_buffer),
                (pool.v_buffer, None if device_pool is None else device_pool.v_buffer),
            )
        ]
    if not isinstance(pool, base.OptimizedMambaHost):
        raise TypeError(type(pool))
    slots = host_indices.tolist()
    cache = None if device_pool is None else device_pool.mamba_cache
    groups = [
        Rows(pool.temporal_buffer, [] if cache is None else cache.temporal,
             slots, device_indices, pool._raw_temporal_bytes, 2, 1)
    ]
    groups.extend(
        Rows(buf, [] if cache is None else cache.conv[i], slots, device_indices,
             pool._conv_raw_bytes[i], 0, 1)
        for i, buf in enumerate(pool.conv_buffer)
    )
    return groups


def frame_key(group, slot):
    return group.host[slot].data_ptr()


class Backup:
    """One preallocated pinned slab, held until both D2H and CPU sealing finish."""

    def __init__(self, device):
        self.device = torch.device(device)
        self.slab = torch.empty(BACKUP_BYTES, dtype=torch.uint8, pin_memory=True)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rev9-backup")
        self.capture_state = "idle"

    def submit(self, engine, transfers):
        from sglang.srt.mem_cache.l2_transfer import TransferCompletion

        if PROFILE_STOP_FILE and self.capture_state == "idle":
            torch.cuda.profiler.start()
            self.capture_state = "started"
        submitted = time.perf_counter()
        producer = event()
        ticket = self.executor.submit(self.run, engine, transfers, producer, submitted)
        trace(event="rev9_backup_submitted", mode=MODE,
              submit_cpu_ms=(time.perf_counter() - submitted) * 1000)
        return TransferCompletion(producer, FutureAck(ticket), False)

    def run(self, engine, transfers, producer, submitted):
        queue_ms = (time.perf_counter() - submitted) * 1000
        stream = engine.device_to_host_stream
        with torch.cuda.device(self.device), torch.cuda.stream(stream):
            stream.wait_event(producer)
            for transfer in engine._prepare_transfers(transfers):
                for group in rows_for(transfer.host_pool, transfer.host_indices,
                                      transfer.device_pool, transfer.device_indices):
                    self.write_rows(transfer.host_pool, group, stream)
        trace(event="rev9_host_ready", mode=MODE, queue_ms=queue_ms,
              source_held_ms=(time.perf_counter() - submitted) * 1000)

    def write_rows(self, pool, group, stream):
        item_bytes = (group.host[0].numel() if MODE == "GG" and group.code
                      else group.raw_bytes)
        batch = min(8 if group.page_size > 1 else 4, BACKUP_BYTES // item_bytes)
        if batch < 1:
            raise ValueError("one state exceeds the Rev9 backup slab")
        for start in range(0, len(group.slots), batch):
            slots = group.slots[start:start + batch]
            n = len(slots)
            indices = group.device_indices[
                start * group.page_size:(start + n) * group.page_size
            ].to(self.device, dtype=torch.long, non_blocking=True)
            begin = event(stream, timing=True)
            raw = torch.stack([
                layer.index_select(0, indices).reshape(n, -1)
                for layer in group.layers
            ], dim=1).reshape(n, -1)
            source = raw
            if MODE == "GG" and group.code:
                source = torch.empty((n, item_bytes), device=self.device, dtype=torch.uint8)
                base.gpu4.encode_batch(raw, source)
            encoded = event(stream, timing=True)
            stage = self.slab[:n * item_bytes].view(source.dtype).reshape(source.shape)
            with profile_range("rev9_backup_d2h"):
                stage.copy_(source, non_blocking=True)
            copied = event(stream, timing=True)
            copied.synchronize()
            if CPU_DELAY:
                time.sleep(CPU_DELAY)
            start_cpu = time.perf_counter()
            codec_ms = crc_ms = 0.0
            if group.code:
                dests = [group.host[slot] for slot in slots]
                if MODE == "GG":
                    for dst, src in zip(dests, stage):
                        dst.copy_(src)
                    stats = pool.codec.seal_many([
                        (dst.data_ptr(), group.raw_bytes, group.code) for dst in dests
                    ])
                else:
                    stats = pool.codec.encode_many([
                        (src.data_ptr(), dst.data_ptr(), group.raw_bytes, group.code)
                        for src, dst in zip(stage, dests)
                    ])
                codec_ms = stats["kernel_s"] * 1000
                crc_ms = stats["crc_s"] * 1000
            else:
                for i, slot in enumerate(slots):
                    group.host[slot].copy_(stage[i].reshape(group.host[slot].shape))
            trace(event="rev9_backup_chunk", mode=MODE, count=n, dtype_code=group.code,
                  raw_bytes=n * group.raw_bytes, d2h_bytes=n * item_bytes,
                  gather_encode_ms=begin.elapsed_time(encoded),
                  d2h_ms=encoded.elapsed_time(copied),
                  cpu_encode_ms=codec_ms, crc_ms=crc_ms,
                  host_encode_seal_ms=(time.perf_counter() - start_cpu) * 1000)


class FutureAck:
    def __init__(self, ticket):
        self.ticket = ticket

    def query(self):
        if not self.ticket.done():
            return False
        self.ticket.result()
        return True

    def synchronize(self):
        self.ticket.result()


@dataclass
class Preparation:
    key: tuple
    anchor: int
    pin: object
    future: object
    bytes: int
    early_bytes: int
    touched_at: float


class Restore:
    """Reserve Host frames through validation and native load-back admission."""

    def __init__(self, device):
        self.copy_stream = torch.cuda.Stream(device=device)
        self.device = device
        self.device_index = torch.cuda.current_device()
        self.early_stream = torch.cuda.Stream(device=device) if EARLY_BYTES else None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rev9-restore")
        self.pending = {}
        self.active = {}
        self.inflight = []
        self.used = 0
        self.early_used = 0
        self.deferred = 0
        self.peak = 0

    def collect(self, tree, anchor):
        kv, aux = tree.tree_core.build_load_back_spec(anchor)
        group = tree.cache_controller.mem_pool_host
        frames = {}
        for transfer in [kv, *(t for ts in aux.values() for t in ts)]:
            pool = group.entry_map[transfer.name].host_pool
            for rows in rows_for(pool, transfer.host_indices):
                for slot in rows.slots:
                    key = frame_key(rows, slot)
                    frames[key] = (pool, rows, slot)
        return frames

    def prepare(self, frames, early_bytes=0, inject_crc_failure=False):
        start = time.perf_counter()
        verified = {}
        corrupt_copy = None
        for key, (pool, rows, slot) in frames.items():
            if rows.code:
                if inject_crc_failure and corrupt_copy is None:
                    # Mutate a private frame so fault injection cannot damage
                    # cache contents used by another request.
                    corrupt_copy = rows.host[slot].clone()
                    corrupt_copy[4096] ^= 1
                    key = corrupt_copy.data_ptr()
                verified.setdefault(pool, []).append((key, rows.raw_bytes, rows.code))
        for pool, items in verified.items():
            pool.codec.check_many(items)
        crc_ms = (time.perf_counter() - start) * 1000
        if RESTORE_DELAY:
            time.sleep(RESTORE_DELAY)
        prepared = self.early_decode(frames, early_bytes) if early_bytes else {}
        if MODE == "CC":
            decoders = {pool: RangeDecoder(pool.codec, threads=pool.codec.threads)
                        for pool in verified}
            for key, (pool, rows, slot) in frames.items():
                if not rows.code:
                    continue
                out = torch.empty(rows.raw_bytes // rows.dtype.itemsize,
                                  dtype=rows.dtype, pin_memory=True)
                decoders[pool].decode_range_many(
                    [(key, out.data_ptr(), rows.raw_bytes, rows.code)],
                    0, out.numel(), checked=True,
                )
                prepared[key] = out
        trace(event="rev9_restore_prepared", mode=MODE, frames=len(frames),
              crc_frames=sum(map(len, verified.values())), crc_ms=crc_ms,
              prepare_ms=(time.perf_counter() - start) * 1000)
        return prepared

    def early_decode(self, frames, reserved_bytes):
        """Prepare private GPU tensors before scheduler admission.

        The worker waits for its own last CUDA event. Request cancellation
        still waits for the Future before returning the source Host credits.
        """
        stream = self.early_stream
        by_shape = {}
        for key, (_, rows, slot) in frames.items():
            source = rows.host[slot].view(-1)
            by_shape.setdefault((rows.code, rows.raw_bytes, source.dtype, source.numel()), []).append(
                (key, source)
            )
        result = {}
        transferred = 0
        with torch.cuda.device(self.device), torch.cuda.stream(stream):
            started = event(stream, timing=True)
            try:
                for (code, raw_bytes, dtype, length), batch in by_shape.items():
                    uploaded = torch.empty((len(batch), length), device=self.device, dtype=dtype)
                    with profile_range("rev9_restore_h2d"):
                        for i, (_, source) in enumerate(batch):
                            uploaded[i].copy_(source, non_blocking=True)
                            transferred += source.numel() * source.element_size()
                    if code:
                        raw_dtype = torch.bfloat16 if code == 1 else torch.float32
                        raw = torch.empty((len(batch), raw_bytes // raw_dtype.itemsize),
                                          device=self.device, dtype=raw_dtype)
                        # Decode each frame once. The scheduler scatters the
                        # corresponding layer only after device slot admission.
                        for offset in range(0, len(batch), 8):
                            base.gpu4.decode_batch(uploaded[offset:offset + 8], raw[offset:offset + 8])
                    else:
                        raw = uploaded
                    result.update((key, raw[i]) for i, (key, _) in enumerate(batch))
                ready = event(stream, timing=True)
                ready.synchronize()
            except BaseException:
                stream.synchronize()
                raise
        trace(event="rev9_early_restore_prepared", mode=MODE, h2d_bytes=transferred,
              gpu_span_ms=started.elapsed_time(ready), reserved_bytes=reserved_bytes)
        return result

    def get(self, tree, req, anchor):
        frames = self.collect(tree, anchor)
        key = (req.rid, anchor, tuple(frames))
        if not frames:
            return None, 2
        ticket = self.pending.get(key)
        if ticket is None:
            size = sum(
                rows.raw_bytes if not rows.code or MODE == "CC" else rows.host[slot].numel()
                for _, rows, slot in frames.values()
            )
            if size > RESTORE_BYTES:
                trace(event="rev9_restore_bypass", mode=MODE, reason="size", bytes=size)
                return None, 2
            live = len(self.pending) + len(self.active)
            live += sum(len(tickets) for _, _, tickets, _ in self.inflight)
            if live >= RESTORE_CREDITS or self.used + size > RESTORE_BYTES:
                self.deferred += 1
                if self.deferred & (self.deferred - 1) == 0:
                    trace(event="rev9_restore_credit_deferred", mode=MODE, bytes=size,
                          cumulative=self.deferred)
                return None, 1
            early_bytes = 0
            if EARLY_BYTES and MODE != "CC":
                # Include all decoded GPU tensors and compressed DMA inputs.
                needed = size + sum(rows.raw_bytes for _, rows, _ in frames.values() if rows.code)
                if self.early_used + needed <= EARLY_BYTES:
                    early_bytes = needed
            pin = tree.inc_host_lock_ref(anchor).to_dec_params()
            inject = req.rid == BAD_CRC_RID and self.device_index == 1
            future = self.executor.submit(self.prepare, frames, early_bytes, inject)
            ticket = Preparation(key, anchor, pin, future, size, early_bytes, time.monotonic())
            self.pending[key] = ticket
            self.used += size
            self.early_used += early_bytes
            trace(event="rev9_restore_prepare_queued", rid=req.rid, bytes=size)
            if self.used > self.peak:
                self.peak = self.used
                trace(event="rev9_restore_peak_credit_bytes", used_bytes=self.used)
        ticket.touched_at = time.monotonic()
        if not ticket.future.done():
            return ticket, 1
        try:
            ticket.future.result()
        except (RuntimeError, ValueError) as exc:
            trace(event="rev9_restore_bypass", mode=MODE, rid=req.rid, reason=str(exc))
            return ticket, 2
        return ticket, 0

    def release(self, tree, ticket):
        tree.dec_host_lock_ref(ticket.anchor, ticket.pin)
        self.used -= ticket.bytes
        self.early_used -= ticket.early_bytes
        if self.used < 0 or self.early_used < 0:
            raise RuntimeError("Rev9 restore credit released twice")

    def reap(self, tree):
        now = time.monotonic()
        for key, ticket in tuple(self.pending.items()):
            if now - ticket.touched_at > 1.0 and ticket.future.done():
                del self.pending[key]
                self.release(tree, ticket)
                trace(event="rev9_restore_abandoned", rid=key[0],
                      cancelled=ticket.touched_at == float("-inf"))
        remaining = []
        for completion, copy_intervals, tickets, metadata in self.inflight:
            if completion.finish_event.query():
                for ticket in tickets:
                    self.release(tree, ticket)
                trace(event="rev9_restore_ready", mode=MODE,
                      h2d_gpu_ms=sum(begin.elapsed_time(end) for begin, end in copy_intervals),
                      restore_gpu_span_ms=completion.start_event.elapsed_time(completion.finish_event),
                      **metadata)
            else:
                remaining.append((completion, copy_intervals, tickets, metadata))
        self.inflight = remaining

    def upload(self, engine, transfers, start_event, layer_count, on_layer_done):
        submitted = time.perf_counter()
        prepared_frames = {}
        tickets = tuple(self.active.values())
        for ticket in tickets:
            for key in ticket.key[2]:
                prepared_frames.setdefault(key, None)
            prepared_frames.update(ticket.future.result())
        stream = engine.host_to_device_stream
        uploaded = {}
        try:
            with engine._submission(transfers, stream, "rev9_restore", start_event) as (resolved, completion):
                first_layers = []
                for transfer in resolved:
                    if transfer.is_draft:
                        raise RuntimeError("Rev9 direct restore does not support draft pools")
                    mapping = [transfer.layer_mapper(layer) if transfer.layer_mapper else layer
                               for layer in range(layer_count)]
                    first = next(i for i, lid in enumerate(mapping) if lid is not None)
                    first_layers.append((first, transfer, mapping))

                uploads = []
                copy_intervals = []
                with torch.cuda.stream(self.copy_stream):
                    self.copy_stream.wait_event(completion.start_event)
                    # For Qwen, recurrent/conv first enables the early Mamba
                    # layers while K/V pages are still crossing PCIe.
                    for first, transfer, mapping in sorted(first_layers, key=lambda x: x[0]):
                        begin = event(self.copy_stream, timing=True)
                        rows = rows_for(transfer.host_pool, transfer.host_indices,
                                        transfer.device_pool, transfer.device_indices)
                        with profile_range("rev9_restore_h2d"):
                            batches = [(group, self.upload_rows(group, prepared_frames, uploaded))
                                       for group in rows]
                        ready = event(self.copy_stream, timing=True)
                        copy_intervals.append((begin, ready))
                        uploads.append((first, mapping, batches, ready))
                        for _, tensors in batches:
                            for tensor, _ in tensors:
                                tensor.record_stream(stream)
                for layer in range(layer_count):
                    for first, mapping, groups, ready in uploads:
                        lid = mapping[layer]
                        if lid is None:
                            continue
                        if layer == first:
                            stream.wait_event(ready)
                        for group, batches in groups:
                            self.scatter(group, lid, batches)
                    if on_layer_done:
                        on_layer_done(layer)
        except BaseException:
            # Native submission drains the scatter stream on failure. Drain
            # the private upload stream too before any caller can release pins.
            self.copy_stream.synchronize()
            raise
        self.active.clear()
        metadata = {
            "rids": [ticket.key[0] for ticket in tickets],
            "frames": len(uploaded) + sum(src is not None and src.is_cuda for src in prepared_frames.values()),
            "early_tickets": sum(t.early_bytes > 0 for t in tickets),
            "layers": layer_count,
            "h2d_bytes": sum(t.numel() * t.element_size() for t in uploaded.values()),
            "submit_cpu_ms": (time.perf_counter() - submitted) * 1000,
        }
        self.inflight.append((completion, copy_intervals, tickets, metadata))
        trace(event="rev9_restore_submitted", mode=MODE, **metadata)
        return completion

    @staticmethod
    def upload_rows(group, prepared, uploaded):
        batches = []
        for offset in range(0, len(group.slots), 8):
            slots = group.slots[offset:offset + 8]
            keys = [frame_key(group, slot) for slot in slots]
            if any(key not in prepared for key in keys):
                raise RuntimeError("unvalidated Host state reached Rev9 H2D")
            sources = [prepared[key] if prepared[key] is not None else group.host[slot]
                       for key, slot in zip(keys, slots)]
            for is_early, batch_rows in groupby(zip(keys, sources), lambda row: row[1].is_cuda):
                members = list(batch_rows)
                if is_early:
                    # Reuse private GPU rows, including Mamba CoW aliases.
                    # Each row was decoded once during the background preparation.
                    first = members[0][1]
                    storage = first.untyped_storage().data_ptr()
                    width = first.numel()
                    start = first.storage_offset()
                    if all(src.untyped_storage().data_ptr() == storage
                           and src.storage_offset() == start + i * width
                           for i, (_, src) in enumerate(members)):
                        batches.append((first.as_strided((len(members), width),
                                                        (width, 1), start), True))
                    else:
                        batches.extend((src.view(1, -1), True) for _, src in members)
                    continue
                first = members[0][1]
                batch = torch.empty((len(members), first.numel()), dtype=first.dtype,
                                    device=group.device_indices.device)
                for (key, src), dst in zip(members, batch):
                    if key in uploaded:
                        dst.copy_(uploaded[key])
                    else:
                        dst.copy_(src.view(-1), non_blocking=True)
                        uploaded[key] = dst
                batches.append((batch, False))
        return batches

    @staticmethod
    def scatter(group, lid, batches):
        local = lid - group.first_layer
        if not 0 <= local < len(group.layers):
            return
        dest = group.layers[lid] if group.page_size > 1 else group.layers[local]
        per_layer = dest[0].numel() * group.page_size
        first = local * per_layer
        offset = 0
        for batch, is_early in batches:
            count = batch.shape[0]
            if group.code and MODE != "CC" and not is_early:
                raw = torch.empty((count, per_layer), dtype=dest.dtype, device=dest.device)
                decode_range_batch(batch, raw, group.raw_bytes // dest.element_size(),
                                   first, per_layer)
            else:
                raw = batch[:, first:first + per_layer].contiguous()
            end = offset + count * group.page_size
            dest.index_copy_(0, group.device_indices[offset:end],
                             raw.reshape((-1,) + dest.shape[1:]))
            offset = end


def install():
    from sglang.srt.mem_cache.hicache_storage import PoolName
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import HybridCacheController
    from sglang.srt.mem_cache.l2_transfer import L2TransferEngine
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    if MODE not in ("CC", "CG", "GG") or not (
        0 < WRITE_CREDITS and 0 < RESTORE_CREDITS and
        0 < BACKUP_BYTES and 0 < RESTORE_BYTES and BACKUP_BYTES + RESTORE_BYTES <= 2_000_000_000
        and 0 <= EARLY_BYTES <= 1024 * MIB
    ):
        raise ValueError("invalid Rev9 codec or resource budgets")

    original_init = HybridCacheController.__init__
    original_move = HybridCacheController._move_pool_indices
    original_write = UnifiedRadixCache._execute_kv_backup
    original_chain = UnifiedRadixCache._execute_and_commit_kv_backup
    original_finish_write = UnifiedRadixCache._finish_write_through_ack
    original_load = UnifiedRadixCache.init_load_back
    original_check = UnifiedRadixCache.check_hicache_events
    original_reset = UnifiedRadixCache.reset
    original_abort = UnifiedRadixCache.release_aborted_request
    original_d2h = L2TransferEngine.submit_device_to_host
    original_h2d = L2TransferEngine.submit_host_to_device

    def init(cc, *args, **kwargs):
        original_init(cc, *args, **kwargs)
        if not isinstance(cc.mem_pool_host.anchor_entry.host_pool, SUPPORTED):
            return
        if cc.io_backend != "direct" or cc.write_policy == "write_back":
            raise RuntimeError("Rev9 requires direct IO and a write-through policy")
        if set(cc.mem_pool_host.entry_map) != {PoolName.KV, PoolName.MAMBA}:
            raise RuntimeError("Rev9 requires the Qwen KV/Mamba pool pair")
        engine = cc.l2_transfer_engine
        engine.rev9_backup = Backup(cc.device)
        engine.rev9_restore = Restore(cc.device)
        engine.rev9_write_pins = {}
        trace(event="rev9_pipeline_installed", mode=MODE,
              write_credits=WRITE_CREDITS, restore_credits=RESTORE_CREDITS,
              backup_bytes=BACKUP_BYTES, restore_bytes=RESTORE_BYTES, early_gpu_bytes=EARLY_BYTES)

    def move(cc, pool, host_ids, device_ids, **kwargs):
        if isinstance(pool, SUPPORTED) and hasattr(cc.l2_transfer_engine, "rev9_backup"):
            if host_ids.is_cuda or not device_ids.is_cuda:
                raise RuntimeError("Rev9 expects CPU Host IDs and CUDA device IDs")
            return host_ids, device_ids
        return original_move(cc, pool, host_ids, device_ids, **kwargs)

    def write(tree, node, device_value, comp_xfers, sidecar_xfers):
        cc = tree.cache_controller
        engine = cc.l2_transfer_engine
        if not hasattr(engine, "rev9_backup"):
            return original_write(tree, node, device_value, comp_xfers, sidecar_xfers)
        dest = original_write(tree, node, device_value, comp_xfers, sidecar_xfers)
        if dest is not None:
            engine.rev9_write_pins[node] = time.perf_counter()
        return dest

    def admit_chain(tree, action, write_back=False):
        engine = tree.cache_controller.l2_transfer_engine
        if hasattr(engine, "rev9_backup"):
            pending = len(tree.ongoing_write_through)
            # Backups follow radix dependencies. Reject a new chain before
            # reserving its first slot, so a credit miss cannot keep only a KV
            # prefix while dropping the associated recurrent/conv checkpoint.
            if pending + len(action.node_ids) > WRITE_CREDITS:
                trace(event="rev9_write_credit_declined", pending_nodes=pending,
                      chain_nodes=len(action.node_ids))
                return 0
        return original_chain(tree, action, write_back=write_back)

    def finish_write(tree, ack):
        engine = tree.cache_controller.l2_transfer_engine
        pins = getattr(engine, "rev9_write_pins", None)
        created = pins.pop(ack, None) if pins is not None else None
        result = original_finish_write(tree, ack)
        if created is not None:
            trace(event="rev9_backup_published", node=ack,
                  scheduler_source_pin_ms=(time.perf_counter() - created) * 1000)
        return result

    def load(tree, params):
        restore = getattr(tree.cache_controller.l2_transfer_engine, "rev9_restore", None)
        if restore is None:
            return original_load(tree, params)
        req = params.req
        anchor = params.best_match_node
        ticket, status = restore.get(tree, req, anchor)
        counter = tree.cache_controller.layer_done_counter
        producer = (counter.producer_index + 1) % counter.num_counters
        if status == 0 and not counter.events[producer].finish_event.query():
            status = 1
        status_tensor = torch.tensor(status, dtype=torch.int)
        tree._all_reduce(status_tensor, torch.distributed.ReduceOp.MAX)
        status = status_tensor.item()
        if status == 1:
            return None
        if ticket:
            restore.pending.pop(ticket.key)
        if status == 2:
            if ticket and ticket.future.done():
                restore.release(tree, ticket)
            elif ticket:
                restore.pending[ticket.key] = ticket
            return tree.tree_core.empty_match_result.device_indices, req.last_node
        before = len(tree.cache_controller.load_queue)
        result = original_load(tree, params)
        if len(tree.cache_controller.load_queue) > before:
            restore.active[ticket.key] = ticket
            queued = tree.cache_controller.load_queue[-1]
            trace(event="rev9_restore_admitted", rid=req.rid, node=anchor,
                  kv_tokens=len(queued.host_indices),
                  mamba=any(t.name == PoolName.MAMBA for t in queued.pool_transfers or ()),
                  prefetched_tokens=req.storage_hit_length)
        else:
            restore.release(tree, ticket)
        return result

    def check(tree):
        cc = tree.cache_controller
        if cc is not None:
            restore = getattr(cc.l2_transfer_engine, "rev9_restore", None)
            if restore:
                restore.reap(tree)
                if PROFILE_STOP_FILE:
                    backup = cc.l2_transfer_engine.rev9_backup
                    if backup.capture_state == "started" and Path(PROFILE_STOP_FILE).is_file():
                        torch.cuda.profiler.stop()
                        backup.capture_state = "stopped"
        return original_check(tree)

    def abort(tree, request):
        cc = tree.cache_controller
        if cc is not None:
            restore = getattr(cc.l2_transfer_engine, "rev9_restore", None)
            if restore:
                for key, ticket in restore.pending.items():
                    if key[0] == request.rid:
                        ticket.touched_at = float("-inf")
                restore.reap(tree)
        return original_abort(tree, request)

    def reset(tree):
        cc = getattr(tree, "cache_controller", None)
        if cc is not None:
            restore = getattr(cc.l2_transfer_engine, "rev9_restore", None)
            if restore and (restore.pending or restore.active or restore.inflight or
                            getattr(tree, "ongoing_write_through", None)):
                raise RuntimeError("drain Rev9 restore preparation before resetting HiCache")
        return original_reset(tree)

    def d2h(engine, transfers):
        backup = getattr(engine, "rev9_backup", None)
        return backup.submit(engine, transfers) if backup else original_d2h(engine, transfers)

    def h2d(engine, transfers, *, transfer_layer_id_max, start_event=None, on_layer_done=None):
        restore = getattr(engine, "rev9_restore", None)
        if restore:
            return restore.upload(engine, transfers, start_event, transfer_layer_id_max, on_layer_done)
        return original_h2d(engine, transfers, transfer_layer_id_max=transfer_layer_id_max,
                            start_event=start_event, on_layer_done=on_layer_done)

    base.patch_sglang_host_pools()
    HybridCacheController.__init__ = init
    HybridCacheController._move_pool_indices = move
    UnifiedRadixCache._execute_kv_backup = write
    UnifiedRadixCache._execute_and_commit_kv_backup = admit_chain
    UnifiedRadixCache._finish_write_through_ack = finish_write
    UnifiedRadixCache.init_load_back = load
    UnifiedRadixCache.check_hicache_events = check
    UnifiedRadixCache.reset = reset
    UnifiedRadixCache.release_aborted_request = abort
    L2TransferEngine.submit_device_to_host = d2h
    L2TransferEngine.submit_host_to_device = h2d
