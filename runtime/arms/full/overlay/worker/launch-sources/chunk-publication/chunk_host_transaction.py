"""Short qualification of a detached Host suffix using the resident GG backend."""

from array import array
from collections import Counter
import ctypes
from hashlib import sha256
import os
from time import monotonic_ns
import zlib


MODE = os.environ.get("OSDI_CHUNK_HOST_MODE", "seal-only")
ALLOW_RECLAIM = os.environ.get("OSDI_CHUNK_HOST_RECLAIM") == "1"
MAX_FRAME_BYTES = 160 * 1024**2


class CaptureDeclined(Exception):
    """An expected reservation refusal with no pending writer."""


def crc32(buffer):
    if getattr(buffer.device, "type", None) != "cpu" or not buffer.is_contiguous():
        raise ValueError("CRC requires a contiguous CPU-backed frame")
    nbytes = buffer.numel() * buffer.element_size()
    if not 0 < nbytes <= MAX_FRAME_BYTES:
        raise ValueError("CRC frame size is outside the bounded codec geometry")
    ptr = buffer.data_ptr()
    if type(ptr) is not int or ptr <= 0:
        raise ValueError("CRC frame has no valid CPU storage")
    return zlib.crc32((ctypes.c_ubyte * nbytes).from_address(ptr))


def frame_digest(spec):
    return sha256(f"{spec.key[0]}:{spec.key[1]}".encode()).hexdigest()


def verify_frame(bundle, backup, spec, pool, group):
    backup._seal_frame(bundle, (spec, pool, group))
    if group.code:
        bundle.check_many(pool, [(spec.sealed.data_ptr(), group.raw_bytes, group.code)])
    checksum = crc32(spec.sealed)
    if not group.code and checksum != crc32(spec.raw):
        raise ValueError("raw convolution copy failed its source/destination CRC")
    return dict(component=spec.component, generation=spec.generation, crc32=checksum,
                model_bytes=group.raw_bytes, host_bytes=spec.sealed.numel() * spec.sealed.element_size(),
                frame_key_digest=frame_digest(spec),
                verification="hq_header_and_payload" if group.code else "raw_source_and_destination")


def encode(backup, engine, transfers, producer, sequence):
    """Synchronous capture on the existing serial executor, never a native backup ACK."""
    from rev15_cpu_workers import QueueFull
    from rev15_lifecycle import FrameSpec
    stream = engine.device_to_host_stream
    torch = backup.torch
    registered = sealed = False
    leases = None
    safe_dma = True
    try:
        with torch.cuda.device(backup.device), torch.cuda.stream(stream):
            stream.wait_event(producer)
            groups = []
            for transfer, names in zip(engine._prepare_transfers(transfers), (("k", "v"), ("temporal", "conv")), strict=True):
                values = backup._indices(stream, transfer.device_indices)
                pools = backup.v9.rows_for(transfer.host_pool, transfer.host_indices,
                                           transfer.device_pool, transfer.device_indices)
                for group, component in zip(pools, names, strict=True):
                    for i, slot in enumerate(group.slots):
                        dest = group.host[slot]
                        size = dest.numel() * dest.element_size()
                        groups.append((transfer.host_pool, group, component, slot, i, values, dest, size))
            coverage = Counter(row[2] for row in groups)
            if coverage["k"] != coverage["v"] or coverage["k"] <= 0 or coverage["temporal"] != 1 or coverage["conv"] != 1:
                raise ValueError("GG detached ticket must cover paired FULL and state frames")
            leases = backup.pool.try_reserve_many([row[-1] for row in groups])
            if leases is None:
                raise CaptureDeclined("raw_staging_full")
            frames = []
            for (pool, group, component, _, _, _, dest, size), lease in zip(groups, leases, strict=True):
                key = (id(pool), dest.data_ptr())
                dtype = torch.uint8 if group.code else group.dtype
                staging = backup.slab[lease.offset:lease.offset + size].view(dtype)
                frames.append(FrameSpec(key, backup.registry.next_generation(key), component, backup.pool, lease,
                    staging, dest, group.raw_bytes,
                    {"representation": "encoded_unsealed" if group.code else "raw_exact",
                     "dtype": str(dtype), "layout": "layer_major", "layers": len(group.layers),
                     "page_size": group.page_size, "detached_host": True}))
            backup.registry.begin_ticket(sequence, frames)
            registered = True
            acknowledgements = []
            for (pool, group, _, _, i, values, _, _), spec in zip(groups, frames, strict=True):
                safe_dma = False
                done, _ = backup._enqueue_frame(stream, group, values, i, spec.raw, encode_gpu=bool(group.code))
                done.future.result()
                backup.registry.mark_raw_ready(sequence, spec.key, spec.generation, done.event)
                safe_dma = True
                kind = "kv" if spec.component in ("k", "v") else "recurrent"
                try:
                    future = backup.workers.submit(kind, spec.lease.size, verify_frame, backup, spec, pool, group)
                except QueueFull as exc:
                    raise CaptureDeclined("codec_queue_full") from exc
                try:
                    acknowledgements.append(future.result())
                except Exception as exc:
                    # The CPU job and the corresponding GPU read have both
                    # completed. No ordinary cache reader can see this pair.
                    raise CaptureDeclined("ordinary_codec_seal_failed") from exc
            backup.registry.seal_ticket(sequence, [f.key for f in frames])
            sealed = True
            # All writers have finished. Retain actual frame generations until the
            # caller consumes this private ACK and commits or releases the outputs.
            return acknowledgements, tuple(frames)
    except BaseException as exc:
        if not safe_dma:
            try:
                stream.synchronize()
                safe_dma = True
            except BaseException:
                pass
        if registered:
            if not sealed:
                backup.registry.fail_ticket(sequence, exc, dma_quiescent=safe_dma)
            backup.registry.forget_ticket(sequence)
        elif leases is not None:
            for lease in leases:
                backup.pool.release(lease)
        if not safe_dma:
            # Raw staging was quarantined. Refuse to resume the producer's
            # live request when reading its source slots may still be active.
            raise RuntimeError("unfenced detached GG capture") from exc
        raise


def parent_matches(cache, source):
    core = cache.tree_core
    try:
        return (core.is_backuped(source.parent) and core.get_last_hash_value(source.parent) == source.parent_hash
                and len(core.get_prefix_hash_values(source.parent) + core.get_hash_values(source.parent))
                * cache.page_size == source.parent_depth)
    except (ValueError, KeyError, RuntimeError):
        return False


def seal_or_adopt(cache, req, source, *, write):
    from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer

    begin = monotonic_ns()
    pid = os.getpid()
    parent_digest = sha256(source.parent_hash.encode()).hexdigest()
    endpoint_digest = sha256(source.page_hashes[-1].encode()).hexdigest()

    def notice(kind, **fields):
        now = monotonic_ns()
        write("chunk_host_" + kind, rid=source.rid, attempt_id=source.attempt, depth=source.depth,
              forward=source.forward, pages=len(source.full_page_ids), parent=source.parent,
              parent_depth=source.parent_depth, parent_digest=parent_digest, endpoint_digest=endpoint_digest,
              pid=pid, monotonic_ns=now, attempt_elapsed_ns=now - begin, **fields)

    if MODE not in ("seal-only", "adopt"):
        raise ValueError("unknown detached Host qualification mode")
    if not parent_matches(cache, source):
        notice("declined", reason="parent_unavailable")
        return
    controller = cache.cache_controller
    engine = controller.l2_transfer_engine
    pools = controller.mem_pool_host
    backup = getattr(engine, "rev9_backup", None)
    binding = getattr(cache.tree_core, "_binding", None)
    adopt = getattr(binding, "rev15_adopt_sealed_host_leaf", None)
    eligible = getattr(binding, "rev15_detached_host_parent_eligible", None)
    if MODE == "adopt" and not (callable(adopt) and callable(eligible)):
        notice("declined", reason="missing_atomic_host_adoption")
        return
    if backup is None or backup.config.mode != "GG" or getattr(backup, "hq_format", None) != "HICHQ4-v1":
        notice("declined", reason="different_ordinary_gg_backend")
        return
    n = len(source.full_slots)
    reclaim = MODE == "adopt" and ALLOW_RECLAIM
    if not reclaim and (pools.available_size(PoolName.MAMBA) < 1 or pools.available_size() < n):
        notice("declined", reason="ordinary_host_backing_full")
        return
    # Keep the source parent and all existing Host prefixes allocated until the
    # synchronous qualification ends. Never take a new Host or GPU arena.
    pin = cache.inc_host_lock_ref(source.parent).to_dec_params()
    full = state = sequence = None
    handed_off = adoption_in_progress = False
    frames = None
    returned_full = returned_state = 0

    def observed_reclaim(callback, n, pool):
        event_start = monotonic_ns()
        before = pools.available_size() if pool is None else pools.available_size(pool)
        victims = []
        try:
            observe = getattr(cache, "_osdi_observe_detached_state_reclaim", None)
            if pool == PoolName.MAMBA and observe is not None:
                return observe(callback, n, victims)
            return callback(n)
        finally:
            after = pools.available_size() if pool is None else pools.available_size(pool)
            notice("reclaimed", pool="full" if pool is None else "mamba", requested=n,
                   free_before=before, free_after=after, native_evictions=victims,
                   reclaim_start_monotonic_ns=event_start, reclaim_end_monotonic_ns=monotonic_ns())

    try:
        if MODE == "adopt":
            tokens = array("q", req.origin_input_ids[source.parent_depth:source.depth])
            if not eligible(source.parent, source.parent_hash, req.extra_key, tokens, req.cache_salt):
                raise CaptureDeclined("parent_changed_or_existing_child")
        full = pools.alloc(n, reclaim=(lambda count: observed_reclaim(cache.evict_host, count, None))
                          if reclaim else None)
        if full is None:
            raise CaptureDeclined("full_pool_race")
        evict_state = pools.entry_map[PoolName.MAMBA].host_evict_fn if reclaim else None
        if evict_state is not None:
            state_reclaim = lambda count: observed_reclaim(evict_state, count, PoolName.MAMBA)
        else:
            state_reclaim = None
        state = pools.alloc(1, pool=PoolName.MAMBA, reclaim=state_reclaim)
        if state is None:
            raise CaptureDeclined("state_pool_race")
        sidecar = PoolTransfer(name=PoolName.MAMBA, host_indices=state, device_indices=source.physical_state_slot)
        transfers = controller._l2_transfers(full, source.full_slots, [sidecar])
        sequence = backup.sequence
        backup.sequence += 1
        encode_start = monotonic_ns()
        ack, frames = backup.capture_executor.submit(encode, backup, engine, transfers,
                                                       backup.v9.event(), sequence).result()
        counts = Counter(r["component"] for r in ack)
        if counts != {"k": len(source.full_page_ids), "v": len(source.full_page_ids), "temporal": 1, "conv": 1}:
            raise RuntimeError("private GG seal acknowledgement is incomplete")
        if len(ack) != len(frames) or any(a["generation"] != f.generation or a["component"] != f.component
               or a["frame_key_digest"] != frame_digest(f) or not 0 <= a["crc32"] < 2**32
               for a, f in zip(ack, frames)):
            raise RuntimeError("private GG seal acknowledgement references different backing")
        live = backup.registry.acquire_many([f.key for f in frames])
        try:
            if len(live) != len(frames) or any(item.source != "sealed" or item.generation != frame.generation
                                              for item, frame in zip(live, frames)):
                raise RuntimeError("private GG seal acknowledgement has stale generations")
        finally:
            for item in live:
                item.release_without_dma()
        model_bytes = sum(a["model_bytes"] for a in ack)
        host_bytes = sum(a["host_bytes"] for a in ack)
        notice("sealed", sequence=sequence, mode=MODE, frame_ack=ack, model_bytes=model_bytes,
               host_bytes=host_bytes, encode_start_monotonic_ns=encode_start,
               encode_and_verify_ns=monotonic_ns() - encode_start)
        if MODE == "adopt":
            if not parent_matches(cache, source):
                raise CaptureDeclined("parent_changed_before_adopt")
            adoption_in_progress = True
            node = adopt(source.parent, source.parent_hash, req.extra_key, tokens, full,
                         list(source.page_hashes), state, req.cache_salt)
            adoption_in_progress = False
            if node is None:
                raise CaptureDeclined("native_parent_changed_or_existing_child")
            handed_off = True
            notice("adopted", sequence=sequence, node=int(node), model_bytes=model_bytes, host_bytes=host_bytes)
            from chunk_consumer_provenance import after_adopt
            after_adopt(cache, backup, source, full, state, sequence, node, frames, ack)
    except CaptureDeclined as exc:
        notice("declined", reason=str(exc), sequence=sequence)
    except BaseException as exc:
        notice("failed", reason=type(exc).__name__, errno=getattr(exc, "errno", None), sequence=sequence,
               adoption_in_progress=adoption_in_progress)
        raise
    finally:
        try:
            # An encode failure withdraws its own registry ticket. Sealed data
            # is private until the scheduler has consumed the atomic adoption.
            if frames is not None:
                backup.registry.forget_ticket(sequence)
        finally:
            try:
                # An exception raised inside native commit cannot attest that
                # the tree took neither allocation. Fail closed and retain both.
                if not handed_off and not adoption_in_progress:
                    try:
                        if state is not None:
                            returned_state = pools.free(state, pool=PoolName.MAMBA)
                            if returned_state != 1:
                                raise RuntimeError("detached Mamba Host rollback returned the wrong count")
                    finally:
                        if full is not None:
                            returned_full = pools.free(full)
                            if returned_full != n:
                                raise RuntimeError("detached FULL Host rollback returned the wrong count")
            finally:
                cache.dec_host_lock_ref(source.parent, pin)
    if returned_full or returned_state:
        notice("backing_returned", sequence=sequence, full_tokens=returned_full, state_slots=returned_state)
