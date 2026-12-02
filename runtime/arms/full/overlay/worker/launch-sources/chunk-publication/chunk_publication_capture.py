"""Bind newly written FULL pages and a tracked state at prefill completion."""

from __future__ import annotations

from array import array
from dataclasses import dataclass, field
from hashlib import sha256
import os
from time import monotonic_ns


TARGET = os.environ.get("OSDI_CHUNK_PUBLICATION_TARGET_RID", "")
PROBE_HOST = os.environ.get("OSDI_CHUNK_PUBLICATION_PROBE_HOST") == "1"
PAGE = 256


@dataclass
class Progress:
    filled_slots: list[int] = field(default_factory=list)
    latest_track_forward: int = -1
    invalid: bool = False
    finished: bool = False


@dataclass(frozen=True)
class Launch:
    request: object
    owner: dict
    progress: Progress
    attempt: object
    req_slot: int
    epoch: int
    start: int
    end: int
    slots: object
    final: bool
    track_depth: int | None = None
    track_position: int | None = None
    scheduled_track_slot: object = None


@dataclass(frozen=True)
class Source:
    rid: str
    attempt: int
    forward: int
    req_slot: int
    parent: int
    parent_depth: int
    parent_hash: str
    depth: int
    page_hashes: tuple[str, ...]
    full_slots: object
    full_page_ids: tuple[int, ...]
    physical_state_slot: object


def owner_for(req):
    owner = getattr(req, "_osdi_host_resident", None)
    if owner is None or owner.get("status") not in ("staged", "compressed") or "shape" not in owner:
        return None
    return owner


def launch(batch):
    """Keep per-request launch geometry when private and ordinary rows share a batch."""
    if not TARGET:
        return None
    pending = {}
    for idx, req in enumerate(batch.reqs):
        if TARGET == "*" or req.rid == TARGET:
            item = launch_request(batch, idx)
            if item is not None:
                pending[req.rid] = item
    return pending or None


def launch_request(batch, idx):
    req = batch.reqs[idx]
    owner = owner_for(req)
    if owner is None:
        return None
    progress = owner.get("publication_capture")
    if progress is None:
        progress = owner["publication_capture"] = Progress()
    if progress.finished or progress.invalid:
        return None
    epoch = batch.forward_iter
    if not batch.spec_algorithm.is_none():
        progress.invalid = True
        return None
    extend = batch.forward_mode.is_extend() and (not batch.decoding_reqs or req not in batch.decoding_reqs)
    if not extend:
        mask = batch.mamba_track_mask_cpu
        if mask is None or idx >= len(mask) or mask[idx]:
            progress.latest_track_forward = epoch
        return None
    mask = batch.mamba_prefill_track_mask_cpu
    track_depth = track_position = track = None
    if mask is None or idx >= len(mask):
        progress.invalid = True
        return None
    if mask[idx]:
        if batch.mamba_track_indices is None or idx >= len(batch.mamba_track_indices):
            progress.invalid = True
            return None
        progress.latest_track_forward = epoch
        track_depth = req.kv.mamba_last_track_seqlen
        track_position = req.kv.mamba_last_track_idx
        track = batch.mamba_track_indices[idx:idx + 1]
    indices = batch.req_pool_indices_cpu
    if indices is None or idx >= len(indices) or batch.out_cache_loc is None or req.cache_request_handle is None:
        progress.invalid = True
        return None
    start, length = batch.prefix_lens[idx], batch.extend_lens[idx]
    offset = sum(batch.extend_lens[:idx])
    stop = start + length
    if not length or len(req.output_ids) or stop > len(req.origin_input_ids):
        progress.invalid = True
        return None
    return Launch(req, owner, progress, req.cache_request_handle, int(indices[idx]),
                  epoch, start, stop, batch.out_cache_loc[offset:offset + length],
                  stop == len(req.origin_input_ids), track_depth, track_position, track)


def checked_pages(slots, page_size):
    if len(slots) % page_size:
        return None
    bases = slots[::page_size]
    if len(bases) != len(set(bases)):
        return None
    for i, start in enumerate(bases):
        begin = i * page_size
        if start < page_size or start % page_size or slots[begin:begin + page_size] != list(range(start, start + page_size)):
            return None
    return tuple(start // page_size for start in bases)


def bind_completed(cache, req, pending, *, active, make_hashes):
    """Called after the real result fence. The scope of this source ends at the callback."""
    from_slot = pending.req_slot
    obj, progress = pending.owner, pending.progress
    if (progress.finished or progress.invalid or pending.request is not req or req.is_retracted
            or req.kv.req_pool_idx != from_slot or req.cache_request_handle != pending.attempt
            or owner_for(req) is not obj or active.get(from_slot) is not obj):
        return None, "stale_request"
    base = obj["shape"].endpoint
    if pending.start != base + len(progress.filled_slots) or len(pending.slots) != pending.end - pending.start:
        progress.invalid = True
        return None, "noncontiguous_launches"
    progress.filled_slots.extend(pending.slots.tolist())
    if not pending.final:
        return None, "awaiting_final_chunk"
    progress.finished = True
    depth, position = pending.track_depth, pending.track_position
    if (depth is None or not pending.start < depth <= pending.end or depth <= base or depth % PAGE
            or progress.latest_track_forward != pending.epoch or position is None):
        return None, "no_live_track"
    pool = cache.req_to_token_pool
    if cache.page_size != PAGE or pool.mamba_v2p_table is not None or cache.tree_core.is_eagle:
        return None, "unsupported_pool"
    mapping = req.kv.mamba_ping_pong_track_buffer
    if mapping is None or not 0 <= position < len(mapping):
        return None, "track_slot_replaced"
    # Both views point at actual runtime indexes. The track slot is distinct
    # from the request's evolving recurrent slot and belongs to this launch.
    track_slot = mapping[position:position + 1]
    slot_id = track_slot.item()
    if (len(pending.scheduled_track_slot) != 1 or slot_id <= 0
            or slot_id != pending.scheduled_track_slot.item() or slot_id == req.kv.mamba_pool_idx.item()):
        return None, "track_slot_replaced"
    full = pool.req_to_token[from_slot, base:depth]
    expected = progress.filled_slots[:depth - base]
    if full.tolist() != expected:
        return None, "full_slot_replaced"
    pages = checked_pages(expected, PAGE)
    if pages is None:
        return None, "invalid_full_pages"
    core = cache.tree_core
    anchor = obj["anchor"]
    parent = core.get_last_hash_value(anchor)
    if not parent or len(core.get_prefix_hash_values(anchor) + core.get_hash_values(anchor)) * PAGE != base:
        return None, "parent_changed"
    hashes = make_hashes(req, base, depth, parent)
    if len(hashes) != len(pages):
        return None, "key_geometry"
    return Source(req.rid, int(pending.attempt.attempt_id), pending.epoch, from_slot, anchor,
                  base, parent, depth, tuple(hashes), full, pages, track_slot), "bound"


def reserve_host_probe(pools, tokens, pool_name):
    """Probe the ordinary backing without eviction or starting any transfer."""
    if pools.available_size(pool_name) < 1:
        return "state_pool_full"
    if pools.available_size() < tokens:
        return "full_pool_full"
    full = pools.alloc(tokens)
    if full is None:
        return "allocation_declined"
    try:
        if len(full) != tokens:
            raise ValueError("native Host FULL pool returned the wrong length")
        state = pools.alloc(1, pool=pool_name)
        if state is None:
            return "allocation_declined"
        try:
            if len(state) != 1:
                raise ValueError("native Host Mamba pool returned the wrong length")
            return "reserved_and_rolled_back"
        finally:
            pools.free(state, pool=pool_name)
    finally:
        pools.free(full)


def complete(cache, req, result):
    items = getattr(result, "_osdi_chunk_publication", None)
    if not items or result.copy_done is None or req.rid not in items:
        return
    pending = items.pop(req.rid)
    from resident import ACTIVE, write
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.utils import get_storage_hash_str

    def hashes(req, start, end, prior_hash):
        key = RadixKey(array("q", req.origin_input_ids[start:end]), req.extra_key, cache_salt=req.cache_salt)
        return get_storage_hash_str(key, prior_hash, page_size=PAGE)

    source, status = bind_completed(cache, req, pending, active=ACTIVE, make_hashes=hashes)
    if source is None:
        if pending.final:
            write("chunk_publication_source_declined", rid=req.rid, forward=pending.epoch,
                  attempt_id=int(pending.attempt.attempt_id), reason=status, pid=os.getpid(),
                  monotonic_ns=monotonic_ns())
        return
    host = None
    if PROBE_HOST:
        from sglang.srt.mem_cache.hicache_storage import PoolName
        host = reserve_host_probe(cache.cache_controller.mem_pool_host, len(source.full_slots), PoolName.MAMBA)
    write("chunk_publication_source_bound", rid=source.rid, attempt_id=source.attempt, forward=source.forward,
          req_slot=source.req_slot, parent=source.parent, parent_depth=source.parent_depth, depth=source.depth,
          parent_digest=sha256(source.parent_hash.encode()).hexdigest(), pid=os.getpid(),
          monotonic_ns=monotonic_ns(),
          endpoint_digest=sha256(source.page_hashes[-1].encode()).hexdigest(),
          full_page_ids=list(source.full_page_ids), physical_state_slot=source.physical_state_slot.item(),
          host_reservation_probe=host)
    from chunk_host_transaction import seal_or_adopt
    seal_or_adopt(cache, req, source, write=write)
