"""Read-only observations at native scheduler boundaries."""
import json
import os
import time

from rev15_observability import trace

_RIDS = frozenset(json.loads(os.environ["OSDI_WEKA_RIDS"]))
_PREVIOUS = [None, None]
_ADMISSION = {}
_LAST_SAMPLE = 0


def _items(reqs):
    items = []
    for req in reqs:
        if req.rid not in _RIDS or req.finished():
            continue
        items.append({
            "rid": req.rid,
            "input": len(req.origin_input_ids),
            "output_done": len(req.output_ids),
            "prefix": len(req.prefix_indices) if req.prefix_indices is not None else 0,
            "host_hit": getattr(req, "host_hit_length", 0),
            "host_loaded": getattr(req, "host_loaded_length", 0),
            "device": getattr(req, "matched_device_prefix_length", None),
        })
    return items


def sample(scheduler, running, dispatched=None):
    global _LAST_SAMPLE
    waiting = [r.rid for r in scheduler.waiting_queue if r.rid in _RIDS]
    active = _items(running.reqs) if running is not None else []
    issued = _items(dispatched.reqs) if dispatched is not None else []
    chunk = scheduler.chunked_req
    chunk_rid = chunk.rid if chunk is not None else None
    mode = str(dispatched.forward_mode) if dispatched is not None else None
    if not (waiting or active or issued or chunk_rid in _RIDS):
        from observe_native_capacity import sample_idle
        sample_idle(scheduler)
        return
    allocator = scheduler.token_to_kv_pool_allocator
    free = int(allocator.available_size())
    state = (tuple(waiting), tuple(r["rid"] for r in active), tuple(r["rid"] for r in issued), mode, chunk_rid)
    index = 0 if dispatched is None else 1
    now = time.monotonic_ns()
    if _PREVIOUS[index] == state and now - _LAST_SAMPLE < 250_000_000:
        return
    _PREVIOUS[index] = state
    _LAST_SAMPLE = now
    trace("osdi_weka_native_snapshot", monotonic_ns=now, sample_kind="launch" if dispatched is not None else "scheduler",
          free_tokens=free, page_size=int(allocator.page_size),
          evictable_tokens=int(scheduler.tree_cache.evictable_size()), waiting=waiting,
          active=active, issued=issued, chunked_rid=chunk_rid, forward_mode=mode,
          batch_is_full=running.batch_is_full if running is not None else None,
          current_extend_tokens=getattr(dispatched, "extend_num_tokens", None) if dispatched is not None else None)


def admission(adder, req, result, running):
    if req.rid not in _RIDS:
        return
    outcome = result.name
    committed = any(r is req for r in adder.can_run_list)
    state = (outcome, req.cache_request_handle.attempt_id, committed)
    if _ADMISSION.get(req.rid) == state:
        return
    _ADMISSION[req.rid] = state
    trace("osdi_weka_native_admission", rid=req.rid, attempt_id=state[1],
          monotonic_ns=time.monotonic_ns(), decision=outcome, committed=committed, running_batch_size=len(running.reqs),
          batch_is_full=running.batch_is_full,
          input_tokens=len(req.full_untruncated_fill_ids), matched_device_tokens=len(req.prefix_indices),
          host_hit_tokens=req.host_hit_length, host_loaded_tokens=req.host_loaded_length,
          remaining_total_tokens=adder.rem_total_tokens, remaining_chunk_tokens=adder.rem_chunk_tokens)
