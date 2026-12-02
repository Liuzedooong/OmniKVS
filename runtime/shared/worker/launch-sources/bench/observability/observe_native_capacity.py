"""Log the actual native prefill budget check without changing its verdict."""

import json
import os
import time

from rev15_observability import trace

_RIDS = frozenset(json.loads(os.environ["OSDI_WEKA_RIDS"]))
_REJECTED = {}
_LAST_IDLE_CHECK = 0


def sample_idle(scheduler):
    global _LAST_IDLE_CHECK
    now = time.monotonic_ns()
    if now - _LAST_IDLE_CHECK < 1_000_000_000:
        return
    _LAST_IDLE_CHECK = now
    if not scheduler.is_fully_idle():
        return
    tree = scheduler.tree_cache
    trace("osdi_natural_native_idle", monotonic_ns=now, cache_type=type(tree).__name__,
          physical_cache_ttl=getattr(tree, "cache_ttl_seconds", None),
          free_tokens=int(scheduler.token_to_kv_pool_allocator.available_size()),
          full_evictable_tokens=int(tree.full_evictable_size()))


def owner(adder, req):
    return {
        "rid": req.rid,
        "attempt_id": req.cache_request_handle.attempt_id,
        "output_done": len(req.output_ids),
        "kv_protected_tokens": req.kv.cache_protected_len,
        "kv_committed_tokens": req.kv.kv_committed_len,
        "kv_allocated_tokens": req.kv.kv_allocated_len,
        "decode_headroom_tokens": adder._get_running_request_total_token_offset(req),
    }


def prefill_budget(adder, req, passed, demand, extend, host_hit, swa_host_hit, chunk_limit):
    if req.rid not in _RIDS:
        return
    attempt = req.cache_request_handle.attempt_id
    key = req.rid, attempt
    if passed and key not in _REJECTED:
        return
    running = [r for r in adder.running_batch.reqs] if adder.running_batch is not None else []
    pending = adder.can_run_list
    state = (
        tuple((r.rid, r.cache_request_handle.attempt_id) for r in running),
        tuple((r.rid, r.cache_request_handle.attempt_id) for r in pending),
    )
    if not passed and _REJECTED.get(key) == state:
        return
    if passed:
        del _REJECTED[key]
    else:
        _REJECTED[key] = state
    budget = adder.memory_budget
    tree = adder.tree_cache
    full_evictable = tree.full_evictable_size() if tree.supports_mamba() else tree.evictable_size()
    trace(
        "osdi_natural_prefill_budget",
        rid=req.rid, attempt_id=attempt, monotonic_ns=time.monotonic_ns(),
        passed=passed, budget_type=type(budget).__name__, demand_total_tokens=demand,
        remaining_total_tokens=budget.remaining_total, remaining_current_tokens=budget.remaining_current,
        free_tokens=int(adder.token_to_kv_pool_allocator.available_size()),
        full_evictable_tokens=int(full_evictable), total_offset_tokens=budget.total_offset,
        active=[owner(adder, r) for r in running],
        pending=[owner(adder, r) for r in pending],
        matched_device_tokens=len(req.prefix_indices), host_hit_tokens=host_hit,
        candidate_extend_tokens=extend, swa_host_hit_tokens=swa_host_hit,
        native_chunk_limit=chunk_limit, page_size=adder.page_size,
        stage="candidate_capacity_check_before_commit",
    )
