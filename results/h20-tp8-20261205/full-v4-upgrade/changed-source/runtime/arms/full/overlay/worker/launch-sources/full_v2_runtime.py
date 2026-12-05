"""Full-only online limits and completed restore-ticket lifecycle.

No CUDA call or tree mutation is introduced here. A parked ticket retains its
verified Host plan/pin; it must reacquire the original GPU credit before use.
"""
from math import isfinite
import os
import time


def physical_slab_cap(slab_bytes, frame_bytes, page):
    if min(slab_bytes, frame_bytes, page) <= 0:
        raise ValueError("invalid resident frame geometry")
    return ((slab_bytes * 7 // 10) // (2 * frame_bytes)) * page


def rolling_fit(req, shape, cap, prices, *, running_bs):
    remaining = max(0, req.sampling_params.max_new_tokens - len(req.output_ids))
    max_output = int(os.environ.get("OSDI_ROLLING_MAX_OUTPUT_TOKENS", "256"))
    max_extra = float(os.environ.get("OSDI_ROLLING_MAX_EXTRA_S", "6.0"))
    graph_batches = frozenset(int(x.strip()) for x in os.environ.get(
        "OSDI_NATIVE_DECODE_PAGE_BATCHES", "1,2").split(",") if x.strip())
    eager_fixed = float(os.environ.get("OSDI_ROLLING_EAGER_FIXED_S", "0.075"))
    eager_wall_limit = float(os.environ.get("OSDI_ROLLING_MAX_EAGER_WALL_S", "1.5"))
    batch_limit = float(os.environ.get("OSDI_ROLLING_MAX_BATCH_EXTRA_S", "2.5"))
    if (max_output <= 0 or not isfinite(max_extra) or max_extra <= 0
            or running_bs < 0 or any(x <= 0 for x in graph_batches)
            or any(not isfinite(x) or x < 0 for x in (eager_fixed, eager_wall_limit, batch_limit))):
        raise ValueError("invalid Full-v2 online rolling limits")
    price = None if prices is None else prices["mapped_extra_s_per_token"]
    known = price is not None and isfinite(price) and price > 0
    extra = remaining * shape.missing * price if known else None
    batch_size = running_bs + 1
    graph = batch_size in graph_batches
    wall_extra = extra if graph else remaining * (eager_fixed + shape.missing * price) if known else None
    batch_extra = None if wall_extra is None else wall_extra * max(1, batch_size)
    cost_ok = (extra <= max_extra if graph else
               wall_extra <= eager_wall_limit and batch_extra <= batch_limit) if known else False
    allowed = bool(known and shape.missing <= cap and remaining <= max_output and cost_ok)
    reason = ("eligible" if allowed else "missing_loaded_price" if not known else
              "physical_slab_capacity" if shape.missing > cap else
              "remaining_output_limit" if remaining > max_output else
              "extra_decode_time_limit" if graph else "eager_graph_break_cost")
    return allowed, dict(reason=reason, remaining_output_tokens=remaining,
                         max_remaining_output_tokens=max_output,
                         mapped_extra_s_per_token=price, estimated_extra_s=extra,
                         max_extra_s=max_extra, physical_slab_cap_tokens=cap,
                         running_bs=running_bs, candidate_batch_size=batch_size,
                         graph_batches=sorted(graph_batches), graph_preserved=graph,
                         eager_fixed_s=eager_fixed, wall_extra_s=wall_extra,
                         batch_extra_s=batch_extra, max_eager_wall_s=eager_wall_limit,
                         max_batch_extra_s=batch_limit)


def match_signature(req):
    return (req.cache_request_handle, req.best_match_node, req.last_node,
            len(req.prefix_indices), req.host_hit_length)


def sync_waiters(scheduler):
    scheduler.tree_cache._full_v4_scheduler = scheduler
    cc = getattr(scheduler.tree_cache, "cache_controller", None)
    engine = getattr(cc, "l2_transfer_engine", None)
    restore = getattr(engine, "rev9_restore", None)
    if restore is None:
        return
    requests = list(scheduler.waiting_queue)
    chunked = getattr(scheduler, "chunked_req", None)
    if chunked is not None:
        requests.append(chunked)
    restore._full_v2_waiters = {
        req.cache_request_handle: req for req in requests
        if req.cache_request_handle is not None and not req.finished()
    }


def pending_release_reason(restore, ticket):
    if ticket.touched_at == float("-inf"):
        return getattr(ticket, "full_v2_cancel_reason", "cancelled")
    waiters = getattr(restore, "_full_v2_waiters", None)
    if waiters is None:
        raise RuntimeError("Full-v2 restore lacks current scheduler waiting ownership")
    handle = ticket.key[3]
    req = waiters.get(handle)
    if req is None or req.finished():
        return "left_waiting_queue"
    if match_signature(req) != ticket.full_v2_match:
        return "request_prefix_changed"
    return None


def charged_tickets(restore):
    return (sum(ticket.bytes > 0 for ticket in restore.pending.values())
            + len(restore.active)
            + sum(len(tickets) for _, _, tickets, _ in restore.inflight))


def park_completed(restore, ticket, emit):
    if not ticket.future.done() or ticket.bytes == 0:
        return
    # future.done proves the preparation worker no longer uses its transient
    # GPU admission reservation. Host pins and CRC-bound leases stay owned.
    charge = ticket.bytes
    if charge != ticket.full_v2_charge or restore.used < charge:
        raise RuntimeError("Full-v2 restore credit accounting mismatch")
    ticket.bytes = 0
    restore.used -= charge
    emit(event="full_v2_restore_credit_parked", rid=ticket.key[0],
         attempt_id=ticket.key[3].attempt_id, anchor=ticket.anchor,
         released_credit_bytes=charge, used_credit_bytes=restore.used,
         host_pin_retained=True, preparation_future_retained=True)


def reacquire_credit(restore, ticket, credit_limit, ticket_limit, emit):
    if ticket.bytes:
        return True
    charge = ticket.full_v2_charge
    if charged_tickets(restore) >= ticket_limit or restore.used + charge > credit_limit:
        emit(event="rev15_restore_deferred", rid=ticket.key[0],
             reason="parked_ticket_gpu_credit", bytes=charge)
        return False
    ticket.bytes = charge
    restore.used += charge
    restore.peak = max(restore.peak, restore.used)
    emit(event="full_v2_restore_credit_reacquired", rid=ticket.key[0],
         attempt_id=ticket.key[3].attempt_id, anchor=ticket.anchor,
         reserved_credit_bytes=charge, used_credit_bytes=restore.used,
         credit_cap_bytes=credit_limit, ticket_cap=ticket_limit)
    return True


def retire_changed_prefix(restore, tree, handle, current_key, emit):
    # A fresh native collection has proven a new source identity. The old job
    # may still read Host memory, so its pin is released only after completion.
    for key, ticket in tuple(restore.pending.items()):
        if key[3] == handle and key != current_key:
            ticket.touched_at = float("-inf")
            ticket.full_v2_cancel_reason = "fresh_source_identity_changed"
            if ticket.future.done():
                del restore.pending[key]
                restore.release(tree, ticket)
                emit(event="rev9_restore_abandoned", rid=key[0], cancelled=True,
                     reason=ticket.full_v2_cancel_reason, attempt_id=handle.attempt_id)


def head_state(scheduler, head, now=None):
    now = time.monotonic_ns() if now is None else now
    handle = None if head is None else head.cache_request_handle
    state = getattr(scheduler, "_full_v2_head_state", None)
    if state is None or state["handle"] != handle:
        state = {"handle": handle, "since_ns": now, "bypasses": 0, "draining": False}
        scheduler._full_v2_head_state = state
    return state


def head_wait_detail(scheduler, head):
    """Read the exact current attempt; do not start or consume any I/O."""
    if head is None:
        return dict(hot=False, waiting_gpu_kv=False, io_pending=False, ready_ticket=False)
    tree = scheduler.tree_cache
    handle = head.cache_request_handle
    cached = len(head.prefix_indices) + int(getattr(head, 'host_hit_length', 0))
    ongoing = getattr(tree, 'ongoing_prefetch', {})
    retry = getattr(tree, 'storage_prefetch_retries', None)
    io_pending = handle in ongoing or head.rid in getattr(retry, '_pending', {})
    cc = getattr(tree, 'cache_controller', None)
    restore = getattr(getattr(cc, 'l2_transfer_engine', None), 'rev9_restore', None)
    ready_ticket = False
    for key, ticket in getattr(restore, 'pending', {}).items():
        if key[3] != handle or ticket.touched_at == float('-inf'):
            continue
        if getattr(ticket, 'full_v2_match', None) != match_signature(head):
            continue
        if not ticket.future.done():
            io_pending = True
        elif not ticket.future.cancelled() and ticket.future.exception() is None:
            ready_ticket = True  # bytes==0 is a valid parked, verified Host plan.
        else:
            io_pending = True  # Let the existing restore path handle retry/error.
    stamp = (handle, len(head.prefix_indices), head.host_hit_length,
             len(head.full_untruncated_fill_ids))
    probe = getattr(head, '_full_v4_native_budget', None)
    waiting_gpu_kv = probe is not None and probe[0] == stamp and not probe[1]
    return dict(cached_tokens=cached, ready_ticket=ready_ticket,
                hot=cached >= int(os.environ.get('OSDI_HEAD_HOT_CACHE_TOKENS', '16384')) or ready_ticket,
                waiting_gpu_kv=waiting_gpu_kv, io_pending=io_pending)


def head_allows_backfill(scheduler, head, now=None):
    now = time.monotonic_ns() if now is None else now
    state = head_state(scheduler, head, now)
    wait_s = float(os.environ.get("OSDI_HEAD_MAX_WAIT_S", "6"))
    bypasses = int(os.environ.get("OSDI_HEAD_MAX_BYPASSES", "1"))
    if not 1 <= wait_s <= 20 or not 0 <= bypasses <= 3:
        raise ValueError("Full-v2 head fairness configuration outside requested bounds")
    detail = head_wait_detail(scheduler, head)
    if detail['hot'] and detail['waiting_gpu_kv'] and not detail['io_pending']:
        return False
    return (not state["draining"] and now - state["since_ns"] < wait_s * 1e9
            and state["bypasses"] < bypasses)


def record_head_drain(scheduler, head, emit, now=None):
    now = time.monotonic_ns() if now is None else now
    state = head_state(scheduler, head, now)
    if not state["draining"]:
        state["draining"] = True
        if emit is not None:
            emit(head, "full_v2_drain_for_head", waited_s=(now-state["since_ns"])/1e9,
                 admitted_bypasses=state["bypasses"], **head_wait_detail(scheduler, head))


def record_backfill(scheduler, head, req, emit, now=None):
    state = head_state(scheduler, head, now)
    state["bypasses"] += 1
    if emit is not None:
        emit(req, "full_v2_backfill_counted", queue_head=head.rid,
             admitted_bypasses=state["bypasses"])


def follower_fit(req):
    total = len(req.full_untruncated_fill_ids)
    cached = len(req.prefix_indices) + int(getattr(req, 'host_hit_length', 0))
    uncached = max(0, total - cached)
    remaining = max(0, req.sampling_params.max_new_tokens - len(req.output_ids))
    limits = (int(os.environ.get('OSDI_BYPASS_MAX_UNCACHED_TOKENS', '32768')),
              int(os.environ.get('OSDI_BYPASS_MAX_INPUT_TOKENS', '49152')),
              int(os.environ.get('OSDI_BYPASS_MAX_OUTPUT_TOKENS', '512')))
    if min(limits) < 0:
        raise ValueError('negative Full follower limit')
    return all(n <= limit for n, limit in zip((uncached, total, remaining), limits)), dict(
        uncached_tokens=uncached, total_input_tokens=total, remaining_output_tokens=remaining,
        max_uncached_tokens=limits[0], max_input_tokens=limits[1], max_output_tokens=limits[2])


def clean_timing_drain(tree, snapshot):
    """Use the existing full physical-drain predicate plus no serving work."""
    scheduler = getattr(tree, '_full_v4_scheduler', None)
    if scheduler is None or scheduler.waiting_queue or scheduler.chunked_req is not None:
        return False
    for name in ('running_batch', 'last_batch', 'cur_batch'):
        batch = getattr(scheduler, name, None)
        if batch is not None and any(not req.finished() for req in batch.reqs):
            return False
    from evidence import drain_ok
    return drain_ok(snapshot)
