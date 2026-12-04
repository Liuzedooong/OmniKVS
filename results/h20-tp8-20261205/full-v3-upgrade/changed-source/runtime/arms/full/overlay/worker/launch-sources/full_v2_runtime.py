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


def rolling_fit(req, shape, cap, prices):
    remaining = max(0, req.sampling_params.max_new_tokens - len(req.output_ids))
    max_output = int(os.environ.get("OSDI_ROLLING_MAX_OUTPUT_TOKENS", "256"))
    max_extra = float(os.environ.get("OSDI_ROLLING_MAX_EXTRA_S", "6.0"))
    if max_output <= 0 or not isfinite(max_extra) or max_extra <= 0:
        raise ValueError("invalid Full-v2 online rolling limits")
    price = None if prices is None else prices["mapped_extra_s_per_token"]
    known = price is not None and isfinite(price) and price > 0
    extra = remaining * shape.missing * price if known else None
    allowed = bool(known and shape.missing <= cap and remaining <= max_output and extra <= max_extra)
    reason = ("eligible" if allowed else "missing_loaded_price" if not known else
              "physical_slab_capacity" if shape.missing > cap else
              "remaining_output_limit" if remaining > max_output else "extra_decode_time_limit")
    return allowed, dict(reason=reason, remaining_output_tokens=remaining,
                         max_remaining_output_tokens=max_output,
                         mapped_extra_s_per_token=price, estimated_extra_s=extra,
                         max_extra_s=max_extra, physical_slab_cap_tokens=cap)


def match_signature(req):
    return (req.cache_request_handle, req.best_match_node, req.last_node,
            len(req.prefix_indices), req.host_hit_length)


def sync_waiters(scheduler):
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


def head_allows_backfill(scheduler, head, now=None):
    now = time.monotonic_ns() if now is None else now
    state = head_state(scheduler, head, now)
    wait_s = float(os.environ.get("OSDI_HEAD_MAX_WAIT_S", "18"))
    bypasses = int(os.environ.get("OSDI_HEAD_MAX_BYPASSES", "3"))
    if not 15 <= wait_s <= 20 or not 2 <= bypasses <= 3:
        raise ValueError("Full-v2 head fairness configuration outside requested bounds")
    return (not state["draining"] and now - state["since_ns"] < wait_s * 1e9
            and state["bypasses"] < bypasses)


def record_head_drain(scheduler, head, emit, now=None):
    now = time.monotonic_ns() if now is None else now
    state = head_state(scheduler, head, now)
    if not state["draining"]:
        state["draining"] = True
        if emit is not None:
            emit(head, "full_v2_drain_for_head", waited_s=(now-state["since_ns"])/1e9,
                 admitted_bypasses=state["bypasses"])


def record_backfill(scheduler, head, req, emit, now=None):
    state = head_state(scheduler, head, now)
    state["bypasses"] += 1
    if emit is not None:
        emit(req, "full_v2_backfill_counted", queue_head=head.rid,
             admitted_bypasses=state["bypasses"])
