"""Bind certified, zero-allocation history views after the scheduler selects a decode."""
from functools import wraps
from os import environ


def release_turn(scheduler):
    previous = getattr(scheduler, "_osdi_cohort_turn_views", ())
    if not previous:
        return
    scheduler._osdi_cohort_turn_views = ()
    for obj, proof, lease in previous:
        if obj.get("native_reuse") is lease:
            if proof.owner.native_reuse is not lease or proof.rid not in lease.readers:
                raise RuntimeError("scheduled native-view reference lost its owner")
            lease.detach(proof.owner)


def scheduled_readers(scheduler, batch, active):
    if batch is None or not batch.forward_mode.is_decode():
        return None
    allocator = scheduler.token_to_kv_pool_allocator
    if allocator.free_group is not None:
        return None
    chunk = scheduler.chunked_req
    waiting = {id(req) for req in scheduler.waiting_queue}
    selected = {}
    slots = set()
    for req in batch.reqs:
        if req.finished():
            continue
        if req is chunk or id(req) in waiting or req.kv.req_pool_idx is None:
            return None
        slot = int(req.kv.req_pool_idx)
        if slot in slots:
            return None
        slots.add(slot)
        obj = active.get(slot)
        if obj is None:
            if getattr(req, "_osdi_host_resident", None) is not None:
                return None
            continue
        proof = obj.get("host_read_proof")
        if (getattr(req, "_osdi_host_resident", None) is not obj
                or obj["metadata_binding"] != (slot, req.rid, obj["shape"].endpoint)
                or proof is None or proof.rid != req.rid or not proof.live()):
            return None
        selected[slot] = obj
    return selected


def note_cohort_gate(scheduler, reason, batch, readers, emit):
    # Emit once per change of scheduled identities and failure, not per token.
    scheduled = tuple(req.rid for req in batch.reqs if not req.finished()) if batch is not None else ()
    visible = tuple(obj["id"] for obj in readers.values()) if readers is not None else ()
    mark = (reason, scheduled, visible)
    if mark != getattr(scheduler, "_osdi_cohort_gate_mark", None):
        scheduler._osdi_cohort_gate_mark = mark
        emit("online_cohort_gate", reason=reason, scheduled=scheduled, visible_readers=visible,
             waiting_count=len(scheduler.waiting_queue), chunked=scheduler.chunked_req is not None)


def planned(scheduler, batch, active, cap, emit, *, candidate):
    import full_tp
    selected = scheduled_readers(scheduler, batch, active)
    eligible = selected is not None and 2 <= len(selected) <= 4
    scope = full_tp.cohort_scope(batch)
    if not full_tp.unanimous("scheduler_cohort_present", scope, eligible):
        note_cohort_gate(scheduler, "reader_geometry_or_count", batch, selected, emit)
        return
    paid = tuple((obj["id"], lease.lease_id) for obj in selected.values()
                 if (lease := obj.get("native_reuse")) is not None and not lease.closed)
    if not full_tp.unanimous("scheduler_paid_view_present", full_tp.cohort_scope(batch), bool(paid)):
        note_cohort_gate(scheduler, "no_paid_view", batch, selected, emit)
        return
    waiting = len(scheduler.waiting_queue)
    chunk = scheduler.chunked_req
    queued = bool(waiting or chunk is not None)
    before = {slot: obj.get("native_reuse") for slot, obj in selected.items()}
    retain_mark = tuple((slot, obj["id"], id(obj["host_read_proof"]), id(before[slot]))
                        for slot, obj in selected.items())
    schedule_mark = (retain_mark, tuple(req.rid for req in batch.reqs if not req.finished()), bool(waiting),
                     chunk.rid if chunk is not None else None)
    changed = getattr(scheduler, "_osdi_cohort_last_scheduled", None) != schedule_mark
    allocator = scheduler.token_to_kv_pool_allocator
    capacity = allocator.available_size()
    if candidate:
        from cohort_execution import update
    else:
        from cohort_views import update
    status = update(scheduler, batch, selected, cap, emit)
    added = []
    for slot, obj in selected.items():
        new = obj.get("native_reuse")
        if new is not None and new is not before[slot]:
            if before[slot] is not None:
                raise RuntimeError("scheduled history reassigned a live lease")
            added.append((obj, obj["host_read_proof"], new))
    if queued and added:
        # Only lend these references for the already-selected pure decode.
        # Before the next native admission scan, restore the original lease's
        # lifetime. The stock lease fences any actual use at final detach.
        scheduler._osdi_cohort_turn_views = tuple(added)
    if capacity != allocator.available_size():
        raise RuntimeError("scheduled history attachment changed the native budget")
    if changed:
        scheduler._osdi_cohort_last_scheduled = schedule_mark
        emit("online_cohort_scheduled", candidate=candidate, scheduled=list(schedule_mark[1]),
             readers=[obj["id"] for obj in selected.values()], waiting_count=waiting,
             chunked=chunk.rid if chunk is not None else None, status=status,
             attached=[obj["id"] for obj, _, _ in added], prior_views=list(paid),
             native_free_before=capacity, native_free_after=allocator.available_size(),
             transient=bool(queued and added))


def install():
    from missing_suffix.execution import PARTIAL_NATIVE_PAGES

    mode = environ["OSDI_ONLINE_COHORT_RULE"]
    reference = environ.get("OSDI_TP8_INDEPENDENT_REFERENCE") == "1"
    if mode == "off":
        disabled = ("OSDI_CEILING_DIRECT_VIEW", "OSDI_PACKED_FRAME_RETENTION",
                    "OSDI_STRICT_MULTI_SHARE", "OSDI_STRICT_STEP_READ_PLAN",
                    "OSDI_JOIN_READY_HISTORY_VIEW", "OSDI_STRICT_PARTIAL_SHARED_RANGE",
                    "OSDI_STRICT_PARTIAL_NATIVE_PAGES")
        if (not reference or PARTIAL_NATIVE_PAGES != 0
                or any(environ.get(key) != "0" for key in disabled)):
            raise ValueError("online cohort off requires the explicit independent reference and all native-view optimizations disabled")
        return
    if reference:
        raise ValueError("independent reference requires online cohort off")
    import resident
    from sglang.srt.managers.scheduler import Scheduler

    if mode not in ("simple", "execution") or PARTIAL_NATIVE_PAGES < 2:
        raise ValueError("invalid online cohort mode or native-view cap")
    if (environ.get("OSDI_STRICT_MULTI_SHARE") != "1"
            or environ.get("OSDI_STRICT_STEP_READ_PLAN") != "1"):
        raise ValueError("online cohort native views require the attested per-step read planner")
    original = Scheduler.get_next_batch_to_run

    @wraps(original)
    def next_batch(scheduler, *args, **kwargs):
        release_turn(scheduler)
        result = original(scheduler, *args, **kwargs)  # Original admissions and decode allocation execute first.
        if resident.ACTIVE:
            planned(scheduler, result.batch_to_run, resident.ACTIVE, PARTIAL_NATIVE_PAGES, resident.write,
                    candidate=mode == "execution")
        return result

    Scheduler.get_next_batch_to_run = next_batch
