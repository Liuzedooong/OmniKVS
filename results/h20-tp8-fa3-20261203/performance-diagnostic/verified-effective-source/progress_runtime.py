"""Supply live scheduler facts to the same planner from the two worker actors."""
from dataclasses import dataclass
from itertools import count
from os import environ, getpid
from hashlib import sha256
from math import isfinite
import json
from pathlib import Path
from weakref import ref

from history_plan import select_plan


MODE = environ.get("OSDI_HISTORY_PLAN_MODE", "simple")
PRICE_PATH = environ.get("OSDI_HISTORY_PLAN_PRICE")
PRICE_SHA = environ.get("OSDI_HISTORY_PLAN_PRICE_SHA256")
IDS = count(1)
PRICE = None
TP2 = environ.get("OSDI_FULL_HISTORY_TP_SIZE", "1") in ("2", "8")
USE_WORK_INCUMBENT = TP2 and environ.get("OSDI_TP2_USE_WORK_INCUMBENT") == "1"
if TP2:
    import tp2_prices
    ADMISSION_PRICE = tp2_prices.Source("admission")
    COHORT_PRICE = tp2_prices.Source("cohort")
if MODE not in ("simple", "joint"):
    raise ValueError("unknown history plan mode")
if PRICE_PATH and not TP2:
    blob = Path(PRICE_PATH).read_bytes()
    if sha256(blob).hexdigest() != PRICE_SHA:
        raise ValueError("history plan price seal mismatch")
    PRICE = json.loads(blob)


@dataclass
class Decision:
    site: str
    action: str
    generation: int
    snapshot: dict
    result: dict
    executed: bool = False
    retired: bool = False

    def trace(self):
        return dict(site=self.site, mode=MODE, pid=getpid(), plan_id=f"{getpid()}:{self.generation}",
                    generation=self.generation, action=self.action, **self.snapshot)


def _quote(site, default, candidates, progress, evidence, snapshot, emit, *, available=None, force=None):
    decision = select_plan(default, candidates, progress=progress, evidence=evidence, available=available)
    if force is not None:
        if force not in candidates or force in decision["rejected"]:
            raise RuntimeError("controlled TP2 comparison path failed actual planner eligibility")
        decision = dict(decision, action=force, reason="controlled_tp2_calibration")
    witness = Decision(site, decision["action"], next(IDS), snapshot, decision)
    emit("history_plan_quote", **witness.trace(), selector=decision, default=default, progress=progress,
         candidates=candidates, evidence=evidence, available=available)
    return witness


def invalidate(witness, reason, emit):
    if not witness.retired:
        witness.retired = True
        emit("history_plan_invalidated", **witness.trace(), reason=reason, executed=witness.executed)


def _remaining(req):
    return max(0, req.sampling_params.max_new_tokens - len(req.output_ids))


def _fixed_output(req):
    p = req.sampling_params
    return (p.ignore_eos and not p.stop_token_ids and not p.stop_strs and not p.stop_regex_strs)


def _matched_admission_pair(adder, req, running, waiter, key, backup):
    if waiter is not None and waiter is not req:
        return None, "waiting_source_unproven"
    if PRICE is None or PRICE.get("schema") != "same_point_admission_paired_v1":
        return None, "no_admission_price"
    if (key != PRICE["shape"] or len(running) != 1 or adder.can_run_list
            or adder.waiting_queue_len != 1 or req.output_ids):
        return None, "different_live_shape"
    peer, = running
    if (not all(_fixed_output(r) for r in (req, peer))
            or peer.sampling_params.max_new_tokens != PRICE["active_output_tokens"]
            or not PRICE["active_progress_range"][0] <= len(peer.output_ids) <= PRICE["active_progress_range"][1]):
        return None, "different_visible_progress"

    import torch
    device = torch.cuda.get_device_properties(backup.gpu_slab.device)
    uuid = str(getattr(device, "uuid", ""))
    if uuid and not uuid.startswith("GPU-"):
        uuid = "GPU-" + uuid
    allocator = adder.tree_cache.token_to_kv_pool_allocator
    capacity = getattr(allocator, "size_full", getattr(allocator, "size", None))
    if uuid != PRICE["physical_gpu"] or capacity != PRICE["native_slots"]:
        return None, "different_or_unverified_device_budget"
    pair = PRICE["rolling_minus_native_quote_group_ms"]
    if len(pair) != 2 or not all(isfinite(v) for v in pair) or pair[0] > pair[1]:
        return None, "invalid_paired_price"
    return pair, "matched_whole_group_pair_from_quote"


def _prepared_source(prepared):
    # The actual ordinary pin guards these source representations. A frame
    # without a retained capture lease is logged without a generation claim.
    rows = tuple((frame.key, frame.request.component, frame.representation,
                  getattr(frame.lease, "ticket_id", None), getattr(frame.lease, "generation", None))
                 for frame in prepared.plan.sources)
    return dict(frame_digest=sha256(repr(rows).encode()).hexdigest(),
                generation_tagged_frames=sum(row[4] is not None for row in rows))


def admission_quote(adder, req, running, key, packed, shape, ticket, prepared, backup,
                    stock, stamp, emit, *, free, total, state_bytes, workspace, native_legal=True):
    # The caller has already verified same ticket, prefill slice and both
    # resource paths. The quote itself does not allocate or probe more rows.
    handle = req.cache_request_handle
    waiter = getattr(adder, "_osdi_route_next", None)
    waiting = tuple(r for r in getattr(adder, "_osdi_route_waiters", ()) if not r.finished())
    if not native_legal:
        delta, reason = None, "native_destination_requires_eviction"
    else:
        delta, reason = (None, "no_tp2_price") if TP2 else _matched_admission_pair(adder, req, running, waiter, key, backup)
    attached = (req, *running, *adder.can_run_list)
    if TP2:
        known = {r.rid for r in attached}
        attached += tuple(r for r in waiting if r.rid not in known)
    elif waiter is not None and waiter is not req and not waiter.finished():
        attached += (waiter,)
    progress = {r.rid: dict(milestone="finish_current_request", maximum_remaining_outputs=_remaining(r))
                for r in attached}
    candidates = {"rolling": dict(progress=progress, peak={"native_slots": 0}, work_scope=None)}
    if native_legal:
        candidates["native"] = dict(progress=progress, peak={"native_slots": shape.missing}, work_scope=None)
    evidence = None
    force = None
    if TP2 and native_legal:
        shape_key = (tp2_prices.admission_shape(adder, req, running, waiter, key, free=free, native_demand=total)
                     if ADMISSION_PRICE.enabled() else None)
        bounds, evidence, reason, force = ADMISSION_PRICE.quote(
            (req.rid, handle.attempt_id),
            shape_key, "native", {"native": "native", "rolling": "rolling"},
            adder.tree_cache.token_to_kv_pool_allocator, backup.gpu_slab.device, emit)
        for route, pair in bounds.items():
            candidates[route].update(paired_ms=pair, paired_against="native")
    if delta is not None:
        evidence = dict(price_source=PRICE_SHA, source_prices=PRICE["source_sha256"],
                        scope="measured_paired_group_finish_from_locked_quote",
                        compilation_conditions=PRICE["compilation_conditions"])
        candidates["rolling"].update(paired_ms=delta, paired_against="native")
    # The simple arm preserves the existing native-first rule. Suppress only
    # the new comparison. Both arms still build the same candidate facts.
    safe_default = stock if stock in candidates else "rolling"
    old = getattr(req, "_osdi_history_plan_admission", None)
    if old is not None and not old[1].retired and not old[1].executed:
        invalidate(old[1], "fresh_locked_quote", emit)
    snapshot = dict(rid=req.rid, attempt_id=handle.attempt_id, anchor=int(ticket.anchor),
                    source=stamp["read_ticket_digest"], actor_decision_id=stamp["decision_id"],
                    source_plan_id=id(prepared.plan), source_pin_id=id(ticket.pin),
                    preparation_frames=len(prepared), prepared_source=_prepared_source(prepared),
                    price_status=reason, shape=key, already_native_head_tokens=shape.head,
                    native_destination_tokens=shape.missing, rolling_destination_tokens=0,
                    native_demand_tokens=total, packed_demand_tokens=packed,
                    known_waiting_count=adder.waiting_queue_len, actor_hard_guards=True,
                    private_owner_workspace_bytes=workspace, state_stage_bytes=state_bytes,
                    waiting_consumer=(dict(rid=waiter.rid,
                                          attempt_id=getattr(waiter.cache_request_handle, "attempt_id", None),
                                          blocked_prepare="unknown")
                                      if waiter is not None and waiter is not req else None),
                    observed_consumers=[dict(rid=r.rid, remaining=_remaining(r)) for r in attached])
    witness = _quote("admission", safe_default, candidates, progress, evidence if MODE == "joint" else None,
                     snapshot, emit, available={"native_slots": free}, force=force)
    req._osdi_history_plan_admission = (handle, witness, None)
    return witness.action, witness.result["reason"], witness


def admission_submit(req, witness, actual, status, loaded, emit):
    if witness is None:
        return
    bound = getattr(req, "_osdi_history_plan_admission", None)
    if bound is None or bound[0] is not req.cache_request_handle or bound[1] is not witness:
        invalidate(witness, "admission_attempt_changed", emit)
        return
    emit("history_plan_submit", **witness.trace(), actual=actual, status=status, actual_native_tokens=loaded)
    if status == "committed":
        obj = getattr(req, "_osdi_host_resident", None)
        req._osdi_history_plan_admission = (*bound[:2], (actual, obj))
        origin = dict(admission_plan_id=witness.trace()["plan_id"], generation=witness.generation,
                      attempt_id=bound[0].attempt_id, route=actual,
                      source=witness.snapshot["prepared_source"])
        req._osdi_history_plan_origin = (bound[0], origin)
        if actual == "rolling" and obj is not None:
            obj["_osdi_history_plan_origin"] = origin
    elif status != "return_to_ordinary":
        invalidate(witness, "native_requote", emit)
        del req._osdi_history_plan_admission


def capture_admission(batch, emit):
    """Called at the result boundary, before the scheduler retires this attempt."""
    if not batch.forward_mode.is_extend():
        return ()
    result = []
    for req in batch.reqs:
        bound = getattr(req, "_osdi_history_plan_admission", None)
        if bound is None or bound[2] is None:
            continue
        handle, witness, (actual, obj) = bound
        if witness.retired or witness.executed:
            continue
        live = getattr(req, "_osdi_host_resident", None)
        if (handle is not req.cache_request_handle or (actual == "rolling" and (obj is None or obj is not live))
                or (actual == "native" and live is not None)):
            invalidate(witness, "admission_execution_binding_changed", emit)
            del req._osdi_history_plan_admission
            continue
        proof = live.get("host_read_proof") if live is not None else None
        receipt = proof.receipt() if proof is not None else None
        result.append((witness, actual, receipt))
        del req._osdi_history_plan_admission
    return result


def admission_executed(batch, execution, emit):
    for witness, actual, receipt in execution:
        witness.executed = True
        emit("history_plan_executed", **witness.trace(), actual=actual, actor="scheduler_prefill_result",
             forward_iter=batch.forward_iter, batch_rids=[r.rid for r in batch.reqs], actual_host_source=receipt)


def consumer_attempts(batch):
    return tuple((r.rid, getattr(r.cache_request_handle, "attempt_id", None))
                 for r in batch.reqs if not r.finished())


def cohort_quote(scheduler, batch, active, plan, emit):
    from cohort_execution import comparable

    facts = plan.facts
    reqs = tuple(r for r in batch.reqs if not r.finished())
    progress = {r.rid: "next_decode_step" for r in reqs}
    keys, scope = comparable(plan)
    evidence = facts.get("price_evidence") if scope == "measured_batch" else None
    work = (
        "host_pages", "expansions", "pipeline_boundaries", "new_pages",
        "restore_pages", "prefill_tokens",
    )
    candidates = {}
    for action, details in facts["plans"].items():
        coverage = facts["query_coverage"][action]
        counters = {k: details[k] for k in work}
        counters.update(native_query_pages=coverage["native_query_pages"],
                        host_query_pages=coverage["host_query_pages"])
        item = dict(progress=progress, work=counters, work_scope=scope if action in keys else None,
                    peak={"native_slots": details["new_pages"] * scheduler.token_to_kv_pool_allocator.page_size})
        if evidence:
            item.update(stages=[("one_batch", (), details["time_ms"])],
                        ends={rid: "one_batch" for rid in progress})
        candidates[action] = item
    default = plan.action if MODE == "simple" else "rolling"
    force = None
    tp2_price_status = None
    if USE_WORK_INCUMBENT and not COHORT_PRICE.enabled():
        # Retain the actor's legal work-based choice when no timing model
        # orders the candidates; the joint resource guards still apply.
        default = plan.action
        tp2_price_status = "work_incumbent"
    if TP2 and COHORT_PRICE.enabled():
        import torch
        shape_key, actions = tp2_prices.cohort_shape(batch, plan)
        bounds, paired_evidence, tp2_price_status, force = COHORT_PRICE.quote(
            consumer_attempts(batch), shape_key, default, actions,
            scheduler.token_to_kv_pool_allocator, torch.cuda.current_device(), emit)
        if paired_evidence:
            evidence = paired_evidence
            for action, pair in bounds.items():
                candidates[action].update(paired_ms=pair, paired_against=default)
    if MODE == "simple":
        # Keep the exact policy the simple arm already used. The actor gets
        # all mappings, and actual eligibility still comes from its offer.
        submitted = {key: dict(value, work_scope=None) for key, value in candidates.items()}
    else:
        submitted = candidates
    readers = []
    paid = {}
    for obj, proof, ticket, pin, _, source_plan, lease in plan.snapshot[1]:
        version = proof.receipt()
        readers.append(dict(rid=obj["id"], attempt_id=ticket.key[-1].attempt_id,
                            read_ticket_digest=version["read_ticket_digest"],
                            version_digest=version["version_digest"], source_plan_id=id(source_plan),
                            pin_id=id(pin), already_paid_lease=lease.lease_id if lease is not None else None,
                            admission_origin=obj.get("_osdi_history_plan_origin")))
        if lease is not None:
            paid[lease.lease_id] = lease.pages * scheduler.token_to_kv_pool_allocator.page_size
    origins = [dict(rid=r.rid, **o[1]) for r in reqs
               if (o := getattr(r, "_osdi_history_plan_origin", None)) is not None
               and o[0] is r.cache_request_handle]
    snapshot = dict(readers=readers, already_paid_view_slots=paid,
                    consumer_attempts=consumer_attempts(batch), consumer_admission_origins=origins,
                    assignments={key: {rid: lease.lease_id for rid, lease in values.items()}
                                 for key, values in plan.choices.items()}, comparable_scope=scope,
                    query_coverage=facts["query_coverage"], actor_default=plan.action,
                    tp2_price_status=tp2_price_status,
                    native_free_before=scheduler.token_to_kv_pool_allocator.available_size(),
                    ordinary_source=facts.get("continuity", {}).get("ordinary_native_loads", []))
    return _quote("cohort", default, submitted, progress, evidence if MODE == "joint" else None,
                  snapshot, emit, available={"native_slots": scheduler.token_to_kv_pool_allocator.available_size()},
                  force=force)


def _row(slot, obj, lease):
    return slot, (obj.get("host_read_proof") if obj is not None else None), lease


def cohort_submit(scheduler, batch, active, witness, mark, outcome, emit):
    witness.snapshot["actor_decision_id"] = mark["decision_id"]
    if outcome != "committed":
        emit("history_plan_submit", **witness.trace(), status=outcome, actual=None, views={})
        invalidate(witness, outcome, emit)
        return
    members = []
    views = {}
    for req in batch.reqs:
        if not req.finished():
            slot = int(req.kv.req_pool_idx)
            obj = active.get(slot)
            lease = obj.get("native_reuse") if obj is not None else None
            members.append((slot, obj, lease))
            if lease is not None:
                views[req.rid] = lease.lease_id
    layout = tuple((slot, ref(proof) if proof is not None else None, ref(lease) if lease is not None else None)
                   for slot, proof, lease in (_row(*record) for record in members))
    for _, obj, _ in members:
        if obj is not None:
            previous = obj.get("_osdi_history_plan_cohort")
            if previous is not None:
                invalidate(previous[0], "successor_quote_committed", emit)
            obj["_osdi_history_plan_cohort"] = (witness, layout)
    emit("history_plan_submit", **witness.trace(), status=outcome, actual=witness.action, views=views,
         actual_new_view_slots=0,
         native_free_after=scheduler.token_to_kv_pool_allocator.available_size())


def _matches(value, handle):
    return value is None if handle is None else value is not None and handle() is value


def cohort_executed(plan, reads, step, consumer_attempts, emit):
    members = [r for r in plan.rows if r.obj is not None]
    if not members:
        return
    held = members[0].obj.get("_osdi_history_plan_cohort")
    if held is None:
        return
    witness, layout = held
    if witness.retired:
        return
    real = tuple(_row(r.slot, r.obj, r.reuse) for r in plan.rows)
    if (tuple(consumer_attempts) != witness.snapshot["consumer_attempts"] or len(real) != len(layout)
            or any(a[0] != b[0] or not _matches(a[1], b[1]) or not _matches(a[2], b[2])
                   for a, b in zip(real, layout))
            or any((p := r.obj.get("_osdi_history_plan_cohort")) is None or p[0] is not witness for r in members)):
        invalidate(witness, "actual_batch_or_lease_changed", emit)
        return
    if witness.executed:
        return
    witness.executed = True
    views = {r.obj["id"]: r.reuse.lease_id for r in members if r.reuse is not None}
    emit("history_plan_executed", **witness.trace(), actual=witness.action, actor="strict_multi_decode",
         step=step, plan_nonce=id(plan), step_lead=members[0].obj["id"], views=views,
         physical_host_pages=reads[0], expansion_launches=reads[1], ordinary_rows=len(plan.rows)-len(members))
    return f"{getpid()}:{witness.generation}"
