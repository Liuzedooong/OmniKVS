"""Connect a shared selection to v2's certified allocations and read plans."""

from itertools import count
from os import environ
from time import monotonic_ns

MODE = environ.get("OSDI_JOINT_HISTORY_MODE", "independent")
if MODE not in ("independent", "joint", "always-attach"):
    raise ValueError("invalid OSDI_JOINT_HISTORY_MODE")
PAGE, BLOCK = 256, 32
_CLOCK = count(1)
_RESULT_STATES = {}


def live_proof(obj):
    proof = obj.get("host_read_proof")
    return proof if proof is not None and proof.rid == obj["id"] and proof.live() else None


def decision(site, options, facts, default, emit, *, rid=None, attempt_id=None, lease_id=None, selected_plan=None):
    from joint_history_choice import choose

    options = tuple(options)
    mode = "independent" if MODE == "always-attach" else MODE
    action = selected_plan
    if action is None:
        action = ("attach" if MODE == "always-attach" and "attach" in options else
                  choose(site, options, facts, default=default, mode=mode))
    if action not in options:
        raise ValueError(f"illegal online history action {site} {action}")
    mark = dict(decision_id=f"{MODE}:{next(_CLOCK)}", site=site, mode=MODE, action=action,
                rid=rid, attempt_id=attempt_id, lease_id=lease_id)
    emit("joint_history_choice", **mark, options=list(options), default=default,
         observed_monotonic_ns=monotonic_ns(), **facts)
    return action, mark


def result(emit, mark, actual, status, *, lease_id=None, **proof):
    if mark is None:
        return
    row = dict(mark)
    if lease_id is not None:
        row["lease_id"] = lease_id
    emit("joint_history_result", **row, actual=actual, status=status,
         observed_monotonic_ns=monotonic_ns(), **proof)


def stamp(obj):
    proof = obj.get("host_read_proof")
    if proof is None:
        return [obj["id"], None]
    cached = obj.get("_osdi_joint_proof_stamp")
    if cached is None or cached[0] is not proof:
        receipt = proof.receipt()
        row = [obj["id"], obj["anchor"], proof.owner.ticket.key[-1].attempt_id,
               receipt["version_digest"], receipt["read_ticket_digest"]]
        cached = proof, row
        obj["_osdi_joint_proof_stamp"] = cached
    return cached[1]


def facts_for(site, rows, all_bound, private, retained, boundary):
    objects = list(all_bound)
    return dict(readers=[obj["id"] for obj in objects], batch_readers=list(private),
                ordinary_rows=len(rows)-len(private),
                source_pages=[obj["shape"].missing_pages for obj in objects],
                ready_pages=[retained[obj["id"]].pages if obj["id"] in retained else 0 for obj in objects],
                plan_key=[site, [stamp(obj) for obj in objects], list(rows),
                          [[rid, lease.lease_id, lease.pages] for rid, lease in retained.items()],
                          boundary])


def batch_context(batch, active):
    rows = [req.rid for req in batch.reqs if not req.finished()]
    all_bound = [obj for obj in active.values() if live_proof(obj) is not None]
    by_id = {obj["id"]: obj for obj in all_bound}
    private = {rid: (row, by_id[rid]) for row, rid in enumerate(rows) if rid in by_id}
    return rows, all_bound, private


def actual_retained(objects):
    retained = {}
    for obj in objects:
        lease = obj.get("native_reuse")
        if lease is not None and not lease.closed and live_proof(obj) is not None:
            lease.assert_reader(obj, check_live=True)
            retained[obj["id"]] = lease
    return retained


def remaining_work(private, retained, *, new_pages=0):
    from history_ranges import choose as choose_range
    from step_read_plan import bind_step_reads

    def blocks(n):
        return (n + BLOCK - 1) // BLOCK

    remaining = {rid: obj["shape"].missing_pages - (retained[rid].pages if rid in retained else 0)
                 for rid, (_, obj) in private.items()}
    whole = bind_step_reads(private, PAGE, retained)
    selected = choose_range(private, retained, whole, PAGE, BLOCK)
    groups = [step.plan for step in whole]
    boundaries = 0
    if selected is not None:
        groups.append(selected.step.plan)
        boundaries = sum(count > 0 for pair in selected.tails for _, count in pair)
    saved_pages = sum((g.end - g.begin) * (len(g.owners) - 1) for g in groups)
    saved_blocks = sum(blocks(g.end - g.begin) * (len(g.owners) - 1) for g in groups)
    tails = dict(remaining)
    for g in groups:
        for proof in g.owners:
            tails[proof.rid] -= g.end - g.begin
    return dict(host_pages=sum(remaining.values())-saved_pages,
                expansions=sum(map(blocks, remaining.values()))-saved_blocks,
                common_pages=sum(g.end - g.begin for g in groups),
                private_pages=tails, new_pages=new_pages, restore_pages=new_pages, prefill_tokens=0,
                pipeline_boundaries=boundaries,
                shared_ranges=[[g.begin, g.end, [p.rid for p in g.owners]] for g in groups],
                retained_pages={rid: lease.pages for rid, lease in retained.items()})


def _candidate_key(batch, first, second, lease):
    return (lease, first.get("host_read_proof"), second.get("host_read_proof"),
            tuple(req.rid for req in batch.reqs if not req.finished()))


def ready_rolling_cached(batch, first, second, lease):
    held = second.get("_osdi_joint_ready_wait")
    return held is not None and all(a is b for a, b in zip(held[:3],
                                                         _candidate_key(batch, first, second, lease)[:3])) and (
        held[-1] == tuple(req.rid for req in batch.reqs if not req.finished()))


def ready_view(scheduler, batch, active, first, second, lease, cap, stock, emit):
    from partial_native import _signature

    a, b = live_proof(first), live_proof(second)
    if (a is None or b is None or a.owner.ticket is b.owner.ticket
            or first["shape"].head != second["shape"].head
            or tuple(first["layers"]) != tuple(second["layers"])
            or not 0 < lease.pages < min(cap, second["shape"].missing_pages)
            or _signature(first, lease.pages) != lease.key or _signature(second, lease.pages) != lease.key
            or second["id"] in lease.readers or getattr(b.owner, "native_reuse", None) is not None):
        return False, None
    lease.assert_reader(first, check_live=True)
    rows, objects, private = batch_context(batch, active)
    if first["id"] not in private or second["id"] not in private:
        return False, None
    existing = actual_retained(objects)
    if existing.get(first["id"]) is not lease or not lease.ready.query():
        return False, None
    attached = dict(existing)
    attached[second["id"]] = lease
    before, after = remaining_work(private, existing), remaining_work(private, attached)
    facts = facts_for("ready_view", rows, objects, private, existing,
                      [second["id"], first["shape"].head // PAGE, lease.pages])
    facts.update(plans={"rolling": before, "attach": after}, common_pages=before["common_pages"],
                 new_pages=0, version_checked=True, same_progress=True, commit_ready=True,
                 ready_pages=[attached[obj["id"]].pages if obj["id"] in attached else 0 for obj in objects])
    action, mark = decision("ready_view", ("rolling", "attach"), facts, "attach" if stock else "rolling",
                            emit, rid=second["id"], attempt_id=b.owner.ticket.key[-1].attempt_id,
                            lease_id=lease.lease_id)
    if action == "rolling":
        second["_osdi_joint_ready_wait"] = _candidate_key(batch, first, second, lease)
        result(emit, mark, "rolling", "retained_stock_path", host_span=before["shared_ranges"])
    return action == "attach", mark


def materialized(obj, lease, emit, mark, actual):
    if mark is not None:
        obj["_osdi_joint_view"] = (lease, obj["host_read_proof"], mark["decision_id"])
    result(emit, mark, actual, "committed", lease_id=lease.lease_id)


def view_build(scheduler, batch, active, obj, key, pages, reserve, emit, signature, *, queue_proof=None):
    from types import SimpleNamespace

    rows, objects, private = batch_context(batch, active)
    if not batch.forward_mode.is_decode() or obj["id"] not in private:
        return not scheduler.waiting_queue, None  # The stock allocation is still legal.
    retained = actual_retained(objects)
    before = remaining_work(private, retained)
    candidate = SimpleNamespace(pages=pages, lease_id=None)
    future = dict(retained)
    for rid, (_, reader) in private.items():
        if (reader.get("native_reuse") is None and not reader.get("native_reuse_reclaimed")
                and signature(reader, pages) == key):
            future[rid] = candidate
    after = remaining_work(private, future, new_pages=pages)
    facts = facts_for("view_build", rows, objects, private, retained,
                      [obj["id"], obj["shape"].head // PAGE, pages])
    facts.update(common_pages=before["common_pages"], new_pages=pages,
                 private_build_conflict=after["expansions"] > before["expansions"],
                 free_slots=scheduler.token_to_kv_pool_allocator.available_size(), reserve_slots=reserve,
                 version_checked=True,
                 same_progress=(len(objects) == len(active) == len(private)
                                and (not scheduler.waiting_queue or queue_proof is not None)),
                 commit_ready=(len(objects) == len(active) == len(private)
                               and (not scheduler.waiting_queue or queue_proof is not None)),
                 protected_queue=queue_proof, keeps_host_merge_order=queue_proof is not None,
                 plans={"rolling": before, "build": after})
    proof = live_proof(obj)
    action, mark = decision("view_build", ("rolling", "build"), facts, "build", emit,
                            rid=obj["id"], attempt_id=proof.owner.ticket.key[-1].attempt_id)
    if action == "rolling":
        result(emit, mark, "rolling", "kept_streaming")
    return action == "build", mark


def host_range(plan, group, step_read, emit):
    choices = getattr(plan, "_osdi_joint_host_choices", None)
    if choices is None:
        choices = {}
        object.__setattr__(plan, "_osdi_joint_host_choices", choices)
    if step_read in choices:
        return choices[step_read]
    objects = [row.obj for row in plan.rows if row.obj is not None]
    rows = [row.obj["id"] if row.obj is not None else f"ordinary:{row.slot}" for row in plan.rows]
    retained = {row.obj["id"]: row.reuse for row in plan.rows if row.obj is not None and row.reuse is not None}
    private = {rid: (i, row.obj) for i, (rid, row) in enumerate(zip(rows, plan.rows)) if row.obj is not None}
    ids = [proof.rid for proof in group.owners]
    structure = (tuple(rows), group.begin, group.end,
                 tuple((id(p), id(p.owner.ticket)) for p in group.owners),
                 tuple((k, id(v), v.pages) for k, v in retained.items()))
    lead = private[ids[0]][1]
    previous = lead.get("_osdi_joint_range")
    if previous is not None and previous[0] == structure:
        choices[step_read] = previous[1]
        return previous[1]
    facts = facts_for("host_range", rows, objects, private, retained, [group.begin, group.end, ids])
    prior = []
    for obj in objects:
        picked = obj.get("_osdi_joint_view")
        if picked is not None and picked[0] is obj.get("native_reuse") and picked[1] is live_proof(obj):
            prior.append(picked[2])
    facts.update(common_pages=group.end-group.begin, new_pages=0,
                 upstream_view_decisions=sorted(set(prior)), version_checked=True,
                 same_progress=True, commit_ready=all(p.live() for p in group.owners),
                 host_span=[group.begin, group.end], range_readers=ids)
    choices[step_read] = decision("host_range", ("shared_range", "rolling"), facts, "shared_range", emit)
    lead["_osdi_joint_range"] = structure, choices[step_read]
    return choices[step_read]


def host_result(plan, emit, mark, actual, status, group):
    key = mark["decision_id"], actual, status
    if key in _RESULT_STATES:
        return
    _RESULT_STATES[key] = None
    if len(_RESULT_STATES) > 256:
        del _RESULT_STATES[next(iter(_RESULT_STATES))]
    result(emit, mark, actual, status, host_span=[group.begin, group.end],
           batch_readers=[proof.rid for proof in group.owners],
           batch_nonce=id(plan), decode_step=plan._osdi_joint_decode_step,
           step_lead_rid=plan._osdi_joint_step_lead)
    previous = getattr(plan, "_osdi_joint_witness", ())
    object.__setattr__(plan, "_osdi_joint_witness", (*previous, mark["decision_id"]))


def native_route(adder, req, total, state_reserve, args, verdict):
    import resident
    from missing_suffix.source import select
    from sglang.srt.mem_cache.unified_cache.components.base import ComponentType

    if not req.host_hit_length:
        return None, None
    cache = adder.tree_cache
    restore = getattr(cache.cache_controller.l2_transfer_engine, "rev9_restore", None)
    scope = req.cache_request_handle, req.best_match_node
    own_ticket = restore is not None and any(key[0] == req.rid and key[1] == scope[1] and key[-1] == scope[0]
                                              for key in restore.pending)
    carried = getattr(req, "_osdi_joint_rolling_ticket", None) == scope
    options = ("native",)
    choice = None
    if (scope[0] is not None and not cache.ongoing_load_back and (not own_ticket or carried)
            and not getattr(req, "session_id", None) and len(req.prefix_indices)
            and adder.prefill_delayer_single_pass is None):
        choice = select(cache, req, ComponentType.MAMBA)
        if choice is not None:
            packed = choice[0].shape.packed_budget(total)
            if not isinstance(adder._select_prefill_admission(req, total_tokens=packed, **args), verdict):
                options = ("native", "rolling")
    current = tuple(adder.running_batch.reqs) if adder.running_batch is not None else ()
    rows, bound, private = batch_context(type("Batch", (), {"reqs": current})(), resident.ACTIVE)
    f = facts_for("native_route", rows, bound, private, actual_retained(bound), [req.rid, req.best_match_node])
    f.update(host_tokens=req.host_hit_length, ordinary_restore_in_flight=bool(cache.ongoing_load_back),
             version_checked=False, same_progress=False, commit_ready=False)
    action, mark = decision("native_route", options, f, "native", resident.write, rid=req.rid,
                            attempt_id=getattr(scope[0], "attempt_id", None))
    if action == "rolling":
        from missing_suffix.execution import try_admission
        out = try_admission(adder, req, total, state_reserve, args, verdict, choice=choice, native_rejected=False)
        if any(r is req for r in adder.can_run_list):
            result(resident.write, mark, "rolling", "committed")
            return out, None
        if out is verdict.OTHER:
            req._osdi_joint_rolling_ticket = scope
            result(resident.write, mark, None, "retry")
            return out, None
    return None, mark


def native_result(mark, loaded, committed):
    if mark is None:
        return
    import resident
    result(resident.write, mark, "native" if committed else None, "committed" if committed else "retry",
           native_loaded_tokens=len(loaded[0]) if loaded is not None else 0)
