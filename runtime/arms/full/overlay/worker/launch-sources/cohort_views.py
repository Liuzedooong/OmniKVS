"""Choose the next batch's attachment set before changing any reader's view."""
from dataclasses import dataclass
from itertools import product
from weakref import ref

import joint_runtime as runtime
from joint_history_choice import classify


@dataclass
class Offer:
    snapshot: tuple
    choices: dict
    facts: dict
    action: str
    reason: str


def _state(scheduler, batch, active, cap):
    if not batch.forward_mode.is_decode() or not 2 <= len(active) <= 4:
        return None
    rows, objects, private = runtime.batch_context(batch, active)
    if (len(objects) != len(active) or len(private) != len(objects)
            or any(obj["status"] != "compressed" for obj in objects)):
        return None
    retained = runtime.actual_retained(objects)
    if not retained:
        return None
    if len({id(obj["host_read_proof"].owner.ticket) for obj in objects}) != len(objects):
        return None
    stamp = [tuple(rows), cap, id(scheduler.token_to_kv_pool_allocator)]
    for rid, (_, obj) in private.items():
        p = obj["host_read_proof"]
        lease = retained.get(rid)
        shape = obj["shape"]
        stamp.append((rid, id(obj), id(p), id(p.pages), id(p.owner.ticket), id(p.owner.ticket.pin),
                      id(p.owner.prepared.plan), shape.head, shape.endpoint, tuple(obj["layers"]),
                      id(lease), lease.pages if lease else 0, tuple(lease.readers) if lease else (),
                      bool(lease and lease.ready.query()), bool(obj.get("native_reuse_reclaimed"))))
    from progress_runtime import consumer_attempts
    stamp.append(consumer_attempts(batch))
    return tuple(stamp), rows, objects, private, retained


def offer(scheduler, batch, active, cap, *, price=None):
    from partial_native import _signature
    from step_read_plan import bind_step_reads
    import full_tp
    current = _state(scheduler, batch, active, cap)
    ready = full_tp.unanimous("view_offer_state", full_tp.cohort_scope(batch), current is not None)
    if not ready:
        return None
    stamp, rows, objects, private, retained = current
    eligible = {}
    for rid, (_, obj) in private.items():
        p = obj["host_read_proof"]
        if rid in retained or obj.get("native_reuse_reclaimed") or getattr(p.owner, "native_reuse", None) is not None:
            continue
        compatible = {}
        for sponsor, lease in retained.items():
            donor = private[sponsor][1]
            if (lease.closed or not lease.ready.query() or lease.allocator is not scheduler.token_to_kv_pool_allocator
                    or not 0 < lease.pages < min(cap, obj["shape"].missing_pages)
                    or tuple(donor["layers"]) != tuple(obj["layers"]) or donor["shape"].head != obj["shape"].head
                    or donor["host_read_proof"].owner.ticket is p.owner.ticket
                    or _signature(donor, lease.pages) != lease.key or _signature(obj, lease.pages) != lease.key):
                continue
            compatible[lease.lease_id] = lease
        if compatible:
            eligible[rid] = (None, *compatible.values())
    if not eligible and full_tp.SIZE == 1:
        return None
    # With at most four active compressed readers there are at most nine maps.
    choices, plans, coverage = {}, {}, {}
    for assignment in product(*eligible.values()):
        delta = {rid: lease for rid, lease in zip(eligible, assignment) if lease is not None}
        key = f"map{len(choices)}" if delta else "rolling"
        choices[key] = delta
        views = {**retained, **delta}
        plans[key] = runtime.remaining_work(private, views)
        native = {rid:views[rid].pages if rid in views else 0 for rid in private}
        full = bind_step_reads(private, runtime.PAGE, views)
        full_spans = {(g.plan.begin, g.plan.end, tuple(p.rid for p in g.plan.owners)) for g in full}
        dispatch_kind = ["full" if (begin,end,tuple(rids)) in full_spans else "partial"
                         for begin,end,rids in plans[key]["shared_ranges"]]
        # These are query positions served by each backend, not extra allocated
        # pages, DRAM traffic, or a direct prediction of execution time.
        coverage[key] = dict(native_query_pages_by_reader=native,
                             native_query_pages=sum(native.values()),
                             host_query_pages=sum(obj["shape"].missing_pages-native[rid]
                                                  for rid,(_,obj) in private.items()),
                             common_host_runs=plans[key]["shared_ranges"], dispatch_kind=dispatch_kind,
                             pipeline_boundaries=plans[key]["pipeline_boundaries"])
    candidates = full_tp.cohort_sources(batch, choices, plans, coverage)
    if len(candidates) < 2 or "rolling" not in candidates:
        return None
    # Keep common mappings in lexicographic logical order. The rank-local
    # Cartesian enumeration can number the same mapping differently.
    if full_tp.SIZE > 1:
        others = sorted((k for k in candidates if k != "rolling"),
                        key=lambda k: tuple(sorted((r, full_tp.lease_key(l)) for r,l in choices[k].items())))
        order = [("rolling", "rolling"), *((f"map{i}", k) for i,k in enumerate(others, 1))]
        choices = {a: choices[b] for a,b in order}
        plans = {a: plans[b] for a,b in order}
        coverage = {a: coverage[b] for a,b in order}
    facts = dict(plans=plans, same_progress=True, version_checked=True, commit_ready=True,
                 readers=list(private), ordinary_rows=len(rows)-len(private), query_coverage=coverage)
    if price is not None:
        price(facts)  # A qualified supplier may add like-for-like batch times.
    choice = classify("cohort_views", tuple(choices), facts, default="rolling", mode="joint")
    # Keep the actual owners alive until the synchronous commit; IDs alone
    # must never authorize a later generation that happens to reuse an address.
    keep = tuple((o, o["host_read_proof"], o["host_read_proof"].owner.ticket,
                  o["host_read_proof"].owner.ticket.pin, o["host_read_proof"].pages,
                  o["host_read_proof"].owner.prepared.plan, o.get("native_reuse")) for o in objects)
    return Offer((stamp, keep), choices, facts, choice.action, choice.reason)


def commit(scheduler, batch, active, cap, plan, emit, mark):
    """One scheduler thread. Publish the new reader map only after all attaches."""
    from partial_native import _signature
    import full_tp
    scope = full_tp.cohort_scope(batch)
    current = _state(scheduler, batch, active, cap)
    stable = current is not None and current[0] == plan.snapshot[0]
    if not full_tp.unanimous("view_commit_snapshot", scope, stable):
        runtime.result(emit, mark, None, "requote")
        return "requote"
    _, _, _, private, _ = current
    chosen = plan.choices[plan.action]
    valid = True
    for rid, lease in chosen.items():
        reader = private[rid][1]
        if (getattr(reader["host_read_proof"].owner, "native_reuse", None) is not None or lease.closed or
                not lease.ready.query() or _signature(reader,lease.pages) != lease.key):
            valid = False
            break
    if not full_tp.unanimous("view_commit_lease_validation", scope, valid):
        runtime.result(emit, mark, None, "requote")
        return "requote"
    # The proof of every previously unpaid reader is live at commit. No new
    # buffer or H2D is issued between validation and installing all references.
    before = scheduler.token_to_kv_pool_allocator.available_size()
    failure = None
    try:
        for rid, lease in chosen.items():
            obj = private[rid][1]
            lease.attach(obj)
            lease.assert_reader(obj, check_live=True)
        if scheduler.token_to_kv_pool_allocator.available_size() != before:
            raise RuntimeError("ready view cohort attachment changed available slots")
    except Exception as exc:
        failure = exc
    if not full_tp.unanimous("view_alias_attached", scope, failure is None):
        for rid, lease in reversed(tuple(chosen.items())):
            obj = private[rid][1]
            if obj.get("native_reuse") is lease:
                lease.detach(obj["host_read_proof"].owner)
        runtime.result(emit, mark, None, "rolled_back")
        if failure is not None:
            raise failure
        raise RuntimeError("peer rank failed to attach the same certified view")
    for rid, lease in chosen.items():
        obj = private[rid][1]
        obj["_osdi_joint_view"] = lease, obj["host_read_proof"], mark["decision_id"]
    runtime.result(emit, mark, plan.action, "committed", attached=list(chosen), new_slots=0,
                   leases={rid: v.lease_id for rid,v in chosen.items()})
    return "committed"


def update(scheduler, batch, active, cap, emit, *, price=None, comparison=None):
    import full_tp
    scope = full_tp.cohort_scope(batch)
    local_unpaid = any(obj.get("native_reuse") is None and not obj.get("native_reuse_reclaimed")
                       for obj in active.values())
    if not full_tp.unanimous("cohort_unpaid", scope, local_unpaid):
        return None
    if price is None and active:
        # Only cache a no-change decision. A new consumer, source, or lease
        # will change this key. The underlying read still validates every layer.
        lead = next(iter(active.values()))
        previous = lead.get("_osdi_cohort_unchanged")
        if previous is not None:
            current = _state(scheduler, batch, active, cap)
            cached = (current is not None and comparison is previous[2] and current[0] == previous[0]
                      and all(old() is obj["host_read_proof"] for old, obj in zip(previous[1], current[2])))
        else:
            cached = False
    else:
        cached = False
    if full_tp.unanimous("view_quote_cache_hit", scope, cached):
        return None
    plan = offer(scheduler, batch, active, cap, price=price)
    if plan is None:
        return None
    keys, scope = comparison(plan) if comparison is not None else (tuple(plan.choices), "all_plans")
    facts = dict(plan.facts, comparison_scope=scope, full_comparison_action=plan.action,
                 assignments={k:{rid:v.lease_id for rid,v in a.items()} for k,a in plan.choices.items()})
    from progress_runtime import cohort_quote, cohort_submit
    witness = cohort_quote(scheduler, batch, active, plan, emit)
    full_tp.agreed("view_choice", scope, witness.action)
    facts["reason"] = witness.result["reason"]
    action, mark = runtime.decision("cohort_views", tuple(plan.choices), facts, "rolling", emit,
                                    selected_plan=witness.action)
    plan.action = action
    try:
        outcome = commit(scheduler, batch, active, cap, plan, emit, mark)
    except Exception:
        cohort_submit(scheduler, batch, active, witness, mark, "rolled_back", emit)
        raise
    cohort_submit(scheduler, batch, active, witness, mark, outcome, emit)
    if price is None and outcome == "committed" and not plan.choices[action]:
        lead["_osdi_cohort_unchanged"] = (plan.snapshot[0], tuple(
            ref(member[1]) for member in plan.snapshot[1]), comparison)
    return outcome
