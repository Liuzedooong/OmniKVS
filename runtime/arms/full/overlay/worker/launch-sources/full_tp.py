"""Agreement for the replicated Full scheduler; no rank's physical handles cross."""
import os


SIZE = int(os.environ.get("OSDI_FULL_HISTORY_TP_SIZE", "1"))
if SIZE not in (1, 2, 8):
    raise ValueError("unsupported Full tensor parallel size")


def trace_fields():
    if SIZE == 1:
        return {}
    from torch import distributed as dist

    # The signed launch has one TP group and no DP/PP subdivision. This
    # accessor also works from the observer's polling thread without a vote.
    if not dist.is_initialized():
        return {"pid": os.getpid()}
    if dist.get_world_size() != SIZE:
        raise RuntimeError("Full rank receipt expects the sealed TP-only world")
    return {"pid": os.getpid(), "tp_rank": dist.get_rank()}


def gather(site, scope, local):
    if SIZE == 1:
        return (local,)
    from torch import distributed as dist
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().tp_group.cpu_group
    if not dist.is_initialized() or dist.get_world_size(group) != SIZE or dist.get_backend(group) != "gloo":
        raise RuntimeError("Full TP2 requires the scheduler's two-rank Gloo group")
    if SIZE == 8:
        from osdi_tp8_collective import exchange
        return exchange(group, "full", site, scope, local)
    values = [None] * SIZE
    dist.all_gather_object(values, (site, scope, local), group=group)
    if any(row[:2] != (site, scope) for row in values):
        raise RuntimeError(f"Full TP2 diverged at {site}: {[row[:2] for row in values]!r}")
    return tuple(row[2] for row in values)


def agreed(site, scope, local):
    values = gather(site, scope, local)
    if any(row != values[0] for row in values[1:]):
        raise RuntimeError(f"Full TP2 disagrees on replicated {site}: {values!r}")
    return local


def common(site, scope, local):
    """Return the same valid optional choice or None on both ranks."""
    values = gather(site, scope, local)
    return values[0] if all(row == values[0] for row in values) else None


def unanimous(site, scope, local):
    return all(gather(site, scope, bool(local)))


def intersect(site, scope, local):
    values = gather(site, scope, tuple(local))
    return tuple(entry for entry in values[0] if all(entry in other for other in values[1:]))


def request(req):
    handle = req.cache_request_handle
    return req.rid, getattr(handle, "attempt_id", None)


def owner(obj):
    proof = obj.get("host_read_proof")
    ticket = proof.owner.ticket if proof is not None else None
    attempt = getattr(ticket.key[-1], "attempt_id", None) if ticket is not None else obj.get("_osdi_tp_attempt")
    shape = obj["shape"]
    return obj["id"], attempt, shape.head, shape.missing, shape.tail


def lease_key(lease):
    if lease is None:
        return None
    return lease.pages, tuple(sorted(lease.readers))


def matching_request(req, total):
    """Check replicated selector inputs before any per-request collective."""
    if SIZE == 1:
        return
    agreed("input_prefix", request(req),
           (total, len(req.prefix_indices), int(req.host_hit_length), int(req.swa_host_hit_length),
            len(req.full_untruncated_fill_ids), len(req.output_ids)))


def admission_status(req, admission, verdict, phase):
    if SIZE == 1:
        return admission
    if isinstance(admission, verdict):
        value = ("verdict", admission.name)
    else:
        value = ("yes", admission.prefix_len, admission.extend_len, admission.max_new_tokens, admission.is_chunked)
    peers = gather(phase, request(req), value)
    if all(peer == peers[0] for peer in peers):
        return admission
    if any(peer[0] == "verdict" and peer[1] != "NO_TOKEN" for peer in peers):
        return verdict.OTHER
    if any(peer == ("verdict", "NO_TOKEN") for peer in peers):
        return verdict.NO_TOKEN
    # A different progress slice does not compete in this quote.
    return verdict.OTHER


def post_commit(req, local, verdict, phase):
    """All ranks continue or stop the next request scan after a commit."""
    if SIZE == 1:
        return local
    values = gather(phase, request(req), local.name)
    for status in (verdict.OTHER, verdict.NO_TOKEN, verdict.CONTINUE):
        if status.name in values:
            return status
    raise RuntimeError("unknown Full scheduler budget state")


def proposal_key(proposal):
    shape = proposal.shape
    return (shape.head, shape.missing, shape.tail, proposal.anchor_hash)


def packed_sources(req, chosen):
    if SIZE == 1:
        return chosen
    layout = proposal_key(chosen[0]) if chosen is not None else None
    matched = common("rolling_source", request(req), layout)
    return chosen if matched is not None else None


def ready_or_retriable(stage, req, proposal, local, rollback):
    """No ticket is claimed or DMA begun before the readiness vote."""
    peers = gather(stage, (request(req), proposal_key(proposal)), local)
    if "error" in peers:
        rollback()
        raise RuntimeError(f"Full TP2 {stage} failed on a rank")
    if peers == ("ready",) * SIZE:
        return True
    rollback()
    return None if "pending" in peers else False


def prepared_route(req, proposal, ready):
    return unanimous("dual_route_legality", request(req), ready)


def graph_owners(batch, current, path, bucket):
    if SIZE == 1:
        return current
    ids = tuple(batch.rids or ())
    slots = batch.req_pool_indices_cpu
    # Device slot numbers themselves are rank-local; the ordered rows are not.
    order = {slot: i for i, slot in enumerate(slots.tolist())} if slots is not None else {}
    local = tuple((order[slot], owner(obj)) for slot, obj in (current or ()) if slot in order)
    if SIZE == 8:
        ids = forward_scope(batch)
    if common(path, ids, (bucket, local)) is None:
        return None
    return current


def forward_scope(batch):
    return batch.forward_iter, int(batch.forward_mode), tuple(batch.rids or ())


def assert_forward_owners(batch, private):
    if SIZE == 1:
        return private
    scope = forward_scope(batch) if SIZE == 8 else tuple(batch.rids or ())
    agreed("model_private_members", scope, private)
    return private


def verify_attention(rank_tp, *, kv_heads, query_heads, width, layers):
    if SIZE == 8:
        from osdi_tp8_geometry import profile_geometry
        g = profile_geometry()
        expected = g.kv_heads, g.q_heads, g.width, len(g.dense_ids)
    else:
        expected = 4 // SIZE, 24 // SIZE, 256, 16
    if rank_tp != SIZE or (kv_heads, query_heads, width, layers) != expected:
        raise RuntimeError("actual private Triton head/layer ownership differs from the sealed shard geometry")


def ordinary_candidate(req, proposal=None):
    if SIZE == 1:
        return proposal is not None
    return common("ordinary_private_candidates", request(req),
                  proposal_key(proposal) if proposal is not None else None) is not None


def wait_branch(site, scope, local):
    return any(gather(site, scope, bool(local)))


def promotion_eligible(req, waiting, parked):
    return not wait_branch("promote_waiting", request(req), waiting or parked)


def reader_order(by_rid):
    return tuple(sorted((rid, owner(row[1])) for rid, row in by_rid.items()))


def cohort_scope(batch):
    return tuple(request(req) for req in batch.reqs if not req.finished()) if batch is not None else ()


def active_ledger(active, pending):
    return (tuple(sorted(owner(obj) for obj in active.values())),
            tuple(sorted(owner(obj) for obj in pending.values())))


def cohort_sources(batch, choices, plans, cover):
    if SIZE == 1:
        return tuple(choices)
    def shape(action, assignments):
        paid = tuple(sorted((rid, lease_key(lease)) for rid, lease in assignments.items()))
        p = plans[action]
        return (paid, p["host_pages"], p["expansions"], p["new_pages"],
                p["pipeline_boundaries"], tuple((b,e,tuple(ids)) for b,e,ids in p["shared_ranges"]),
                tuple(cover[action]["dispatch_kind"]), tuple(sorted(p["retained_pages"].items())))
    fingerprints = {key:shape(key, leases) for key, leases in choices.items()}
    matching = intersect("view_maps", cohort_scope(batch), fingerprints.values())
    return tuple(key for key, fp in fingerprints.items() if fp in matching)


def sync_reads(batch, step_reads, history_range):
    if SIZE == 1:
        return step_reads, history_range
    def stamp(kind, group):
        plan = group.plan
        return kind, plan.begin, plan.end, tuple(owner.rid for owner in plan.owners)
    mask = tuple(stamp("whole", record) for record in step_reads)
    if history_range is not None:
        mask += (stamp("subrange", history_range.step),)
    shared = intersect("private_shared_reads", tuple(batch.rids or ()), mask)
    winners = tuple(record for record in step_reads if stamp("whole", record) in shared)
    if history_range is not None and stamp("subrange", history_range.step) not in shared:
        history_range = None
    return winners, history_range
