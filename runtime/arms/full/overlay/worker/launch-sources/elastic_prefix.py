"""Size the existing native-prefix lease against the currently debitable physical pages."""
def native_page_count(missing, free_tokens, reserved_tokens, cap, page_size=256):
    return min(cap,max(0,missing-1),max(0,free_tokens-reserved_tokens)//page_size)


def update(scheduler,batch,active,emit,cap):
    from partial_native import _reserve,update as allocate
    if len(active)!=1:
        allocate(scheduler,batch,active,emit,cap)
        return
    obj=next(iter(active.values()))
    if obj.get('native_reuse') is not None or obj.get('native_reuse_reclaimed'):
        return
    if not batch.forward_mode.is_decode() or scheduler.chunked_req is not None or scheduler.waiting_queue:
        return
    import full_tp
    proof=obj.get('host_read_proof')
    qualified = proof is not None and len(proof.pages)==obj['shape'].missing_pages
    if not full_tp.unanimous("native_view_proof", full_tp.cohort_scope(batch), qualified):
        return
    requests={r.rid:r for r in (*scheduler.running_batch.reqs,*batch.reqs)}
    req=requests.get(obj['id'])
    if req is None or req.finished() or req.sampling_params.max_new_tokens-len(req.output_ids)<16:
        return
    allocator=scheduler.token_to_kv_pool_allocator
    free=allocator.available_size()
    reserve=_reserve(scheduler,requests)
    pages=native_page_count(obj['shape'].missing_pages,free,reserve,cap,allocator.page_size)
    import full_tp
    pages=min(full_tp.gather("native_view_target_pages", full_tp.cohort_scope(batch), pages))
    if pages<1:
        return
    allocate(scheduler,batch,active,emit,pages)
    lease=obj.get('native_reuse')
    if lease is not None:
        emit('elastic_native_prefix',rid=obj['id'],source_pages=obj['shape'].missing_pages,
             requested=pages,acquired=lease.pages,free_before=free,full_growth_reserve=reserve,
             free_after=allocator.available_size(),victims=0)


# Appended to the frozen elastic_prefix.py by run_pair.py.
from os import environ


_frozen_update = update
_join_ready_view = environ.get("OSDI_JOIN_READY_HISTORY_VIEW") == "1"


def _join_live_view(scheduler, batch, active, emit, cap):
    """Join an already-ready native view only for a verified shared decode cohort."""
    if (len(active) != 2 or scheduler.waiting_queue or scheduler.chunked_req is not None
            or not batch.forward_mode.is_decode()):
        return
    cohort = {req.rid for req in batch.reqs if not req.finished()}
    first, second = active.values()
    if first.get("native_reuse") is None:
        first, second = second, first
    lease = first.get("native_reuse")
    if (lease is None or second.get("native_reuse") is not None or lease.closed
            or second.get("native_reuse_reclaimed") or not 0 < lease.pages < cap
            or lease.allocator is not scheduler.token_to_kv_pool_allocator
            or first["id"] not in cohort or second["id"] not in cohort
            or first["status"] != "compressed" or second["status"] != "compressed"
            or first["layers"] != second["layers"]
            or not lease.ready.query()):
        return

    from joint_runtime import ready_rolling_cached
    if ready_rolling_cached(batch, first, second, lease):
        return

    # Compare both readers' live full-span proofs. A matching short view alone
    # does not establish that the rest of the history can enter shared decode.
    from owner_proof import shared_blocks
    from partial_native import PAGE, _signature

    first_proof, second_proof = (obj.get("host_read_proof") for obj in (first, second))
    if (first_proof is None or second_proof is None or first_proof.rid != first["id"]
            or second_proof.rid != second["id"] or _signature(first, lease.pages) != lease.key
            or first_proof.owner.ticket is second_proof.owner.ticket or second["id"] in lease.readers
            or getattr(second_proof.owner, "native_reuse", None) is not None):
        return

    blocks = shared_blocks((first_proof, second_proof))
    shape = first["shape"]
    whole = (len(blocks) == 1 and blocks[0].owners == (first_proof, second_proof)
             and blocks[0].begin * PAGE == shape.head and blocks[0].end * PAGE == shape.endpoint)
    from joint_runtime import materialized, ready_view
    allowed, mark = ready_view(scheduler, batch, active, first, second, lease, cap,
                               whole and shape == second["shape"], emit)
    if not allowed:
        return
    lease.assert_reader(first)
    free_before = lease.allocator.available_size()
    lease.attach(second)
    materialized(second, lease, emit, mark, "attach")
    free_after = lease.allocator.available_size()
    if free_after != free_before:
        raise RuntimeError("joining a live view changed native capacity")
    emit("history_ready_view_join", rid=second["id"], source_rid=first["id"],
         lease_id=lease.lease_id, ready=True, native_pages=lease.pages,
         matched_history_pages=shape.missing_pages if whole else lease.pages, free_before_tokens=free_before,
         free_after_tokens=free_after)


def update(scheduler, batch, active, emit, cap):
    # Keep stock first production. Once a view is charged, the selected
    # decode owns all new attachments so allocation cannot override its quote.
    if any(obj.get("native_reuse") is not None for obj in active.values()):
        return
    if scheduler.waiting_queue or scheduler.chunked_req is not None:
        return
    limit = int(environ.get("OSDI_ONLINE_COHORT_INITIAL_PAGES", str(cap)))
    return _frozen_update(scheduler, batch, active, emit, min(cap, limit))
