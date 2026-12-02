"""Return the unused ordinary upload reservation of a bound mapped GG owner."""

from time import monotonic_ns


def retire_bound_credit(obj, owner, slot, record_binding):
    workspace = owner.arena_owner
    shape = obj["shape"]
    if (workspace is None or obj.get("arena_owner") is not workspace or not obj["host"]
            or obj["status"] != "compressed"
            or obj.get("metadata_binding") != (slot, obj["id"], shape.endpoint)
            or workspace.stage is not None or workspace._stage_ready is None):
        return None
    restore, ticket, prepared = owner.restore, owner.ticket, owner.prepared
    charge = ticket.bytes
    if type(charge) is not int or charge <= 0 or ticket.osdi_oversized:
        return None
    backup = workspace.batch.backup
    proof = obj.get("host_read_proof")
    if (restore._rev15_shared is not backup or backup.config.mode != "GG"
            or proof is None or proof.owner is not owner or proof.rid != obj["id"]
            or len(proof.pages) != shape.missing_pages or ticket.key[0] != obj["id"]
            or ticket.pin is None or ticket.key in restore.pending or prepared.guard.bytes != 0
            or prepared.guard.released or prepared.guard.finalized):
        return None
    native_tickets = (*restore.active.values(), *(item for _, _, tickets, _ in restore.inflight for item in tickets))
    if any(native is ticket or native.key == ticket.key for native in native_tickets):
        return None
    plan = prepared.plan
    if (plan.host_guard is not prepared.guard or not plan.started or plan.done
            or not ticket.future.done() or ticket.future.cancelled()):
        return None
    if (ticket.future.result() is not prepared or not plan.ready()
            or not workspace._stage_ready.query() or not proof.live()):
        return None
    # certify() enqueues a device assertion. Complete that assertion before
    # changing the balance and propagate any CUDA or certification error.
    sync_begin = monotonic_ns()
    binding = record_binding()
    binding.synchronize()
    if not binding.query():
        return None
    binding_sync_ns = monotonic_ns() - sync_begin

    # Rev9 get/reap/release and the mapped bind run on the same scheduler
    # thread. The CRC worker never changes this ordinary upload balance.
    before = restore.used
    if type(before) is not int or before < charge:
        return None
    after = before - charge
    restore.used, ticket.bytes = after, 0
    return dict(ordinary_upload_credit_bytes=charge, ordinary_credit_before_bytes=before,
                ordinary_credit_after_bytes=after, mapped_host_pages=shape.missing_pages,
                binding_sync_ns=binding_sync_ns)


def patch_bound_credit(source):
    stage = "    PENDING[req.rid] = obj\n"
    bind = "        del PENDING[req.rid]\n"
    if source.count(stage) != 1 or source.count(bind) != 1:
        raise ValueError("strict mapped credit stage/bind anchors changed")
    return source.replace(stage, "    obj['mapped_credit_owner'] = owner\n" + stage, 1).replace(bind, bind +
        "        from credit_retire import retire_bound_credit\n"
        "        credit = retire_bound_credit(obj, obj.pop('mapped_credit_owner'), slot, v9.event)\n"
        "        if credit is not None:\n"
        "            resident.write('missing_suffix_ordinary_credit_retired', rid=req.rid, **credit)\n", 1)
