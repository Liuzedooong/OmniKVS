"""Request-private missing Host suffix using the existing GG and native radix leases."""
from dataclasses import dataclass
import math
import os
import time

import torch

import resident
import rev9_async_host as v9
from missing_suffix.geometry import PAGE, HEADS, WIDTH, QUERY_HEADS, align, SharedSlabLease
from missing_suffix.source import host_alias, mapped_addresses, select, verified_values
from missing_suffix.mapped import expand
from rolling_private import BlockPipeline, slab_layout
from stage_runtime import attach_owner, close_workspace, quarantine_workspace, wait_workspace
import partial_native
PARTIAL_NATIVE_PAGES = int(os.environ.get('OSDI_STRICT_PARTIAL_NATIVE_PAGES', '0'))
from concurrency_observer import OwnerWindow, WaitingQueue, native_pages, packed_probe, slab_snapshot


PENDING = {}

_stage_retry_enabled = os.environ.get("OSDI_STRICT_STAGE_RETRY") == "1"
_stage_retry_generation = 0
_stage_retry_released = 0


def _stage_retry_open(obj):
    global _stage_retry_generation
    _stage_retry_generation += 1
    obj["_stage_retry_generation"] = _stage_retry_generation


def _stage_retry_release(obj, reason):
    global _stage_retry_released
    generation = obj["_stage_retry_generation"]
    if generation <= _stage_retry_released:
        raise RuntimeError("private stage generation already released")
    _stage_retry_released = generation
    resident.write("missing_suffix_stage_retry_release", rid=obj["id"], generation=generation,
                   reason=reason, monotonic_ns=time.monotonic_ns())


def _stage_retry_state(req):
    handle = req.cache_request_handle
    attempt = getattr(handle, "attempt_id", None)
    deferred = getattr(req, "_osdi_strict_stage_retry", None)
    if deferred is not None and (deferred[0] is not handle or deferred[1] != attempt):
        req._osdi_strict_stage_retry = deferred = None
    return handle, attempt, deferred


def _stage_retry_note_recheck(req):
    _, attempt, deferred = _stage_retry_state(req)
    if deferred is not None and deferred[2] <= _stage_retry_released:
        req._osdi_strict_stage_retry = None
        resident.write("missing_suffix_stage_retry_recheck", rid=req.rid, attempt_id=attempt,
                       generation=deferred[2], released_generation=_stage_retry_released,
                       pending_rid=deferred[3], parked_ns=deferred[4],
                       monotonic_ns=time.monotonic_ns())


def _stage_retry_defer(adder, req, total_tokens, args, verdict, choose):
    # This same admitted prefill binds in prepare_for_extend, before the next
    # ordinary scan. Foreign/stale pending entries keep the original verdict.
    if len(PENDING) != 1 or len(resident.ACTIVE) >= 4:
        return None
    (pending_rid, pending), = PENDING.items()
    handle, attempt, deferred = _stage_retry_state(req)
    generation = pending.get("_stage_retry_generation")
    if (handle is None or generation is None or generation <= _stage_retry_released
            or (deferred is not None and deferred[2] == generation)
            or not any(candidate.rid == pending_rid
                       and getattr(candidate, "_osdi_host_resident", None) is pending
                       for candidate in adder.can_run_list)):
        return None
    chosen = choose(adder.tree_cache, req)
    if chosen is None:
        return None
    charged = chosen[0].shape.packed_budget(total_tokens)
    admission = adder._select_prefill_admission(req, total_tokens=charged, **args)
    if isinstance(admission, verdict):
        return None
    now = time.monotonic_ns()
    req._osdi_strict_stage_retry = (handle, attempt, generation, pending_rid, now)
    resident.write("missing_suffix_stage_retry_park", rid=req.rid, attempt_id=attempt,
                   generation=generation, pending_rid=pending_rid, monotonic_ns=now,
                   full_demand_tokens=total_tokens, packed_demand_tokens=charged,
                   available_tokens=adder.rem_total_tokens)
    return verdict.OTHER
OBSERVED_WAITING_QUEUE = WaitingQueue()
TARGET = os.environ.get('MISSING_SUFFIX_TARGET_RID', '')
PEAK_RID = os.environ.get('MISSING_SUFFIX_PEAK_RID', '')
_PEAK = {}


@dataclass
class Owner:
    lease: SharedSlabLease
    restore: object
    tree: object
    ticket: object
    prepared: object
    begin_ns: int
    gg_wait: dict
    last_use: dict
    counters_at_stage: dict
    layer_dma: object = None
    observation: object = None
    arena_owner: object = None

    def close(self):
        try:
            proof = getattr(self, 'host_read_proof', None)
            if proof is not None:
                proof.before_close()
            for event in self.last_use.values():
                event.synchronize()
            if self.layer_dma is not None:
                self.layer_dma.finish_copy()
            done = v9.event()
            done.synchronize()
            native_reuse = getattr(self, 'native_reuse', None)
            if native_reuse is not None:
                native_reuse.detach(self)
            if self.arena_owner is not None:
                wait_workspace(self.arena_owner)
            self.prepared.plan.complete_dma(done)
        except BaseException as exc:
            if not self.prepared.plan.done:
                self.prepared.plan.quarantine_dma(exc)
            if self.layer_dma is not None:
                self.layer_dma.quarantine(exc)
            if self.arena_owner is None:
                self.lease.quarantine(exc)
            else:
                quarantine_workspace(self.arena_owner, exc)
            raise
        self.prepared.clear()
        self.prepared.guard.finalize()
        self.host_pin.release(self.tree)
        if self.layer_dma is not None:
            self.layer_dma.release()
        if self.arena_owner is None:
            self.lease.release()
            with self.lease.backup._gpu_cv:
                self.lease.backup._osdi_missing_wait = None
        else:
            from multi_wait import unregister_wait
            close_workspace(self.arena_owner)
            unregister_wait(self.lease.backup, self.gg_wait)
        resident.write('missing_suffix_slab_released', rid=self.ticket.key[0],
                       lease_id=self.lease.lease.lease_id,
                       duration_ms=(time.monotonic_ns()-self.begin_ns)/1e6, gg_wait=self.gg_wait,
                       slab=self.lease.backup.gpu_temp.snapshot(),
                       actual_attention_calls={k: v - self.counters_at_stage.get(k, 0)
                                               for k, v in resident.COUNTS.items()},
                       actual_reader_streams=len(self.last_use))
        self.observation.close(resident.write, self.ticket.key[0], self.lease.lease.lease_id, self.begin_ns)


def gg_frame_bound(v9, tree, kv, state):
    pools = tree.cache_controller.mem_pool_host.entry_map
    groups = [g for transfer in (kv, state)
              for g in v9.rows_for(pools[transfer.name].host_pool, transfer.host_indices)]
    return max(align(g.raw_bytes) + (align(g.host[g.slots[0]].nbytes) if g.code else 0)
               + align(g.page_size * 8) for g in groups)


def watch_normal_gg_wait(backup):
    cv = backup._gpu_cv
    with cv:
        if not hasattr(backup, '_osdi_missing_wait'):
            previous = cv.wait

            def wait(timeout=None):
                owner = backup._osdi_missing_wait
                start = time.monotonic_ns()
                try:
                    return previous(timeout)
                finally:
                    if owner is not None:
                        owner['normal_gg_wait_count'] += 1
                        owner['normal_gg_wait_ns'] += time.monotonic_ns() - start

            cv.wait = wait
        if getattr(backup, '_osdi_missing_wait', None) is not None:
            raise RuntimeError('multiple owners of missing suffix slab telemetry')
        backup._osdi_missing_wait = dict(normal_gg_wait_count=0, normal_gg_wait_ns=0)
        return backup._osdi_missing_wait


def _rank_local_reserve(tree, req, proposal, kv, state, get_ticket):
    restore = tree.cache_controller.l2_transfer_engine.rev9_restore
    def fallback(reason):
        resident.write('missing_suffix_fallback', rid=req.rid, reason=reason)
        return False
    if not hasattr(restore, '_rev15_shared'):
        return fallback('unqualified_restore_backend')
    ticket, status = (get_ticket or restore.get)(tree, req, proposal.anchor)
    if status == 1:
        return None
    if status != 0 or ticket is None:
        return fallback('no_verified_ticket')
    prepared = ticket.future.result()
    values = verified_values(v9, tree, kv, state, prepared)
    if values is None:
        return fallback('unsupported_or_unverified_frame_layout')
    banks, state_entry, aux = values
    aliases = mapped_addresses(banks, host_alias)
    shape = proposal.shape
    if aliases is None or any(len(bank) != shape.missing_pages for bank in aliases):
        return fallback('pinned_host_to_cuda_alias_unavailable')
    backup = restore._rev15_shared
    indices = req.prefix_indices
    if (backup.gpu_slab is None or indices.ndim != 1 or indices.dtype not in (torch.int32, torch.int64)
            or indices.numel() != shape.head or req.last_node != proposal.device_node
            or tree.tree_core.is_root(proposal.device_node) != (shape.head == 0)
            or (shape.head > 0 and indices.device != backup.gpu_slab.device)):
        resident.write('missing_suffix_head_geometry_rejected', rid=req.rid, dtype=str(indices.dtype),
                       device=str(indices.device), expected_device=str(getattr(backup.gpu_slab,'device',None)))
        return fallback('native_head_index_geometry')
    frame_ptr_bytes = 2 * shape.missing_pages * 8
    stage_bytes = max(value.value.nbytes for value in aux)
    normal = gg_frame_bound(v9, tree, kv, state)
    layout = slab_layout(shape, stage_bytes, normal, backup.gpu_temp.capacity)
    frame_offset, state_offset, prefix_offset = layout.pointer, layout.state, layout.prefix
    slab_bytes = layout.size
    lease_observation = {}
    arena_owner = None
    if os.environ.get('OSDI_STRICT_MULTI_OWNER') == '1':
        arena_owner = attach_owner(backup, req.rid, shape, stage_bytes, normal)
        lease = arena_owner.private if arena_owner is not None else None
        if arena_owner is not None:
            layout = arena_owner.layout
            frame_offset, prefix_offset = layout.pointer-layout.workspace, layout.prefix-layout.workspace
            state_offset = 0
    else:
        lease = SharedSlabLease.try_acquire(backup, slab_bytes, normal, observation=lease_observation)
    if lease is None:
        resident.write('missing_suffix_slab_defer', rid=req.rid, requested_bytes=slab_bytes,
                       native_frame_bound_bytes=normal, slab=backup.gpu_temp.snapshot(), fit=lease_observation)
        return False
    return (restore, ticket, prepared, banks, state_entry, aux, aliases, shape, indices, frame_ptr_bytes, stage_bytes, normal, layout, frame_offset, state_offset, prefix_offset, arena_owner, lease, backup)


def stage(tree, req, proposal, kv, state, *, get_ticket=None):
    from full_tp import SIZE, ready_or_retriable
    reservation = None
    error = None
    try:
        reservation = _rank_local_reserve(tree, req, proposal, kv, state, get_ticket)
    except Exception as exc:
        error = exc
    if SIZE > 1:
        def rollback():
            if not reservation:
                return
            arena_owner, lease, _ = reservation[-3:]
            if arena_owner is None:
                lease.release()
            else:
                close_workspace(arena_owner)
        outcome = ("error" if error else "pending" if reservation is None else
                   "ready" if reservation is not False else "rejected")
        try:
            accepted = ready_or_retriable("private_stage_reserve", req, proposal, outcome, rollback)
        except Exception as exc:
            raise exc from error
        if accepted is not True:
            return accepted
    if error is not None:
        raise error
    if not reservation:
        return reservation
    restore, ticket, prepared, banks, state_entry, aux, aliases, shape, indices, frame_ptr_bytes, stage_bytes, normal, layout, frame_offset, state_offset, prefix_offset, arena_owner, lease, backup = reservation
    from sglang.srt.mem_cache.unified_cache.components.base import ComponentType
    component = next(c for c in tree._components_tuple if c.component_type == ComponentType.MAMBA)
    state_alloc = None
    try:
        local_error = None
        try:
            state_alloc = component.prepare_load_back(proposal.anchor, req=req)
            dst = tree.req_to_token_pool.translate_mamba_indices(req.kv.mamba_pool_idx.reshape(1)).to(torch.int64)
            groups = v9.rows_for(state_entry.host_pool, state.host_indices, state_entry.device_pool, dst)
            if len(groups) != len(aux) or dst.numel() != 1:
                raise RuntimeError('missing suffix state destination drift')
            if (restore.pending.get(ticket.key) is not ticket or prepared.plan.started or prepared.plan.done):
                raise RuntimeError('missing suffix local prepared ticket changed')
        except Exception as exc:
            local_error = exc
        if SIZE > 1:
            try:
                ready_or_retriable("private_state_targets", req, proposal, "error" if local_error else "ready", lambda: None)
            except Exception as exc:
                raise exc from local_error
        if local_error is not None:
            raise local_error
        if restore.pending.pop(ticket.key) is not ticket:
            raise RuntimeError('missing suffix ticket ownership lost')
        prepared.plan.context = dict(rid=req.rid, attempt_id=proposal.attempt.attempt_id, anchor=proposal.anchor)
        prepared.plan.begin_dma()
        address = lease.view(frame_offset, frame_ptr_bytes).view(torch.int64).view(2, -1)
        address.copy_(torch.tensor(aliases, dtype=torch.int64))
        from contextlib import nullcontext
        state_stage = (arena_owner.state_stage(torch.cuda.current_stream(backup.gpu_slab.device))
                       if arena_owner is not None else nullcontext())
        with state_stage as staged:
            for group, entry in zip(groups, aux, strict=True):
                src = entry.value
                base = staged[:src.nbytes] if staged is not None else lease.view(state_offset, src.nbytes)
                batch = base.view(src.dtype).view(1, -1)
                batch.copy_(src.reshape(1, -1), non_blocking=True)
                restore._rev15_repr[batch.data_ptr()] = entry.representation
                try:
                    for layer in range(len(group.layers)):
                        restore.scatter(group, group.first_layer + layer, [batch])
                finally:
                    restore._rev15_repr.pop(batch.data_ptr())
        extended = lease.view(prefix_offset, shape.endpoint*8).view(torch.int64)
        if shape.head:
            extended[:shape.head].copy_(indices)
        # Position +1 modulo page size is the allocator's extend precondition.
        # Only these logical positions use dummy page zero. They are excluded
        # from FULL accounting, publication and all native K/V reads.
        pattern = torch.arange(PAGE, dtype=torch.int64).repeat(shape.missing_pages)
        extended[shape.head:].copy_(pattern)
        done = v9.event()
        done.synchronize()
        if arena_owner is not None and not arena_owner.release_stage():
            raise RuntimeError('strict state stage fence still pending after worker wait')
    except BaseException as exc:
        if prepared.plan.started and not prepared.plan.done:
            prepared.plan.quarantine_dma(exc)
            if arena_owner is None:
                lease.quarantine(exc)
            else:
                quarantine_workspace(arena_owner, exc)
        else:
            if arena_owner is None:
                lease.release()
            else:
                close_workspace(arena_owner)
            if state_alloc is not None:
                component.finalize_load_back(req, state_alloc, False)
        raise
    component.finalize_load_back(req, state_alloc, True)
    layers = resident.get_layers(tree.token_to_kv_pool_allocator.get_kvcache())
    if arena_owner is None:
        wait_stats = watch_normal_gg_wait(backup)
    else:
        from multi_wait import register_wait
        wait_stats = register_wait(backup, req.rid)
    owner = Owner(lease, restore, tree, ticket, prepared, time.monotonic_ns(), wait_stats, {}, dict(resident.COUNTS))
    owner.arena_owner = arena_owner
    obj = dict(id=req.rid, host=True, shape=shape, addresses=address, layers=layers,
               device_node=proposal.device_node, anchor=proposal.anchor, last_use=owner.last_use,
               endpoint_tokens=shape.endpoint, status='staged', release=owner.close, decode_steps=0,
               packed_max_new_tokens=req.sampling_params.max_new_tokens,
               packed_host_frames=banks)
    if arena_owner is None:
        owner.layer_dma = obj['block_pipeline'] = BlockPipeline(obj, lease, layout)
    else:
        obj['arena_owner'] = arena_owner
    owner.observation = obj['observation'] = OwnerWindow()
    from owner_proof import stage_owner
    owner.host_read_proof = obj['host_read_proof'] = stage_owner(
        owner, req, proposal, kv, banks, aliases, v9, 'ebf05fbcc2bdf553518b15588b1f7b623de197baf6ee4f97b1349c3c0e7f09d4')
    if owner.host_read_proof is not None:
        resident.write('missing_suffix_host_version_bound', rid=req.rid,
                       **owner.host_read_proof.receipt())
    req.kv.cache_protected_len = shape.head
    req.kv.mamba_cow_src_index = None
    req.kv.mamba_needs_clear = False
    req.prefix_indices = extended
    req.host_loaded_length = shape.missing
    req._osdi_host_resident = obj
    if arena_owner is None:
        resident.FA_WORK = obj['block_pipeline'].work
    from stock_handoff import PrivateSource
    obj['single_reader_source'] = PrivateSource.bind(obj, owner, req, proposal)
    if _stage_retry_enabled:
        _stage_retry_open(obj)
    obj["_osdi_tp_attempt"] = proposal.attempt.attempt_id
    from private_host_pin import retire_staged_credit
    owner.host_pin, credit = retire_staged_credit(restore, ticket, prepared)
    resident.write('missing_suffix_ordinary_credit_retired', rid=req.rid, handoff='staged',
                   mapped_host_pages=shape.missing_pages, **credit)
    obj['osdi_host_page_starts'] = frozenset(proposal.host_slots[::PAGE])
    PENDING[req.rid] = obj
    resident.write('missing_suffix_authenticated', rid=req.rid, anchor=int(proposal.anchor),
                   device_node=int(proposal.device_node), attempt_id=proposal.attempt.attempt_id,
                   anchor_hash=str(proposal.anchor_hash), source_format='HICHQ4-v1',
                   workspace_dtype=str(torch.bfloat16), host_route='mapped_authenticated_hichq',
                   proved_host_pages=len(owner.host_read_proof.pages) if owner.host_read_proof else 0,
                   head_index_dtype=str(indices.dtype), head_index_device=str(indices.device),
                   slab_device=str(backup.gpu_slab.device), configured_backup_device=str(backup.device),
                   state_physical_slot=int(dst.item()),
                   state_components=[dict(kind='temporal' if g.code else 'conv',
                                          representation=src.representation, layers=len(g.layers),
                                          dtype=str(g.dtype), bytes=src.value.nbytes)
                                     for g, src in zip(groups, aux, strict=True)],
                   head_tokens=shape.head, missing_tokens=shape.missing, missing_pages=shape.missing_pages,
                   transferred_state_bytes=sum(value.value.nbytes for value in aux),
                   shared_stage_bytes=stage_bytes if state_offset == 0 else 0, attention_work_offset=0, frame_addresses_offset=frame_offset,
                   no_extra_full_slots=True, slab_lease_bytes=lease.lease.size,
                   partial_output_bytes=layout.output_bytes, merge_lse_bytes=layout.lse_bytes,
                   rolling_block_pages=layout.block_pages, rolling_slots=layout.slots,
                   rolling_workspace_bytes=layout.workspace,
                   implicit_attention_workspace='allocator peak must be audited',
                   gg_frame_bound_bytes=normal, slab_lease_id=lease.lease.lease_id,
                   slab=backup.gpu_temp.snapshot())
    return True


def estimate_slab(tree, chosen):
    proposal, kv, state = chosen
    restore = tree.cache_controller.l2_transfer_engine.rev9_restore
    backup = getattr(restore, '_rev15_shared', None)
    if backup is None or backup.gpu_slab is None:
        return None
    # Dimensions only. No restore ticket or frame CRC is acquired for a blocked peer.
    pools = tree.cache_controller.mem_pool_host.entry_map
    groups = v9.rows_for(pools[state.name].host_pool, state.host_indices)
    stage_bytes = max(group.host[group.slots[0]].nbytes for group in groups)
    normal = gg_frame_bound(v9, tree, kv, state)
    size = slab_layout(proposal.shape, stage_bytes, normal, backup.gpu_temp.capacity).size
    return lambda: dict(slab_snapshot(backup, align(size), align(normal)),
                        scope='unauthenticated host-buffer sizing estimate')


def try_admission(adder, req, total_tokens, mamba_reserve, args, verdict, *, choice=None, get_ticket=None, native_rejected=True):
    from full_tp import SIZE, active_ledger, agreed, request as tp_request
    if SIZE > 1:
        agreed("private_admission_entry", tp_request(req), active_ledger(resident.ACTIVE, PENDING))
    import ceiling_guard
    if not ceiling_guard.allow_rolling(adder, req, resident.ACTIVE, PENDING, resident.write):
        return verdict.NO_TOKEN if native_rejected else None
    if getattr(req, 'session_id', None) is not None or (TARGET and req.rid != TARGET):
        return None
    from sglang.srt.mem_cache.unified_cache.components.base import ComponentType
    def choose(tree, request):
        return select(tree, request, ComponentType.MAMBA) if choice is None else choice
    if _stage_retry_enabled and native_rejected:
        _stage_retry_note_recheck(req)
    if os.environ.get('OSDI_STRICT_MULTI_OWNER') == '1':
        # One new privately staged prefill at a time. Existing decode owners
        # keep their independently authenticated plans and shared GG quota.
        if PENDING:
            if _stage_retry_enabled and native_rejected:
                pending_status = _stage_retry_defer(adder, req, total_tokens, args, verdict, choose)
                from full_tp import wait_branch
                return verdict.OTHER if wait_branch("pending_private_turn", tp_request(req),
                                                    pending_status is not None) else None
            return None if native_rejected else verdict.OTHER
        if len(resident.ACTIVE) >= ceiling_guard.owner_limit():
            return None
    else:
        owner = next(iter(resident.ACTIVE.values()), None) or next(iter(PENDING.values()), None)
        if owner is not None:
            owner['observation'].busy(adder, req, total_tokens, args, verdict, choose, estimate_slab)
            return None
    from full_tp import SIZE, admission_status, packed_sources, request as tp_request, gather as tp_gather
    chosen = packed_sources(req, choose(adder.tree_cache, req))
    if chosen is None:
        packed_probe(resident.write, req, 'no_private_source',
                     head_tokens=len(req.prefix_indices), host_hit_tokens=int(req.host_hit_length))
        return None
    proposal, kv, aux = chosen
    if not ceiling_guard.allow_rolling_shape(adder, req, proposal.shape, resident.write):
        return verdict.NO_TOKEN if native_rejected else None
    from stock_handoff import wait_for_ordinary
    if native_rejected:
        held = wait_for_ordinary(adder, req, proposal, resident.write)
        if SIZE > 1:
            held = any(tp_gather("hold_for_ordinary", tp_request(req), held))
        if held:
            return verdict.OTHER
    if native_rejected and os.environ.get("OSDI_FULL_COST_DIAGNOSTIC_BYPASS") != "1":
        from ceiling_guard import wait_for_native_capacity
        if wait_for_native_capacity(adder, req, proposal.shape, total_tokens, resident.ACTIVE, resident.write, proposal=proposal):
            return verdict.OTHER
    charged = proposal.shape.packed_budget(total_tokens)
    # Preserve the original real Device-head lock: caller owns the native
    # `_lock_node(req.last_node)` for both probes, stage and commit.
    admission = adder._select_prefill_admission(req, total_tokens=charged, **args)
    admission = admission_status(req, admission, verdict, "private_prefill_budget")
    if (admission is verdict.NO_TOKEN and PARTIAL_NATIVE_PAGES
            and partial_native.reclaim_for_capacity(resident.ACTIVE, req, adder.rem_total_tokens,
                                                   charged, 'packed_admission')):
        admission = adder._select_prefill_admission(req, total_tokens=charged, **args)
        admission = admission_status(req, admission, verdict, "private_prefill_budget_retry")
    if isinstance(admission, verdict):
        packed_probe(resident.write, req, 'packed_native_' + admission.name.lower(),
                     **native_pages(adder, total_tokens, charged))
        return None
    delayer = adder.prefill_delayer_single_pass
    if delayer is not None and not delayer.negotiate_should_allow_prefill(
            local_prefillable=True, running_batch=adder.running_batch.batch_size(),
            max_prefill_bs=adder.max_prefill_bs, max_running_requests=adder.max_running_requests,
            waiting_queue_len=adder.waiting_queue_len):
        packed_probe(resident.write, req, 'prefill_delayer')
        return verdict.OTHER
    stage_error = None
    staged = None
    try:
        staged = stage(adder.tree_cache, req, proposal, kv, aux, get_ticket=get_ticket)
    except Exception as exc:
        stage_error = exc
    outcomes = tp_gather("private_stage_finished", tp_request(req), "fatal" if stage_error else staged)
    if "fatal" in outcomes or any(row != outcomes[0] for row in outcomes):
        if SIZE == 1 and stage_error is not None:
            raise stage_error
        raise RuntimeError("Full TP2 private stage failed prior to replicated admission") from stage_error
    if staged is None:
        packed_probe(resident.write, req, 'verification_pending')
        return verdict.OTHER
    if not staged:
        packed_probe(resident.write, req, 'stage_declined')
        return None
    adder._commit_prefill_admission(req, admission, mamba_reserve)
    packed_probe(resident.write, req, 'admitted',
                 full_demand_tokens=total_tokens, packed_demand_tokens=charged)
    resident.write('missing_suffix_admitted', rid=req.rid,
                   raw_head_node=int(req.last_node), real_lock=req.lock_receipt is not None,
                   native_rejected=native_rejected, initial_tokens=total_tokens, charged_tokens=charged,
                   tail=admission.extend_len, missing_tokens=proposal.shape.missing)
    from full_tp import post_commit
    return post_commit(req, adder.budget_state(), verdict, "private_prefill_next_request")


def bind(batch):
    import ceiling_guard
    from missing_suffix.consumer import certify
    for req in batch.reqs:
        obj = PENDING.get(req.rid)
        if obj is None:
            continue
        slot = int(req.kv.req_pool_idx)
        if len(resident.ACTIVE) >= ceiling_guard.owner_limit():
            raise RuntimeError("ceiling private owner limit crossed at bind")
        certify(batch, req, obj, slot)
        obj.update(owner=slot, status='compressed')
        resident.ACTIVE[slot] = obj
        del PENDING[req.rid]
        if _stage_retry_enabled:
            _stage_retry_release(obj, 'bound')
        resident.write('missing_suffix_bound', rid=req.rid, slot=slot, raw_head_node=int(req.last_node),
                       active_private_rids=[entry['id'] for entry in resident.ACTIVE.values()],
                       pending_private_rids=list(PENDING), monotonic_ns=time.monotonic_ns())


def packed(req):
    obj = getattr(req, '_osdi_host_resident', None)
    return obj is not None and obj['status'] in ('staged', 'compressed')


def before_free(kv):
    if kv.req_pool_idx is None or not resident.ACTIVE:
        return
    partial = resident.ACTIVE.get(int(kv.req_pool_idx))
    if partial is not None:
        for event in partial['last_use'].values():
            event.synchronize()


def leaf_insert_allowed(req, up_to):
    if not packed(req):
        return True
    resident.write('missing_suffix_unpublished', rid=req.rid, up_to=int(up_to))
    return False


def private_unfinished(cache, req):
    if not packed(req):
        return False
    req.prefix_indices = cache.req_to_token_pool.req_to_token[
        req.kv.req_pool_idx, :req.extend_range.end
    ].to(dtype=torch.int64, copy=True)
    return True


def drop(req):
    if not packed(req):
        return
    obj = req._osdi_host_resident
    registry = resident.ACTIVE if obj['status'] == 'compressed' else PENDING
    key = obj['owner'] if obj['status'] == 'compressed' else req.rid
    if registry.pop(key) is not obj:
        raise RuntimeError('missing suffix terminal owner mismatch')
    obj['release']()
    if _stage_retry_enabled and registry is PENDING:
        _stage_retry_release(obj, 'dropped')
    obj['status'] = 'released'
    req._osdi_host_resident = None
    resident.FA_WORK = None
    resident.write('missing_suffix_released', rid=req.rid, published=False)


def record_peak(batch):
    if not PEAK_RID:
        return
    for req in batch.reqs:
        if req.rid != PEAK_RID:
            continue
        device = torch.cuda.current_device()
        allocated = torch.cuda.max_memory_allocated(device)
        reserved = torch.cuda.max_memory_reserved(device)
        key = batch.forward_mode.name
        previous = _PEAK.get(key)
        if previous is not None and (allocated, reserved) == previous and not req.finished():
            continue
        _PEAK[key] = allocated, reserved
        free, total = torch.cuda.mem_get_info(device)
        resident.write('missing_suffix_cuda_peak', rid=req.rid, stage=key,
                       torch_max_allocated_bytes=allocated, torch_max_reserved_bytes=reserved,
                       device_used_at_sample_bytes=total-free, partial=packed(req),
                       forward_query_tokens=req.extend_range.length if batch.forward_mode.is_extend() else 1,
                       batch_size=len(batch.reqs),
                       scope='since worker start; device_total sampled at this phase')


def after_batch(scheduler, batch):
    if PARTIAL_NATIVE_PAGES and resident.ACTIVE:
        from elastic_prefix import update as size_native_prefix
        size_native_prefix(scheduler,batch,resident.ACTIVE,resident.write,PARTIAL_NATIVE_PAGES)
    record_peak(batch)
    OBSERVED_WAITING_QUEUE.sample(resident.write, scheduler.waiting_queue,
                                 [entry['id'] for entry in resident.ACTIVE.values()])
    if not resident.ACTIVE or not batch.forward_mode.is_decode():
        return
    for req in batch.reqs:
        if packed(req):
            req._osdi_host_resident['observation'].decode_batch(len(scheduler.waiting_queue))
        if not packed(req) or req.finished():
            continue
        obj = req._osdi_host_resident
        if 'full_v3_finish_private' not in obj:
            from full_tp import agreed, request as tp_request
            remaining = max(0, req.sampling_params.max_new_tokens - len(req.output_ids))
            # Agree once per owner, before any rank can enter promotion's
            # collectives. Short rolling keeps its lease until normal drop().
            obj['full_v3_finish_private'] = agreed(
                'full_v3_short_rolling_finish', tp_request(req), remaining <= 384)
            if obj['full_v3_finish_private']:
                resident.write('missing_suffix_finish_private', rid=req.rid,
                               remaining_output_tokens=remaining,
                               promotion_policy='short_rolling_natural_release')
        obj['decode_steps'] += 1
        if obj['decode_steps'] == 1:
            resident.write('missing_suffix_decode', rid=req.rid, mixed_batch=len(batch.reqs) > 1)
            continue
        if obj['full_v3_finish_private']:
            continue
        try_promote(scheduler, req, obj)


def try_promote(scheduler, req, obj):
    from sglang.srt.managers.schedule_policy import CLIP_MAX_NEW_TOKENS
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams

    observation = obj['observation']
    from full_tp import SIZE, unanimous, request as tp_request, promotion_eligible
    from full_tp import gather
    scope = tp_request(req)
    remaining = max(0, req.sampling_params.max_new_tokens - len(req.output_ids))
    short_rolling = remaining <= 384
    eligible = (scheduler.chunked_req is None and not req.finished()
                and obj.get("status") == "compressed" and not short_rolling)
    shape = obj["shape"]
    has_view = fits = False
    if eligible:
        running = scheduler.running_batch
        estimate = sum(min(max(0, r.sampling_params.max_new_tokens - len(r.output_ids)), CLIP_MAX_NEW_TOKENS)
                       * scheduler.new_token_ratio_tracker.current for r in running.reqs if not r.finished())
        reserve = math.ceil(max(estimate, running.new_tokens_required_next_decode()) / PAGE) * PAGE
        active = [r for r in running.reqs if not r.finished()]
        per_req_need = sum(
            math.ceil((max(0, r.sampling_params.max_new_tokens - len(r.output_ids)) + PAGE) / PAGE) * PAGE
            for r in active
        )
        reserve = max(reserve, per_req_need, len(active) * 2 * PAGE)
        allocator, cache = scheduler.token_to_kv_pool_allocator, scheduler.tree_cache
        observed_promotion_begin = time.monotonic_ns()
        available = allocator.available_size()
        needed = shape.missing + reserve
        evictable = int(cache.full_evictable_size())
        has_view = bool(PARTIAL_NATIVE_PAGES and any(
            owner.get("native_reuse") is not None for owner in resident.ACTIVE.values()))
        fits = available + evictable >= needed
    # One exchange covers the common no-view case. An asymmetric lease sends
    # both ranks through the original exact reclaim protocol.
    votes = gather("promotion_capacity_snapshot", scope, (eligible, has_view, fits))
    if not all(row[0] for row in votes):
        observation.conversion(req, "short_rolling_natural_release" if short_rolling
                               else "scheduler_has_waiters_or_chunk",
                               waiting_requests=len(scheduler.waiting_queue),
                               has_chunked_request=scheduler.chunked_req is not None)
        return
    if any(row[1] for row in votes):
        if PARTIAL_NATIVE_PAGES and partial_native.reclaim_for_capacity(
                resident.ACTIVE, req, available, needed, "full_promotion", evictable=evictable):
            available = allocator.available_size()
        evictable = int(cache.full_evictable_size())
        supply_ok = unanimous("promote_supply", scope, available + evictable >= needed)
    else:
        supply_ok = all(row[2] for row in votes)
    pages = dict(missing_tokens=shape.missing, growth_reserve_tokens=reserve,
                 free_native_tokens=available, evictable_native_tokens=evictable,
                 shortfall_native_tokens=max(0, needed - available))
    if not supply_ok:
        observation.conversion(req, 'native_pages_even_with_victims_insufficient', **pages)
        return
    reclaim = available < needed
    if SIZE > 1:
        from full_tp import wait_branch
        reclaim = wait_branch("promote_stock_reclaim_needed", tp_request(req), reclaim)
    if reclaim:
        from stock_handoff import make_room
        available = make_room(resident, scheduler, req, obj, available, needed, reserve)
    enough = available >= needed
    if SIZE > 1:
        enough = unanimous("promote_after_reclaim", tp_request(req), enough)
    if not enough:
        observation.conversion(req, 'requires_native_victims', **pages)
        if not obj.get('promotion_deferred_for_victims'):
            resident.write('missing_suffix_promotion_avoided_eviction', rid=req.rid,
                           missing_tokens=shape.missing, native_growth_reserve=reserve,
                           free_tokens=available, evictable_tokens=int(cache.full_evictable_size()),
                           generated_tokens=len(req.output_ids))
            obj['promotion_deferred_for_victims'] = True
        return
    enough = allocator.available_size() >= shape.missing + reserve
    if SIZE > 1:
        enough = unanimous("promote_native_capacity", tp_request(req), enough)
    if not enough:
        observation.conversion(req, 'native_free_recheck_declined', **pages)
        return
    slots = allocator.alloc(shape.missing)
    has_slots = slots is not None
    if SIZE > 1:
        has_slots = unanimous("promote_debit", tp_request(req), has_slots)
    if not has_slots:
        if slots is not None:
            allocator.free(slots)
        observation.conversion(req, 'native_allocation_declined', **pages)
        return
    observation.conversion(req, 'native_free_allocation', **pages)
    pool = allocator.get_kvcache()
    row = scheduler.req_to_token_pool.req_to_token[obj['owner']]
    try:
        stream = torch.cuda.current_stream()
        for event in obj['last_use'].values():
            stream.wait_event(event)
        for offset, layer in enumerate(obj['layers']):
            expand(obj['addresses'], offset, pool.get_kv_buffer(layer), slots)
        row[shape.head:shape.endpoint].copy_(slots)
        # req.prefix_indices may still name the leased prefix source. Clone its
        # actual native row before retiring that lease and keeping the head pin.
        req.prefix_indices = row[:len(req.prefix_indices)].to(dtype=torch.int64, copy=True)
        obj['release']()
    except BaseException:
        # Never advertise a destination after an unknown CUDA read or write.
        raise
    resident.ACTIVE.pop(obj['owner'])
    running.batch_is_full = False
    resident.FA_WORK = None
    obj['status'] = 'promoted'
    req._osdi_host_resident = None
    resident.write('missing_suffix_promoted', rid=req.rid, restored_tokens=shape.missing,
                   retained_native_head_tokens=shape.head, real_pages=resident.page_ids(slots[::PAGE] // PAGE),
                   observed_native_growth_reserve_tokens=reserve, generated_before_promotion=len(req.output_ids),
                   free_before_promotion=available,
                   waiting_requests=len(scheduler.waiting_queue),
                   promotion_host_elapsed_ns=time.monotonic_ns()-observed_promotion_begin)
