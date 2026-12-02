"""Compare exact, ready ordinary and rolling admissions under the native pin."""
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import time

MODE = os.environ.get("OSDI_ORDINARY_PRIVATE_CHOICE", "off")
if MODE not in {"off", "native", "rolling", "auto"}:
    raise ValueError("invalid ordinary/rolling route")
PRICE_FILE = os.environ.get("OSDI_ORDINARY_PRIVATE_PRICE")
PRICE = None
if PRICE_FILE and os.environ.get("OSDI_FULL_HISTORY_TP_SIZE", "1") == "1":
    raw = Path(PRICE_FILE).read_bytes()
    if sha256(raw).hexdigest() != os.environ.get("OSDI_ORDINARY_PRIVATE_PRICE_SHA256"):
        raise ValueError("failed to verify ordinary/rolling calibration")
    PRICE = json.loads(raw)
    if PRICE["schema"] != 1:
        raise ValueError("unknown ordinary/rolling calibration schema")


def choose(mode, shape, price):
    if mode in {"native", "rolling"}:
        return mode, "matched_route_control"
    if mode == "auto" and price is not None and price.get("shape") == shape:
        # Bounds use the same visible progress. Require a win for the group
        # clock as well as the focal request and any already-running peers.
        bounds = price.get("paired_rolling_minus_native_ms", {})
        names = ("focal", "ordinary", "group") if shape["ordinary_rows"] else ("focal", "group")
        if set(bounds) == set(names) and all(
            len(bounds[name]) == 2 and all(isfinite(x) for x in bounds[name])
            and bounds[name][0] <= bounds[name][1] < 0 for name in names
        ):
            return "rolling", "same_shape_paired_price"
        return "native", "price_does_not_favor_rolling"
    return "native", "no_comparable_frontend_price"


def _reserve_trial(free, sizes, normal, state_can_alias):
    for name, size in sizes:
        fitting = [i for i, capacity in enumerate(free) if capacity >= size]
        if fitting:
            i = min(fitting, key=free.__getitem__)
            if max((n - size if j == i else n for j, n in enumerate(free)), default=0) >= normal:
                free[i] -= size
                continue
        if name != "state" or not state_can_alias:
            return False
    return True


def _workspace(backup, rid, shape, state_bytes, normal):
    from batch_workspace import MAX_OWNERS, WORKSPACE_BYTES
    from missing_suffix.geometry import GG_SLAB_BYTES, align
    from rolling_private import slab_layout

    pool = backup.gpu_temp
    if (backup.config.mode != "GG" or backup.gpu_slab is None
            or pool.capacity != GG_SLAB_BYTES or backup.gpu_slab.nbytes != pool.capacity
            or backup._error is not None):
        return None
    with backup._gpu_cv, pool._lock:
        free = [end - start for start, end in pool._free]
        if os.environ.get("OSDI_STRICT_MULTI_OWNER") != "1":
            demand = slab_layout(shape, state_bytes, normal, pool.capacity).size
            if _reserve_trial(free, [("owner", align(demand))], align(normal), False):
                return demand
            return None
        arena = getattr(backup, "_strict_batch_arena", None)
        if arena is not None and (arena.failed or rid in arena.owners or len(arena.owners) >= MAX_OWNERS
                                  or arena.ordinary_reserve != normal):
            return None
        layout = slab_layout(shape, 0, normal, pool.capacity)
        sizes = []
        if arena is None or arena.expansion is None:
            sizes.append(("expansion", WORKSPACE_BYTES))
        sizes.extend((("owner", align(layout.size - layout.workspace)), ("state", align(state_bytes))))
        if _reserve_trial(free, sizes, align(normal), state_bytes <= layout.output_bytes):
            return sum(size for _, size in sizes)
        return None


def _waiting_receipt(adder, req):
    # Only observations from the real stock probe are usable. The scheduler
    # can supply the immediate next already-arrived row. No match is invoked
    # here and a past observation is not a current admission guarantee.
    waiter = getattr(adder, "_osdi_route_next", None)
    if waiter is None or waiter is req:
        return None
    handle = waiter.cache_request_handle
    snapshot = getattr(waiter, "_osdi_route_demand", None)
    if (handle is None or snapshot is None or snapshot[0] is not handle
            or snapshot[1:4] != (waiter.best_match_node, len(waiter.prefix_indices), waiter.host_hit_length)):
        return {"rid": waiter.rid, "attempt_id": getattr(handle, "attempt_id", None), "status": "unknown"}
    return dict(rid=waiter.rid, attempt_id=handle.attempt_id, status="last_native_probe",
                native_demand_tokens=snapshot[4], native_passed=snapshot[5])


def note(req, total, native, verdict):
    if MODE != "off":
        req._osdi_route_demand = (req.cache_request_handle, req.best_match_node, len(req.prefix_indices),
                                  req.host_hit_length, total, not isinstance(native, verdict))


def begin(adder, req, total, state_reserve, args, verdict, native):
    """Return (handled, verdict, ordinary_receipt) just before stock load-back."""
    no = False, None, None
    import full_tp
    scope = full_tp.request(req)
    if not full_tp.unanimous("ordinary_route_enabled", scope, MODE != "off" and req.host_hit_length > 0):
        return no

    import torch
    import resident
    import rev9_async_host as v9
    from missing_suffix import execution
    from missing_suffix.source import host_alias, mapped_addresses, select, verified_values
    from rolling_private import BLOCK_PAGES
    from sglang.srt.mem_cache.unified_cache.components.base import CacheTransferPhase, ComponentType

    tree = adder.tree_cache
    controller = tree.cache_controller
    restore = getattr(controller.l2_transfer_engine, "rev9_restore", None)
    handle, anchor = req.cache_request_handle, req.best_match_node
    def decline(reason, ticket=None):
        key = (handle, anchor, id(ticket), reason)
        if getattr(req, "_osdi_ordinary_private_declined", None) != key:
            req._osdi_ordinary_private_declined = key
            resident.write("ordinary_private_single_candidate", rid=req.rid,
                           attempt_id=getattr(handle, "attempt_id", None), anchor=int(anchor),
                           reason=reason, host_tokens=req.host_hit_length)
        full_tp.ordinary_candidate(req)
        return no

    unsupported = None
    if (getattr(req, "session_id", None) is not None or adder.prefill_delayer_single_pass is not None
            or native.is_chunked):
        unsupported = "session_delayer_or_chunked_prefill"
    elif (restore is None or not hasattr(restore, "_rev15_shared") or handle is None
            or handle.rid != req.rid or tree.buffer_pipeline is not None
            or (tree.linker is not None and tree.linker.has_hit(req.rid))
            or adder.kv_shard_granule
            or (torch.distributed.is_initialized() and torch.distributed.get_world_size() != full_tp.SIZE)
            or (execution.TARGET and req.rid != execution.TARGET)):
        unsupported = "unsupported_backend_or_attempt"
    if full_tp.wait_branch("ordinary_route_unsupported", scope, unsupported is not None):
        return decline(unsupported or "ordinary_peer_route_unsupported")
    # This is the stock read preparation at the locked selection boundary.
    # A ready rank must wait for its peer without handing the ticket to native upload.
    ticket, status = restore.get(tree, req, anchor)
    readiness = full_tp.gather("ordinary_preparation", scope,
                               status if status or (ticket is not None and ticket.pin is not None) else 2)
    if 2 in readiness:
        return decline("ordinary_preparation_changed", ticket)
    if 1 in readiness:
        decline("ordinary_preparation_pending", ticket)
        return True, verdict.OTHER, None
    prepared = ticket.future.result()
    if prepared.plan.started or prepared.plan.done:
        return decline("ordinary_preparation_already_claimed", ticket)

    counter = controller.layer_done_counter
    producer = (counter.producer_index + 1) % counter.num_counters
    if (anchor in tree.ongoing_load_back or not counter.events[producer].finish_event.query()
            or req.host_hit_length < max(1, tree.load_back_threshold)):
        return decline("ordinary_source_or_upload_lane_busy")
    free = int(tree._component_available_size(ComponentType.FULL))
    # The locked stock admission already passed. Leave eviction and upload
    # to the stock path when there is no immediately free destination.
    if full_tp.wait_branch("ordinary_requires_eviction", scope, free < req.host_hit_length):
        return decline("ordinary_destination_requires_eviction", ticket)
    if adder.rem_mamba_slots is not None and adder.rem_mamba_slots <= 0:
        return decline("no_mamba_slot")
    if (execution.PENDING or len(resident.ACTIVE) >= 4
            or (resident.ACTIVE and os.environ.get("OSDI_STRICT_MULTI_OWNER") != "1")):
        return decline("rolling_owner_budget")

    # Independently rebuild the currently legal ordinary path. Pass these
    # exact transfers to the existing rolling source certificate.
    kv, aux = tree.tree_core.build_load_back_spec(anchor, req=req)
    choice = select(tree, req, ComponentType.MAMBA, transfers=(kv, aux))
    if choice is None or tree._build_sidecar_transfers(
            CacheTransferPhase.LOAD_BACK, kv, aux):
        return decline("different_source_geometry_or_sidecars")
    proposal, kv, state = choice
    shape = proposal.shape
    if proposal.attempt != handle or ticket.key[-1] != handle or ticket.key[1] != anchor:
        return decline("source_attempt_changed")
    packed = shape.packed_budget(total)
    alternate = adder._select_prefill_admission(req, total_tokens=packed, **args)
    if isinstance(alternate, verdict) or native != alternate:
        return decline("different_or_denied_prefill_shape")
    values = verified_values(v9, tree, kv, state, prepared)
    if values is None:
        return decline("rolling_frame_layout")
    banks, _, aux_frames = values
    aliases = mapped_addresses(banks, host_alias)
    backup = restore._rev15_shared
    if (aliases is None or any(len(bank) != shape.missing_pages for bank in aliases)
            or backup.gpu_slab is None or req.prefix_indices.ndim != 1
            or req.prefix_indices.dtype not in (torch.int32, torch.int64)
            or req.prefix_indices.numel() != shape.head
            or tree.tree_core.is_root(proposal.device_node) != (shape.head == 0)
            or req.last_node != proposal.device_node
            or (shape.head > 0 and req.prefix_indices.device != backup.gpu_slab.device)):
        return decline("rolling_alias_or_device_layout")
    state_bytes = max(value.value.nbytes for value in aux_frames)
    ordinary_frame = execution.gg_frame_bound(v9, tree, kv, state)
    workspace_bytes = _workspace(backup, req.rid, shape, state_bytes, ordinary_frame)
    if workspace_bytes is None:
        return decline("rolling_workspace_not_ready")

    running = tuple(r for r in (adder.running_batch.reqs if adder.running_batch is not None else ())
                    if not r.finished())
    ordinary = tuple(r for r in running if getattr(r, "_osdi_host_resident", None) is None)
    before = int(adder.rem_total_tokens)
    waiter = _waiting_receipt(adder, req)
    key = dict(device=torch.cuda.get_device_name(backup.gpu_slab.device), layers=len(
                   resident.get_layers(tree.token_to_kv_pool_allocator.get_kvcache())),
               format="HICHQ4-v1", head_pages=shape.head//adder.page_size, host_pages=shape.missing_pages,
               tail=alternate.extend_len, requested_max_new_tokens=req.sampling_params.max_new_tokens,
               ordinary_rows=len(ordinary), ordinary_current_tokens=sorted(len(r.full_untruncated_fill_ids)
                                                                            for r in ordinary),
               private_rows=len(running)-len(ordinary), prefill_rows=len(adder.can_run_list),
               other_ordinary_uploads=len(tree.ongoing_load_back))
    action, rationale = choose(MODE, key, PRICE)
    stamp = dict(rid=req.rid, attempt_id=handle.attempt_id, anchor=int(anchor),
                 decision_id=f"{handle.attempt_id}:{time.monotonic_ns()}",
                 read_ticket_digest=sha256(str(id(ticket)).encode()).hexdigest())
    from progress_runtime import admission_quote, admission_submit
    if not full_tp.ordinary_candidate(req, proposal):
        return no
    native_legal = True
    action, rationale, history_plan = admission_quote(
        adder, req, running, key, packed, shape, ticket, prepared, backup,
        action, stamp, resident.write, free=free, total=total, state_bytes=state_bytes,
        workspace=workspace_bytes, native_legal=native_legal,
    )
    full_tp.agreed("dual_committed_choice", full_tp.request(req), action)
    resident.write("ordinary_private_quote", **stamp, mode=MODE, action=action, rationale=rationale,
                   shape=key, candidates=("native", "rolling") if native_legal else ("rolling",),
                   native_select_passed=True, native_destination_without_eviction=native_legal,
                   native_new_pages=shape.missing_pages, rolling_new_pages=0,
                   ordinary_restore_frame_count=len(prepared), state_stage_bytes=state_bytes,
                   ordinary_frame_guard_bytes=ordinary_frame, rolling_workspace_requested_bytes=workspace_bytes,
                   rolling_host_blocks_per_layer=(shape.missing_pages+BLOCK_PAGES-1)//BLOCK_PAGES,
                   native_free_tokens=free, native_total_budget_tokens=before,
                   native_full_demand_tokens=total, rolling_packed_demand_tokens=packed,
                   source_ready=True, same_prefill_progress=True,
                   known_waiting_count=adder.waiting_queue_len, next_waiter=waiter,
                   ordinary_running_rids=[r.rid for r in ordinary])
    if action == "rolling":
        def consume(current_tree, current_req, current_anchor):
            if (current_tree is tree and current_req is req and current_anchor == anchor
                    and req.cache_request_handle == handle and restore.pending.get(ticket.key) is ticket
                    and not prepared.plan.started and not prepared.plan.done):
                return ticket, 0
            return None, 2

        out = execution.try_admission(adder, req, total, state_reserve, args, verdict,
                                      choice=choice, get_ticket=consume, native_rejected=False)
        if any(row is req for row in adder.can_run_list):
            resident.write("ordinary_private_submit", **stamp, actual="rolling", status="committed",
                           native_loaded_tokens=0)
            admission_submit(req, history_plan, "rolling", "committed", 0, resident.write)
            return True, out, None
        if (restore.pending.get(ticket.key) is not ticket or prepared.plan.started
                or prepared.plan.done or execution.PENDING.get(req.rid) is not None):
            raise RuntimeError("rolling rejected after consuming ordinary restore ownership")
        resident.write("ordinary_private_submit", **stamp, actual=None, status="return_to_ordinary")
        admission_submit(req, history_plan, None, "return_to_ordinary", 0, resident.write)
    return False, None, stamp


def finish(receipt, loaded, *, committed, req):
    if receipt is not None:
        import resident
        resident.write("ordinary_private_submit", **receipt, actual="native" if committed else None,
                       status="committed" if committed else "retry",
                       native_loaded_tokens=len(loaded[0]) if loaded is not None else 0)
        from progress_runtime import admission_submit
        bound = getattr(req, "_osdi_history_plan_admission", None)
        if bound is not None and bound[1].snapshot["actor_decision_id"] == receipt["decision_id"]:
            admission_submit(req, bound[1], "native" if committed else None,
                             "committed" if committed else "retry",
                             len(loaded[0]) if loaded is not None else 0, resident.write)
