"""Choose an existing device endpoint at native prefill admission after late prefetch."""

from functools import wraps
import os

# The cold control probes full recomputation. Gap controls require a non-root
# device checkpoint in the same native match as a deeper complete host hit.
GAP_LIMIT = {"cold": None, "gap1024": 1024, "gap4096": 4096, "observe4096": 4096}


def candidate(req, mode):
    shallow = len(req.prefix_indices)
    gap = req.host_hit_length
    if (gap <= 0 or req.mamba_host_hit_length != 1 or req.swa_host_hit_length
            or req.storage_hit_length or req.host_hit_is_storage or req.host_loaded_length
            or req.kv.cache_protected_len != shallow or req.kv.holds_mamba
            or req.kv.mamba_cow_src_index is not None or req.kv.mamba_needs_clear
            or req.session is not None or req.beam_group is not None or req.output_ids
            or req.is_retracted or req.retracted_stain or req.input_embeds is not None
            or req.multimodal_inputs is not None or req.positional_embed_overrides is not None):
        return False
    limit = GAP_LIMIT[mode]
    return shallow == 0 if limit is None else (shallow > 0 and gap <= limit)


def select(tree, req, mode, mamba, rematch):
    if not candidate(req, mode) or tree.buffer_pipeline is not None or tree.linker is not None:
        return None
    shallow, upper, lower = len(req.prefix_indices), req.best_match_node, req.last_node
    gap = req.host_hit_length
    if (shallow % tree.page_size or gap % tree.page_size or upper == lower
            or tree.is_root(lower) != (shallow == 0) or not tree.is_backuped(upper)
            or not tree.tree_core.component_has_host_value_only(upper, mamba)):
        return None
    if shallow:
        src = tree.tree_core.get_component_device_value(lower, mamba)
        if src is None or src.numel() != 1 or tree.tree_core.is_full_device_evicted(lower):
            return None
    # Read the native transfer spec before any destination allocation. Host-only
    # Mamba above excludes a COW from the original deeper match. A conflicting
    # load or resident FULL behind an absent state can change physical costs.
    kx, aux = tree.tree_core.build_load_back_spec(upper, req=req)
    sx = aux.get(mamba, ())
    if (kx.host_indices is None or kx.host_indices.numel() != gap or len(sx) != 1
            or sx[0].host_indices is None or sx[0].host_indices.numel() != 1
            or list(sx[0].nodes_to_load or ()) != [upper]):
        return None

    choice = dict(device_tokens=shallow, host_gap_tokens=gap, deep_tokens=shallow + gap,
                  device_node=int(lower), host_node=int(upper),
                  device_key=tree.get_last_hash_value(lower) if shallow else None,
                  host_key=tree.get_last_hash_value(upper), kv_transfer_tokens=gap,
                  state_source_slots=1, native_cow=False)
    if mode == "observe4096":
        return choice

    # Ask native matching/COW to bind the owner of the actual shallow state.
    # No SSD re-query and no invented device prefix. The full lookup has already
    # validated its late prefetch anchor, made its storage decision and checked
    # for a real queue-time device eviction when this adder hook runs.
    result = rematch(tree, req, shallow)
    if (len(result.device_indices) != shallow or result.last_device_node != lower
            or result.best_match_node != lower or result.host_hit_length
            or result.mamba_host_hit_length or result.swa_host_hit_length
            or bool(req.kv.holds_mamba) != bool(shallow)
            or (req.kv.mamba_cow_src_index is not None) != bool(shallow)):
        raise RuntimeError("selected device endpoint failed native constrained match or Mamba COW")
    req.prefix_indices = result.device_indices
    req.best_match_node = lower
    req.host_hit_length = 0
    req.mamba_host_hit_length = 0
    # last_node and protected_len already designate this device receipt. Keep
    # the original namespace, last_host_node (L3 context), branch hint and any
    # prefetch accounting. The native adder alone takes the admission lock.
    choice["native_cow"] = bool(shallow)
    return choice


def observe_native_order(scheduler_cls, get_flag, emit):
    """Retire the observer after a genuine native consecutive-extend decision."""
    original = scheduler_cls.is_disable_overlap_for_batch
    seen = False
    @wraps(original)
    def after(scheduler, batch, last_batch):
        nonlocal seen
        result = original(scheduler, batch, last_batch)
        if not seen:
            seen = True
            emit("osdi_prefill_order_read", raw=os.getenv("SGLANG_DISABLE_CONSECUTIVE_PREFILL_OVERLAP"),
                 native_flag=get_flag(), dp_sync=bool(scheduler.require_mlp_sync))
        def extend(b):
            return b and (b.is_extend_in_batch if scheduler.require_mlp_sync else b.forward_mode.is_extend())
        if result and extend(batch) and extend(last_batch):
            emit("osdi_prefill_order_applied", native_flag=get_flag(), previous=str(last_batch.forward_mode),
                 current=str(batch.forward_mode), previous_rids=[r.rid for r in last_batch.reqs],
                 current_rids=[r.rid for r in batch.reqs], native_return=bool(result))
            scheduler_cls.is_disable_overlap_for_batch = original
        return result
    scheduler_cls.is_disable_overlap_for_batch = after


def install(mode, emit):
    from capacity import INT4_CHECKPOINT_BYTES, INT4_KV_BYTES_PER_TOKEN
    from sglang.srt.managers.schedule_policy import PrefillAdder
    from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.unified_radix_cache import ComponentType

    if os.getenv("SGLANG_DISABLE_CONSECUTIVE_PREFILL_OVERLAP") == "1":
        from sglang.srt.environ import envs
        from sglang.srt.managers.scheduler import Scheduler
        observe_native_order(Scheduler, envs.SGLANG_DISABLE_CONSECUTIVE_PREFILL_OVERLAP.get, emit)
    host_mode = "observe4096" if mode == "ssd_gap1024" else mode
    if host_mode not in GAP_LIMIT or getattr(PrefillAdder, "_osdi_read_endpoint", None):
        raise ValueError("invalid read endpoint hook " + str(mode))
    if mode == "ssd_gap1024":
        from read_ssd_endpoint import install as install_ssd
        install_ssd(emit)
    original = PrefillAdder.add_one_req

    def rematch(tree, req, depth):
        key = RadixKey(req.full_untruncated_fill_ids, extra_key=req.extra_key,
                       cache_salt=req.cache_salt, limit=depth)
        return tree.match_prefix(MatchPrefixParams(key=key, req=req, cow_mamba=True))

    @wraps(original)
    def add(adder, req, *args, **kwargs):
        device_before = len(req.prefix_indices)
        host_before = req.host_hit_length
        state_before = req.mamba_host_hit_length
        choice = select(adder.tree_cache, req, host_mode, ComponentType.MAMBA, rematch)
        result = original(adder, req, *args, **kwargs)
        if choice is not None:
            committed = bool(adder.can_run_list and adder.can_run_list[-1] is req)
            emit("osdi_read_endpoint_decision", rid=req.rid, mode=mode,
                 selected="host_native" if host_mode == "observe4096" else "device",
                 attempt=req.cache_request_handle.attempt_id, committed=committed,
                 committed_prefix=len(req.prefix_indices) if committed else None,
                 actual_host_load=req.host_loaded_length, actual_storage_hit=req.storage_hit_length,
                 proposed_source_bytes=choice['kv_transfer_tokens'] * INT4_KV_BYTES_PER_TOKEN + INT4_CHECKPOINT_BYTES,
                 **choice)
        elif host_before > 0:
            emit("osdi_read_endpoint_outside_rule", rid=req.rid, mode=mode,
                 attempt=req.cache_request_handle.attempt_id, device_tokens=device_before,
                 host_gap_tokens=host_before, host_state_slots=state_before,
                 actual_storage_hit=req.storage_hit_length, actual_host_load=req.host_loaded_length,
                 committed=bool(adder.can_run_list and adder.can_run_list[-1] is req))
        ssd = getattr(req, "_osdi_ssd_device_choice", None)
        if ssd and ssd[0] == req.cache_request_handle and adder.can_run_list and adder.can_run_list[-1] is req:
            emit("osdi_ssd_read_admission", rid=req.rid, attempt=ssd[0].attempt_id,
                 operation_id=ssd[1], proposed_node=int(ssd[2]), device_tokens=ssd[3], gap=ssd[4],
                 actual_node=int(req.last_node), actual_prefix=len(req.prefix_indices),
                 native_cow=req.kv.mamba_cow_src_index is not None,
                 host_load=req.host_loaded_length, storage_hit=req.storage_hit_length)
            del req._osdi_ssd_device_choice
        return result

    PrefillAdder.add_one_req = add
    PrefillAdder._osdi_read_endpoint = mode
    emit("osdi_read_endpoint_installed", mode=mode, max_nonzero_gap=GAP_LIMIT[host_mode])
