"""Isolated opt-in observer for exact victims of an ordinary prefetch allocation."""
from functools import wraps
import logging
import os
from threading import local
from time import monotonic_ns, perf_counter_ns

logger = logging.getLogger(__name__)


def install(emit, include_backups=False):
    from sglang.srt.environ import envs
    from sglang.srt.mem_cache.rust_tree_core import adapter
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    _patch(UnifiedRadixCache, adapter, ComponentType, envs, emit, include_backups=include_backups)


def _patch(UnifiedRadixCache, adapter, ComponentType, envs, emit, include_backups=False):
    if getattr(UnifiedRadixCache, "_osdi_native_victim_observed", False):
        raise RuntimeError("ordinary eviction observer installed twice")
    active = local()
    original_init = UnifiedRadixCache.init_hicache
    original_aux = UnifiedRadixCache._alloc_prefetch_aux_staging
    original_drive = adapter.RustUnifiedTreeCore.drive_host_eviction

    @wraps(original_init)
    def init(tree, *args, **kwargs):
        result = original_init(tree, *args, **kwargs)
        if not callable(getattr(tree.tree_core._binding, "observe_one_mamba_host_eviction", None)):
            raise RuntimeError("native ordinary Mamba victim observation ABI is absent")
        emit("osdi_native_mamba_victim_observer_ready", pid=os.getpid(), page_size=tree.page_size,
             host_mode=tree.host_memory_mode, write_policy=tree.cache_controller.write_policy,
             observes_backup=include_backups)
        return result

    @wraps(original_aux)
    def aux(tree, info, hit_tokens):
        previous = getattr(active, "request", None)
        active.request = None
        op = info.operation
        if (tree.host_memory_mode == "cache"
                and tree.cache_controller.write_policy != "write_back"
                and tree.ongoing_prefetch.get(op.handle) is info
                and hit_tokens > 0 and hit_tokens % tree.page_size == 0
                and len(op.hash_value) >= hit_tokens // tree.page_size):
            active.request = (tree, op, info.prefetch_key, hit_tokens)
        try:
            return original_aux(tree, info, hit_tokens)
        finally:
            active.request = previous

    @wraps(original_drive)
    def drive(core, component_type, num_tokens):
        request = getattr(active, "request", None)
        backup = getattr(active, "backup", None) if request is None else None
        context = request or backup
        if (context is None or component_type != ComponentType.MAMBA or num_tokens != 1
                or core is not context[0].tree_core):
            return original_drive(core, component_type, num_tokens)
        tree = context[0]
        flag = envs.SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM.get()
        start = perf_counter_ns()
        raw, witness = core._binding.observe_one_mamba_host_eviction(flag)
        result = adapter._fill_evict_result(raw, adapter.DriveHostEvictionResult())
        elapsed = perf_counter_ns() - start
        try:
            # Generation comparison occurs in Rust while the original tree's
            # index allocation is pinned. Keep metadata I/O out of the free path.
            receipt = dict(native_tracker={int(k): v for k, v in result.tracker.items()},
                           full_host_tokens=sum(t.numel() for t in result.host_frees.get(ComponentType.FULL, ())),
                           state_host_slots=sum(t.numel() for t in result.host_frees.get(ComponentType.MAMBA, ())),
                           victim=witness, native_and_adapter_ns=elapsed, monotonic_ns=monotonic_ns())
            if request is not None:
                _, op, key, tokens = request
                emit("osdi_prefetch_ordinary_mamba_victim", rid=op.handle.rid,
                     attempt_id=op.handle.attempt_id, operation_id=op.id,
                     target_depth=op.storage_start + tokens,
                     target_hash=op.hash_value[tokens // tree.page_size - 1],
                     target_extra_key=key.extra_key, target_cache_salt=key.cache_salt, **receipt)
            else:
                backup[1].append(receipt)
        except Exception:
            logger.exception("Failed to record ordinary Mamba victim after native drive")
        return result

    if include_backups:
        original_backup = UnifiedRadixCache._execute_kv_backup

        @wraps(original_backup)
        def backup(tree, node_id, device_value, comp_xfers, sidecar_xfers):
            if (tree.host_memory_mode != "cache" or tree.cache_controller.write_policy == "write_back"
                    or ComponentType.MAMBA not in comp_xfers):
                return original_backup(tree, node_id, device_value, comp_xfers, sidecar_xfers)
            pool = tree.components[ComponentType.MAMBA]._mamba_pool_host
            free_before = pool.available_size()
            bank = getattr(tree, "_osdi_state_credit_bank", None)
            idle_slots = len(bank.held) if bank is not None else 0
            start = monotonic_ns()
            previous = getattr(active, "backup", None)
            evictions = []
            active.backup = (tree, evictions)
            try:
                result = original_backup(tree, node_id, device_value, comp_xfers, sidecar_xfers)
            finally:
                active.backup = previous
            if free_before <= 2 or result is None or evictions:
                try:
                    from placement_policy_observer import current_action_context
                    context = current_action_context() or {}
                    core = tree.tree_core
                    tail = core.get_hash_values(node_id)
                    depth = (len(core.get_prefix_hash_values(node_id)) + len(tail)) * tree.page_size
                    emit("osdi_backup_mamba_pressure", node=node_id, producer_rid=context.get("producer_rid"),
                         action_id=context.get("action_id"), depth=depth if tail else None,
                         target_hash=tail[-1] if tail else None, free_before=free_before,
                         free_after=pool.available_size(), idle_reserved_at_entry=idle_slots,
                         accepted=result is not None, start_monotonic_ns=start,
                         end_monotonic_ns=monotonic_ns(), native_evictions=evictions)
                except Exception:
                    logger.exception("Failed to record Host state backup under pressure")
            return result

        UnifiedRadixCache._execute_kv_backup = backup

    def detached_state_reclaim(tree, callback, tokens, receipts):
        previous = getattr(active, "backup", None)
        active.backup = (tree, receipts)
        try:
            return callback(tokens)
        finally:
            active.backup = previous

    UnifiedRadixCache._osdi_observe_detached_state_reclaim = detached_state_reclaim
    UnifiedRadixCache.init_hicache = init
    UnifiedRadixCache._alloc_prefetch_aux_staging = aux
    adapter.RustUnifiedTreeCore.drive_host_eviction = drive
    UnifiedRadixCache._osdi_native_victim_observed = True

