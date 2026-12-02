"""Decline a confirmed small SSD suffix before staging, retaining a real Device prefix."""

from contextvars import ContextVar
from functools import wraps
from time import perf_counter_ns
from weakref import WeakValueDictionary


def prefer_device(tree, operation, req, probe_device, exact_ssd, emit):
    gap = operation.storage_hit_count
    base = operation.storage_start
    if (not base or not 0 < gap <= 1024 or gap % tree.page_size or base % tree.page_size
            or operation.assume_stored or operation.is_terminated() or operation.completed_tokens
            or operation.host_indices is not None or tree.host_memory_mode != "cache"
            or tree.buffer_pipeline is not None or tree.linker is not None or req is None
            or req.cache_request_handle != operation.handle or req.session or req.beam_group
            or req.is_retracted or req.retracted_stain or req.output_ids or req.storage_hit_length
            or req.kv.cache_protected_len != base or len(req.prefix_indices) != base
            or req.last_node != req.last_host_node or req.host_hit_length or req.mamba_host_hit_length):
        return
    info = tree.ongoing_prefetch.get(operation.handle)
    if (info is None or info.operation is not operation or info.host_indices is not None
            or info.anchor_node_id != req.last_node or tree.is_root(info.anchor_node_id)):
        return
    started = perf_counter_ns()
    node = info.anchor_node_id
    # Check the same namespace and live FULL path + genuine temporal/conv slot.
    # This runs on the scheduler thread without a new device pin or a GPU copy.
    if operation.last_hash is None or tree.get_last_hash_value(node) != operation.last_hash or not probe_device(tree, req, node, base):
        return
    checked = perf_counter_ns()
    exact, queries = exact_ssd(tree, operation, info, gap)
    confirmed = perf_counter_ns()
    act = exact == gap and queries > 0
    if act:
        # Keep native hit accounting and record the *unfulfilled real hit*. The
        # drain has already recorded the query hit and will call _try_alloc;
        # after revocation that callback sees no active operation and returns.
        tree._finish_storage_prefetch(operation.handle, fulfilled_tokens=0, reason="device_recompute")
        tree.revoke_pending_prefetch(operation.handle)
        assert operation.handle not in tree.ongoing_prefetch
        req._osdi_ssd_device_choice = (req.cache_request_handle, operation.id, node, base, gap)
    finished = perf_counter_ns()
    emit("osdi_ssd_read_choice", rid=req.rid, attempt=operation.handle.attempt_id,
         operation_id=operation.id, device_node=int(node), device_tokens=base, device_key=operation.last_hash,
         query_hit_tokens=gap, exact_ssd_tokens=exact, fixed_point_queries=queries,
         ssd_key=operation.hash_value[gap//tree.page_size-1], bypass=act,
         device_check_ns=checked-started, exact_check_ns=confirmed-checked,
         release_ns=finished-confirmed, decision_ns=finished-started)


def install(emit):
    import checkpoint_select
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.unified_radix_cache import ComponentType, UnifiedRadixCache

    active = WeakValueDictionary()
    meter = ContextVar("osdi_ssd_metadata_queries", default=None)
    base_probe = Scheduler._prefetch_kvcache
    base_outcome = UnifiedRadixCache._account_prefetch_outcome
    base_fixed = checkpoint_select.fixed_point

    @wraps(base_probe)
    def prefetch(scheduler, req, *args, **kwargs):
        active[req.cache_request_handle] = req
        return base_probe(scheduler, req, *args, **kwargs)

    @wraps(base_fixed)
    def fixed(pages, query):
        count = meter.get()
        if count is None:
            return base_fixed(pages, query)
        def counted(n):
            count[0] += 1
            return query(n)
        return base_fixed(pages, counted)

    def legal(tree, op, info, gap):
        count = [0]
        token = meter.set(count)
        try:
            depth = checkpoint_select.select_checkpoint(tree, op, info, gap)
        finally:
            meter.reset(token)
        return depth, count[0]

    def pinned_path(tree, req, node, depth):
        key = RadixKey(req.full_untruncated_fill_ids, extra_key=req.extra_key,
                       cache_salt=req.cache_salt, limit=depth)
        if tuple(tree.tree_core.match_full_device_prefix(key)) != (depth,node,depth):
            return False
        src = tree.tree_core.get_component_device_value(node, ComponentType.MAMBA)
        return src is not None and src.numel() == 1

    @wraps(base_outcome)
    def outcome(tree, operation, revoked):
        result = base_outcome(tree, operation, revoked)
        if not revoked:
            prefer_device(tree, operation, active.get(operation.handle), pinned_path, legal, emit)
        return result

    checkpoint_select.fixed_point = fixed
    Scheduler._prefetch_kvcache = prefetch
    UnifiedRadixCache._account_prefetch_outcome = outcome
    emit("osdi_ssd_read_choice_installed", max_gap=1024)
