"""Experimental recovery from Host mirrors that also have Device and exact SSD copies.

This helper requires the private audited native guarded-reclaim binding.
It runs only after a caller has matched an exact SSD checkpoint and failed
the ordinary native Mamba staging allocation.
"""
import time


def reclaim_one(tree, operation, want_depth, emit, candidate_limit=8):
    from sglang.srt.mem_cache.hicache_storage import HiCacheStorageExtraInfo, PoolHitPolicy, PoolName, PoolTransfer
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    core = tree.tree_core
    binding = core._binding
    store = tree.cache_controller.storage_backend

    def confirm(keys):
        # The backend computes the common FULL and last Mamba point. Only
        # exact agreement proves the last state and all of its disk KV pages.
        state = PoolTransfer(name=PoolName.MAMBA, keys=[keys[-1]], hit_policy=PoolHitPolicy.TRAILING_PAGES)
        return store.batch_exists_v2(keys, [state], HiCacheStorageExtraInfo()).kv_hit_pages == len(keys)

    start = time.perf_counter_ns()
    candidates = binding.mamba_mirror_candidates(candidate_limit)
    checked = 0
    retries = []
    # Prefer a device-pinned mirror. Within each class the native order is MRU
    # first, preserving backups with devices likely to be reclaimed sooner.
    for owner, guard, device_locks in sorted(candidates, key=lambda item: item[2] == 0):
        keys = [*core.get_prefix_hash_values(owner), *core.get_hash_values(owner)]
        if not keys:
            continue
        checked += 1
        if not confirm(keys):
            retries.append({'node': owner, 'outcome':'no_exact_disk_checkpoint'})
            continue
        reclaim = binding.reclaim_mamba_host_mirror(owner, guard)
        if reclaim.tracker.get(int(ComponentType.MAMBA), 0) == 0:
            retries.append({'node': owner, 'outcome':'mirror_changed'})
            continue
        if (reclaim.tracker != {int(ComponentType.MAMBA):1} or reclaim.new_device_frees
                or list(reclaim.new_host_frees) != [int(ComponentType.MAMBA)]
                or len(reclaim.new_host_frees[int(ComponentType.MAMBA)]) != 1):
            raise RuntimeError('native reclaim returned resources outside one Host Mamba slot')
        tree._free_values(reclaim.new_device_frees, reclaim.new_host_frees)
        emit('osdi_mamba_mirror_reclaimed', rid=operation.handle.rid, operation_id=operation.id,
             attempt_id=operation.handle.attempt_id, request_depth=want_depth,
             owner=owner, host_slot=guard.host_index, device_locks=device_locks,
             donor_depth=len(keys)*tree.page_size, donor_digest=keys[-1], checks=checked,
             rejected=retries, decision_ns=time.perf_counter_ns()-start)
        return True
    emit('osdi_mamba_mirror_unavailable', rid=operation.handle.rid, operation_id=operation.id,
         attempt_id=operation.handle.attempt_id, request_depth=want_depth, checks=checked,
         rejected=retries, decision_ns=time.perf_counter_ns()-start)
    return False
