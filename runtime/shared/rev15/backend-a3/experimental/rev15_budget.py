"""Physical cache-storage accounting; model weights and process RSS are separate.

Counts backing storage capacity, not logical tokens or tensor-view sizes.
Restore and codec metadata are reserved upper bounds, reported as such.
"""

MIB = 1024**2
METADATA_ALLOWANCE = 64 * MIB


def union_bytes(intervals):
    merged = []
    for start, end in sorted(intervals):
        if type(start) is not int or type(end) is not int or start <= 0 or end <= start:
            raise ValueError('invalid backing storage interval')
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return sum(end-start for start, end in merged)


def tensor_intervals(value):
    if isinstance(value, (list, tuple)):
        out = []
        for item in value: out.extend(tensor_intervals(item))
        return out
    if getattr(getattr(value, 'device', None), 'type', None) != 'cpu':
        raise TypeError('Host pool backing storage must be CPU tensors')
    storage = value.untyped_storage()
    size, pointer = storage.nbytes(), storage.data_ptr()
    if size == 0: return []
    return [(int(pointer), int(pointer + size))]


def verify_controller(controller, config, emit):
    intervals, pools = [], {}
    for name, entry in controller.mem_pool_host.entry_map.items():
        pool = entry.host_pool
        # These are the explicitly audited v0.5.21 MHA/Mamba backing buffers.
        # New pool types must supply an adapter instead of being guessed from
        # arbitrary object attributes and silently undercounted.
        owned = tensor_intervals(pool.kv_buffer)
        pools[str(getattr(name, 'value', name))] = union_bytes(owned)
        intervals.extend(owned)
    retained = union_bytes(intervals)
    raw = 0
    if config.compressed:
        backup = controller.l2_transfer_engine.rev9_backup
        raw_intervals = tensor_intervals(backup.slab)
        raw = union_bytes(raw_intervals)
        if raw != config.raw_pool_bytes:
            raise RuntimeError('allocated raw slab differs from configured capacity')
        if union_bytes(intervals + raw_intervals) != retained + raw:
            raise RuntimeError('raw slab must not alias retained Host frames')
    restore = config.restore_bytes if config.compressed else 0
    reserved = retained + raw + restore + METADATA_ALLOWANCE
    result = {'retained_host_backing_bytes': retained, 'pool_backing_bytes': pools,
              'raw_host_backing_bytes': raw, 'restore_capacity_reserved_bytes': restore,
              'metadata_allowance_bytes': METADATA_ALLOWANCE,
              'cache_data_and_reservations_bytes': reserved,
              'host_total_cap_bytes': config.host_total_cap_bytes,
              'budget_pass': reserved <= config.host_total_cap_bytes,
              'scope': 'cache data allocations and explicit reservations; excludes model weights, runtime and OS RSS',
              'metadata_allowance_is_measured': False}
    emit('rev15_cache_budget_verified', mode=config.mode, **result)
    if not result['budget_pass']:
        raise RuntimeError('physical cache allocation and reservations exceed Host budget')
    controller.rev15_cache_budget = result
    return result

