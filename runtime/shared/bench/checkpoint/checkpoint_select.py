"""TP1 cache-mode checkpoint selection for the frozen NIXL baseline.

No allocation or operation mutation occurs here. The caller owns rollback.
A backend short result is only an upper bound; repeat until the same endpoint
is reported valid by every required pool. The frozen NIXL query's per-pool
maximum semantics establish maximality when the storage view is stable.
"""
from __future__ import annotations

import json
import logging
import os
import time

LOG = logging.getLogger(__name__)


def _trace(row):
    path = os.getenv('REV2_ENDPOINT_TRACE') or os.getenv('E1_CONTEXT_NIXL_TRACE')
    if not path:
        return
    try:
        data = (json.dumps(row, sort_keys=True) + '\n').encode()
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            if os.write(fd, data) != len(data):
                raise OSError('short checkpoint trace write')
        finally:
            os.close(fd)
    except Exception:
        LOG.exception('could not record checkpoint selection')


def fixed_point(limit_pages, query):
    """Find greatest joint endpoint, assuming each query returns the minimum
    of per-pool greatest feasible endpoints at or below the supplied bound.
    The final, same-size query validates all pools at the exact endpoint.
    """
    if type(limit_pages) is not int or limit_pages < 0:
        raise ValueError('invalid page limit')
    candidate = limit_pages
    history = []
    while candidate:
        result = query(candidate)
        if type(result) is not int or result < 0 or result > candidate:
            raise ValueError('backend returned an invalid checkpoint bound')
        history.append((candidate, result))
        if result == candidate:
            return candidate, history
        candidate = result
    return 0, history


def select_checkpoint(tree, operation, info, alloc_tokens):
    """Return a selected KV length or zero; failures close before any I/O.

    This experiment only supports cache-mode TP1/PP1 and a one-page Mamba
    checkpoint; under that layout aux staging consumes one slot for any
    positive endpoint, so a smaller checkpoint cannot cure aux slot exhaustion.
    Buffer mode / other topologies use the unmodified caller, not this helper.
    """
    from sglang.srt.mem_cache.hicache_storage import HiCacheStorageExtraInfo, PoolHitPolicy, PoolName
    import torch
    cc = tree.cache_controller
    handle = operation.handle
    row = {'event': 'checkpoint_select', 'rid': handle.rid,
           'attempt_id': handle.attempt_id, 'operation_id': operation.id,
           'pid': os.getpid(), 'time_unix': time.time(),
           'original_hit_tokens': operation.storage_hit_count,
           'allocated_tokens': alloc_tokens, 'storage_start': operation.storage_start,
           'assume_stored': bool(operation.assume_stored)}
    t0 = time.perf_counter()
    try:
        if tree.tp_world_size != 1 or tree.pp_size != 1:
            raise ValueError('checkpoint selection requires TP1 and PP1')
        for group in (tree.attn_cp_group, tree.attn_tp_group):
            if group is not None and torch.distributed.get_world_size(group=group) != 1:
                raise ValueError('checkpoint selection requires singleton attention groups')
        if operation.sidecar_hash_values is not None:
            raise ValueError('trimmed sidecar chain unsupported in cache mode')
        if alloc_tokens <= 0 or alloc_tokens % tree.page_size:
            raise ValueError('invalid allocation size')
        if len(operation.hash_value) * tree.page_size < alloc_tokens:
            raise ValueError('hash chain shorter than allocation')
        transfers = operation.pool_transfers or []
        trailing = [t for t in transfers if t.hit_policy == PoolHitPolicy.TRAILING_PAGES
                    and t.indices_from_pool != PoolName.KV]
        if not trailing or not any(t.name == PoolName.MAMBA for t in trailing):
            raise ValueError('requires a Mamba checkpoint transfer')
        # Explicitly limit staging to fixed one-page aux geometry. Generic SWA
        # or multi-page pools need resource-aware iterative allocation instead.
        for group in info.comp_xfers.values():
            for transfer in group:
                if transfer.indices_from_pool is None and transfer.host_indices is None:
                    if transfer.name != PoolName.MAMBA or len(transfer.keys or ()) != 1:
                        raise ValueError('unsupported auxiliary staging geometry')
        if any(len(t.keys or ()) != 1 for t in trailing):
            raise ValueError('unsupported trailing checkpoint geometry')
        keys = list(operation.hash_value[:alloc_tokens // tree.page_size])
        extra = HiCacheStorageExtraInfo(prefix_keys=list(operation.prefix_keys) if operation.prefix_keys else None)
        def query(n):
            return int(cc.storage_backend.batch_exists_v2(keys[:n], transfers, extra).kv_hit_pages)
        selected, history = fixed_point(len(keys), query)
        row.update(selected_tokens=selected * tree.page_size, query_pages=history,
                   decision='selected' if selected else 'no_complete_checkpoint')
        return selected * tree.page_size
    except Exception as exc:
        row.update(selected_tokens=0, decision='fallback', error=f'{type(exc).__name__}: {exc}')
        LOG.warning('checkpoint selection declined req=%s: %s', handle.rid, exc)
        return 0
    finally:
        row['selection_s'] = time.perf_counter() - t0
        _trace(row)
