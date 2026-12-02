"""Opt-in diagnostic for hybrid-prefetch truncation; not a performance baseline."""
import functools
import os
import logging
import time

from e1_context_nixl import E1ContextNixl, _append, _local, _operation

LOG = logging.getLogger(__name__)


def _keys(transfers):
    return [{'pool': str(t.name), 'policy': str(t.hit_policy),
             'keys': list(t.keys) if t.keys is not None else None} for t in transfers or []]


def wrap_query(original):
    @functools.wraps(original)
    def wrapped(self, operation, *args, **kwargs):
        result = original(self, operation, *args, **kwargs)
        try:
            _append({'event': 'prefetch_query_detail', **_operation(operation),
                     'rank': getattr(self, 'tp_rank', None), 'monotonic_ns': time.monotonic_ns(),
                     'assume_stored': bool(operation.assume_stored),
                     'returned_hashes': list(result[0]), 'returned_tokens': result[1],
                     'sidecars': _keys(operation.pool_transfers)})
        except Exception:
            LOG.exception('Could not record E1 request-scoped storage trace: query detail')
        return result
    return wrapped


def wrap_retarget(original):
    @functools.wraps(original)
    def wrapped(self, transfers, all_hashes, kv_hit_pages):
        try:
            before = _keys(transfers)
        except Exception:
            LOG.exception('Could not record E1 request-scoped storage trace: retarget capture')
            before = None
        value = original(self, transfers, all_hashes, kv_hit_pages)
        try:
            _append({'event': 'prefetch_retarget_detail', **(getattr(_local, 'operation', None) or {}),
                     'rank': getattr(self, 'tp_rank', None), 'monotonic_ns': time.monotonic_ns(),
                     'all_hashes': list(all_hashes), 'retained_kv_pages': kv_hit_pages,
                     'sidecars_before': before, 'sidecars_after': _keys(transfers)})
        except Exception:
            LOG.exception('Could not record E1 request-scoped storage trace: retarget detail')
        return value
    return wrapped


def wrap_check(original):
    @functools.wraps(original)
    def wrapped(self, request, operation, *args, **kwargs):
        try:
            details = {'event': 'prefetch_validation_detail', **_operation(operation),
                       'rank': getattr(getattr(self, 'cache_controller', None), 'tp_rank', None),
                       'monotonic_ns': time.monotonic_ns(),
                       'completed_tokens_before_validation': operation.completed_tokens,
                       'sidecars': _keys(operation.pool_transfers),
                       'pool_hits': {str(k): v for k, v in operation.pool_storage_result.extra_pool_hit_pages.items()}}
        except Exception:
            LOG.exception('Could not record E1 request-scoped storage trace: validation capture')
            details = None
        result = original(self, request, operation, *args, **kwargs)
        if details is not None:
            _append({**details, 'accepted': bool(result)})
        return result
    return wrapped


def install():
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import HybridCacheController
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    if getattr(HybridCacheController, '_e1_prefetch_audit_installed', False):
        return
    HybridCacheController._storage_hit_query = wrap_query(HybridCacheController._storage_hit_query)
    HybridCacheController._sync_trailing_keys = wrap_retarget(HybridCacheController._sync_trailing_keys)
    UnifiedRadixCache._check_hybrid_prefetch_result = wrap_check(UnifiedRadixCache._check_hybrid_prefetch_result)
    HybridCacheController._e1_prefetch_audit_installed = True


class E1PrefetchAuditNixl(E1ContextNixl):
    def __init__(self, config, factory_kwargs=None):
        super().__init__(config, factory_kwargs)
        install()

    def _query_keys_exist(self, keys):
        result = super()._query_keys_exist(keys)
        try:
            _append({'event': 'prefetch_exists_detail', **(getattr(_local, 'operation', None) or {}),
                     'rank': self._rank, 'monotonic_ns': time.monotonic_ns(),
                     'keys': list(keys), 'exists': [bool(x) for x in result],
                     'note': 'NIXL query result at this instant; not a later transfer guarantee'})
        except Exception:
            LOG.exception('Could not record E1 request-scoped storage trace: exists detail')
        return result

    def _batch_xfer(self, keys, key_strs, host_buffers, direction):
        started = time.monotonic_ns()
        result = super()._batch_xfer(keys, key_strs, host_buffers, direction)
        ended = time.monotonic_ns()
        try:
            # Native FILE returns the same whole-batch success for every key.
            # A post-failure stat is a separate observation, not a per-key I/O result.
            checks = []
            if direction == 'READ' and result and not all(result) and self.backend_selector.mem_type == 'FILE':
                for key in key_strs:
                    check_start = time.monotonic_ns()
                    path = self.file_manager.get_file_path(key)
                    try:
                        os.stat(path)
                        status = {'exists': True, 'errno': None}
                    except OSError as exc:
                        status = {'exists': False, 'errno': exc.errno}
                    checks.append({'key': key, 'path': path, **status, 'start_monotonic_ns': check_start,
                                   'end_monotonic_ns': time.monotonic_ns()})
            _append({'event': 'prefetch_batch_key_detail', **(getattr(_local, 'operation', None) or {}),
                     'rank': self._rank, 'monotonic_ns': ended, 'start_monotonic_ns': started,
                     'end_monotonic_ns': ended, 'direction': direction,
                     'key_strs': list(key_strs), 'batch_result': list(result), 'post_failure_stat': checks,
                     'buffer_bytes': [int(size) for _, size in host_buffers],
                     'note': 'Batch result is replicated by native FILE; post-failure stat is only a later observation, '
                             'not proof of the precise cause of transfer failure.'})
        except Exception:
            LOG.exception('Could not record E1 request-scoped storage trace: batch key detail')
        return result
