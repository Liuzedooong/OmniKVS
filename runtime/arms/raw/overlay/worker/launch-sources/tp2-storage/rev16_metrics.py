"""Rev16 request-level scheduler observations shared by every experiment arm.

Install once after Rev15 hooks, in each worker. The record is an observation of
native scheduler state at submitted extend batches; it is not a GPU timer or a
claim that physical SSD reads alone were consumed. Missing records fail closed.
"""
import functools
import json
import os
import threading
import time

_LOCK = threading.Lock()
_INSTALLED = False


def _emit(event, **data):
    path = os.environ.get('REV16_METRICS_PATH')
    if not path:
        raise RuntimeError('REV16_METRICS_PATH is required')
    record = {'event': event, 'time_unix_ns': time.time_ns(), 'pid': os.getpid(), **data}
    payload = (json.dumps(record, separators=(',', ':'), allow_nan=False) + '\n').encode()
    with _LOCK:
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            if os.write(fd, payload) != len(payload):
                raise OSError('short metrics write')
        finally:
            os.close(fd)


def _int(value):
    return int(value) if type(value) is int else None


def _snapshot(req):
    handle = getattr(req, 'cache_request_handle', None)
    r = getattr(req, 'extend_range', None)
    return {
        'rid': str(req.rid),
        'attempt_id': getattr(handle, 'attempt_id', None),
        'prompt_tokens': len(req.origin_input_ids),
        'extend_start': _int(getattr(r, 'start', None)),
        'extend_end': _int(getattr(r, 'end', None)),
        'extend_tokens': _int(getattr(r, 'length', None)),
        'prefix_tokens': len(req.prefix_indices),
        'cached_tokens': _int(getattr(req, 'cached_tokens', None)),
        'cached_device': _int(getattr(req, 'cached_tokens_device', None)),
        'cached_host': _int(getattr(req, 'cached_tokens_host', None)),
        'cached_storage': _int(getattr(req, 'cached_tokens_storage', None)),
        'breakdown_computed': getattr(req, '_cache_breakdown_computed', None),
        'retracted_stain': getattr(req, 'retracted_stain', None),
        'host_hit_length': _int(getattr(req, 'host_hit_length', None)),
        'host_loaded_length': _int(getattr(req, 'host_loaded_length', None)),
        'storage_hit_start': _int(getattr(req, 'storage_hit_start', None)),
        'storage_hit_length': _int(getattr(req, 'storage_hit_length', None)),
        'host_hit_is_storage': getattr(req, 'host_hit_is_storage', None),
    }


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import HybridCacheController
    old_prepare = ScheduleBatch.prepare_for_extend
    old_run = Scheduler.run_batch
    old_write = UnifiedRadixCache.write_backup_storage
    old_check = UnifiedRadixCache.check_hicache_events
    old_page_backup = HybridCacheController._page_backup

    @functools.wraps(old_page_backup)
    def page_backup(controller, operation):
        result = old_page_backup(controller, operation)
        transfers = [x for x in (operation.pool_transfers or []) if controller.should_backup(x)]
        sidecars = [{'name':str(x.name), 'expected_pages':len(x.keys) if x.keys is not None else None} for x in transfers]
        hits = {str(k):int(v) for k,v in operation.pool_storage_result.extra_pool_hit_pages.items()}
        _emit('rev16_ssd_write_result', operation_id=str(operation.id),
              kv_completed_tokens=_int(operation.completed_tokens),
              kv_expected_tokens=len(operation.hash_value) * controller.page_size,
              backup_skip=bool(controller.backup_skip), sidecars=sidecars, sidecar_prefix_success_pages=hits)
        return result

    # The Rev15 coordinator can submit deferred writes during event polling,
    # bypassing a wrapper of write_backup_storage. Observe both paths and use
    # operation IDs, retaining unmatched events as audit failures.
    def capture(tree):
        current = {str(op): str(value[0]) for op, value in tree.ongoing_backup.items()}
        known = getattr(tree, '_rev16_ssd_known', {})
        for op in current.keys() - known.keys():
            _emit('rev16_ssd_backup_submitted', operation_id=op, node=current[op])
        for op in known.keys() - current.keys():
            _emit('rev16_ssd_backup_retired', operation_id=op, node=known[op])
        for op in current.keys() & known.keys():
            if current[op] != known[op]:
                raise RuntimeError('Rev16 storage operation identity changed')
        tree._rev16_ssd_known = current

    @functools.wraps(old_write)
    def write(tree, node_id, *args, **kwargs):
        capture(tree)
        result = old_write(tree, node_id, *args, **kwargs)
        capture(tree)
        return result

    @functools.wraps(old_check)
    def check(tree, *args, **kwargs):
        capture(tree)
        result = old_check(tree, *args, **kwargs)
        capture(tree)
        return result

    @functools.wraps(old_prepare)
    def prepare(batch, *args, **kwargs):
        result = old_prepare(batch, *args, **kwargs)
        # Capture only prepared prefill requests. Mixed batches later append
        # decode requests, which must not be counted as prefill work.
        pending = [_snapshot(req) for req in batch.reqs]
        if len(pending) != len(batch.extend_lens):
            raise RuntimeError('Rev16 extend request count mismatch')
        for row, length in zip(pending, batch.extend_lens):
            if row['extend_tokens'] != length:
                raise RuntimeError('Rev16 extend range mismatch')
        batch._rev16_prepared_extends = pending
        return result

    @functools.wraps(old_run)
    def run(scheduler, batch, *args, **kwargs):
        pending = getattr(batch, '_rev16_prepared_extends', None)
        if pending is not None:
            del batch._rev16_prepared_extends
            from sglang.srt.runtime_context import get_parallel
            info = {'forward_mode': str(batch.forward_mode),
                    'queue_depth': len(scheduler.waiting_queue),
                    'running_count': len(scheduler.running_batch.reqs),
                    'requests': pending,
                    'rank': int(get_parallel().tp_rank),
                    'scheduler_dispatch_ns': time.monotonic_ns()}
        try:
            result = old_run(scheduler, batch, *args, **kwargs)
        except BaseException as exc:
            if pending is not None:
                _emit('rev16_extend_failed', error=type(exc).__name__, **info)
            raise
        if pending is not None:
            _emit('rev16_extend_submitted', scheduler_dispatch_return_ns=time.monotonic_ns(), **info)
        return result

    ScheduleBatch.prepare_for_extend = prepare
    Scheduler.run_batch = run
    UnifiedRadixCache.write_backup_storage = write
    UnifiedRadixCache.check_hicache_events = check
    HybridCacheController._page_backup = page_backup
    _INSTALLED = True
    _emit('rev16_metrics_installed', version=1, mode=os.environ.get('REV15_MODE'))
