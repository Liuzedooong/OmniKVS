"""Raw NIXL with optional request-scoped storage measurements for E1.

Only reads issued synchronously inside a HybridCacheController prefetch are
attributed to that request. Background writeback is intentionally unattributed.
These wall-clock spans can overlap each other and the native request queue time.
"""
import functools
import json
import logging
import os
import threading
import time

from measured_nixl import MeasuredNixl

LOG = logging.getLogger(__name__)
_local = threading.local()


def _operation(operation):
    handle = getattr(operation, 'handle', None)
    return {'rid': getattr(handle, 'rid', None),
            'attempt_id': getattr(handle, 'attempt_id', None),
            'operation_id': getattr(operation, 'id', None),
            'operation_start_monotonic_s': getattr(operation, 'start_time', None)}


def _append(row):
    try:
        path = os.environ['E1_CONTEXT_NIXL_TRACE']
        data = (json.dumps(row, sort_keys=True, allow_nan=False) + '\n').encode()
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            if os.write(fd, data) != len(data):
                raise OSError('short append to E1 request trace')
        finally:
            os.close(fd)
    except Exception:
        LOG.exception('Could not record E1 request-scoped storage trace')


def _wrap(controller, method_name):
    original = getattr(controller, method_name)

    @functools.wraps(original)
    def wrapped(self, operation, *args, **kwargs):
        old = getattr(_local, 'operation', None)
        context = _operation(operation)
        _local.operation = context
        start = time.monotonic_ns()
        success = False
        hit_tokens = None
        try:
            result = original(self, operation, *args, **kwargs)
            if method_name == '_storage_hit_query' and isinstance(result, tuple):
                hit_tokens = result[1]
            success = True
            return result
        finally:
            end = time.monotonic_ns()
            _append({'event': method_name, **context, 'rank': getattr(self, 'tp_rank', None),
                     'pid': os.getpid(), 'start_monotonic_ns': start, 'end_monotonic_ns': end,
                     'success': success, 'query_hit_tokens_before_tp_sync': hit_tokens,
                     'completed_tokens': getattr(operation, 'completed_tokens', None),
                     'note': 'May overlap queue, other ranks and asynchronous work; not additive.'})
            _local.operation = old
    return wrapped


def _wrap_reset(original):
    @functools.wraps(original)
    def wrapped(self, *args, **kwargs):
        # Scheduler-thread snapshot: completed but undrained ACKs can still be
        # present. Queue lengths are approximate and are not byte counts.
        if os.environ.get('E1_TRACE_RESET_BACKLOG') == '1':
            try:
                controller = getattr(self, 'cache_controller', None)
                queues = {}
                for name in ('backup_queue', 'ack_backup_queue', 'prefetch_queue',
                             'prefetch_buffer', 'ack_prefetch_queue'):
                    queue = getattr(controller, name, None)
                    queues[name] = queue.qsize() if queue is not None else None
                _append({'event': 'before_cache_reset', 'success': True, 'pid': os.getpid(),
                         'rank': getattr(controller, 'tp_rank', None),
                         'monotonic_ns': time.monotonic_ns(),
                         'ongoing_write_through_entries': len(getattr(self, 'ongoing_write_through', {})),
                         'ongoing_backup_entries': len(getattr(self, 'ongoing_backup', {})),
                         'queues': queues,
                         'note': 'Snapshot counts overlap; ACKs may already be complete; bytes unknown.'})
            except Exception:
                LOG.exception('Could not record E1 request-scoped storage trace: reset snapshot')
        return original(self, *args, **kwargs)
    return wrapped


def install():
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import HybridCacheController
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    if getattr(HybridCacheController, '_e1_context_instrumented', False):
        return
    for name in ('_storage_hit_query', '_page_transfer'):
        setattr(HybridCacheController, name, _wrap(HybridCacheController, name))
    UnifiedRadixCache.reset = _wrap_reset(UnifiedRadixCache.reset)
    HybridCacheController._e1_context_instrumented = True


class E1ContextNixl(MeasuredNixl):
    def __init__(self, config, factory_kwargs=None):
        install()
        super().__init__(config, factory_kwargs)

    def _batch_xfer(self, keys, key_strs, host_buffers, direction):
        components = {}
        for key, (_, size) in zip(key_strs, host_buffers):
            kind = ('temporal' if key.endswith('_mamba_temporal') else
                    'conv' if '_mamba_conv_' in key else
                    'k' if key.endswith('_k') else 'v' if key.endswith('_v') else 'unknown')
            entry = components.setdefault(kind, {'count': 0, 'bytes': 0})
            entry['count'] += 1
            entry['bytes'] += int(size)
        context = getattr(_local, 'operation', None)
        start = time.monotonic_ns()
        success = None
        try:
            # Call HiCacheNixl, avoiding the parent recorder's duplicate event.
            result = super(MeasuredNixl, self)._batch_xfer(keys, key_strs, host_buffers, direction)
            success = all(result)
            return result
        finally:
            end = time.monotonic_ns()
            _append({'event': 'nixl_batch', 'time_unix': time.time(), 'pid': os.getpid(),
                     'rank': self._rank, 'direction': direction, 'components': components,
                     'success': success, 'start_monotonic_ns': start, 'end_monotonic_ns': end,
                     'batch_elapsed_s': (end - start) / 1e9,
                     **(context or {'rid': None, 'attempt_id': None, 'operation_id': None,
                                    'operation_start_monotonic_s': None})})
