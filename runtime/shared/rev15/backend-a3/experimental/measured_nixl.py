"""Thin uncompressed NIXL wrapper that records per-batch component bytes/time."""
import dataclasses
import json
import logging
import os
import time
from sglang.srt.mem_cache.storage.nixl.hicache_nixl import HiCacheNixl

LOG = logging.getLogger(__name__)


class MeasuredNixl(HiCacheNixl):
    def __init__(self, config, factory_kwargs=None):
        extra = dict(config.extra_config or {})
        for field in ('backend_name', 'module_path', 'class_name', 'interface_v1'):
            extra.pop(field, None)
        if extra != {'use_direct_io': True, 'l3_cleaner_enabled': False}:
            raise ValueError(f'unexpected raw measurement config: {extra}')
        super().__init__(dataclasses.replace(config, extra_config=extra))
        self._rank = config.tp_rank
        self._trace = os.environ.get('MEASURED_NIXL_TRACE', '/work/logs/e1-measured-transfers.jsonl')

    def _batch_xfer(self, keys, key_strs, host_buffers, direction):
        components = {}
        for key, (_, size) in zip(key_strs, host_buffers):
            kind = ('temporal' if key.endswith('_mamba_temporal') else
                    'conv' if key.endswith('_mamba_conv_0') else
                    'k' if key.endswith('_k') else 'v' if key.endswith('_v') else 'unknown')
            entry = components.setdefault(kind, {'count': 0, 'bytes': 0})
            entry['count'] += 1
            entry['bytes'] += size
        start = time.perf_counter()
        success = None
        try:
            result = super()._batch_xfer(keys, key_strs, host_buffers, direction)
            success = all(result)
            return result
        finally:
            record = {'time_unix': time.time(), 'pid': os.getpid(), 'rank': self._rank,
                      'direction': direction, 'components': components, 'success': success,
                      'batch_elapsed_s': time.perf_counter() - start}
            try:
                fd = os.open(self._trace, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
                try:
                    data = (json.dumps(record, sort_keys=True) + '\n').encode()
                    if os.write(fd, data) != len(data):
                        raise OSError('short append to measured NIXL trace')
                finally:
                    os.close(fd)
            except OSError:
                # Preserve storage behavior but make loss of measurement
                # evidence visible to the run's independent acceptance gate.
                LOG.exception('Could not record measured NIXL transfer')
