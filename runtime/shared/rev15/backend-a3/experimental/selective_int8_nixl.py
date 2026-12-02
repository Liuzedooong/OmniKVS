"""Static per-component CPU INT8 storage policy for an isolated experiment.

Selected components use the exact group-256 encoded format from fast_int8_nixl;
the others stay raw. This assumes a fresh, policy-specific storage directory:
the per-kind policy is configuration, not stored in each raw object's header.
"""
import contextlib
import os
import time

import torch

import fast_int8_nixl as fast
import int8_nixl as base
from sglang.srt.mem_cache.storage.mmap import alloc_mmap
from sglang.srt.mem_cache.storage.nixl.hicache_nixl import HiCacheNixl


class SelectiveInt8Nixl(base.Int8Nixl):
    def __init__(self, storage_config, factory_kwargs=None):
        self._compressed = frozenset(filter(None, os.environ.get('INT8_COMPONENTS', 'temporal').split(',')))
        if not self._compressed or not self._compressed <= {'k', 'v', 'temporal', 'conv'}:
            raise ValueError(f'unsupported static component selection {self._compressed}')
        if ('k' in self._compressed) != ('v' in self._compressed):
            raise ValueError('this experiment must select K and V together')
        super().__init__(storage_config, factory_kwargs)
        base.LOG.warning('Static CPU INT8 component selection: %s', sorted(self._compressed))

    def _batch_xfer(self, keys, key_strs, host_buffers, direction):
        result_len = len(key_strs) if direction == 'READ' else len(keys)
        if not key_strs or len(key_strs) != len(host_buffers) or direction not in ('READ', 'WRITE'):
            return [False] * result_len
        started = time.perf_counter()
        entry = {'direction': direction, 'objects': len(key_strs), 'raw_bytes': 0,
                 'encoded_bytes': 0, 'kinds': {}, 'codec_s': 0.0, 'io_s': 0.0,
                 'compressed_components': sorted(self._compressed)}
        try:
            # Raw addresses remain registered with the native host pools;
            # only new encoded scratch buffers need temporary registration.
            scratch = []
            buffers = []
            encoded = []
            for key, (ptr, raw_bytes) in zip(key_strs, host_buffers):
                kind, code = base.component(key)
                use_int8 = kind in self._compressed
                if use_int8:
                    _, _, stored_bytes = base.layout(raw_bytes, code)
                    buf = alloc_mmap((stored_bytes,), torch.uint8)
                    if buf.data_ptr() % base.ALIGN:
                        raise ValueError('scratch buffer is not O_DIRECT aligned')
                    scratch.append(buf)
                    buffers.append((buf.data_ptr(), stored_bytes))
                    encoded.append((buf, code, ptr, raw_bytes))
                else:
                    stored_bytes = raw_bytes
                    buffers.append((ptr, raw_bytes))
                entry['raw_bytes'] += raw_bytes
                entry['encoded_bytes'] += stored_bytes
                stats = entry['kinds'].setdefault(kind, {'count': 0, 'raw_bytes': 0, 'encoded_bytes': 0})
                stats['count'] += 1
                stats['raw_bytes'] += raw_bytes
                stats['encoded_bytes'] += stored_bytes
            if direction == 'WRITE':
                start = time.perf_counter()
                for buf, code, ptr, raw_bytes in encoded:
                    fast.encode(base._view_ptr(ptr, raw_bytes, base.DTYPES[code]), buf, code)
                entry['codec_s'] = time.perf_counter() - start
            registrations = [(buf.data_ptr(), buf.numel(), 0, '') for buf in scratch]
            registration = self.registry._registered(registrations, 'DRAM') if registrations else contextlib.nullcontext(True)
            with registration as reg:
                if reg is None:
                    raise RuntimeError('encoded scratch buffer registration failed')
                start = time.perf_counter()
                result = HiCacheNixl._batch_xfer(self, keys, key_strs, buffers, direction)
                entry['io_s'] = time.perf_counter() - start
                if len(result) != result_len or not all(result):
                    raise RuntimeError('NIXL mixed raw/INT8 batch transfer failed')
            if direction == 'READ':
                start = time.perf_counter()
                for buf, code, ptr, raw_bytes in encoded:
                    fast.decode(buf, base._view_ptr(ptr, raw_bytes, base.DTYPES[code]), code)
                entry['codec_s'] = time.perf_counter() - start
            entry['success'] = True
            return [True] * result_len
        except Exception as exc:
            entry.update(success=False, error=repr(exc))
            base.LOG.exception('Selective INT8 prototype transfer failed')
            return [False] * result_len
        finally:
            entry['total_s'] = time.perf_counter() - started
            try:
                self._record(entry)
            except Exception:
                base.LOG.exception('Could not record selective INT8 transfer')
