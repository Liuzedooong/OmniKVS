"""Raw NIXL wrapper that records exact component keys for a recovery diagnosis."""
import json
import os
import time

from measured_nixl import MeasuredNixl
from fast_int8_nixl import FastInt8Nixl


class KeyTraceMixin:
    def __init__(self, config, factory_kwargs=None):
        super().__init__(config, factory_kwargs)
        self._keys_path = os.environ['NIXL_KEYS_TRACE']

    def _batch_xfer(self, keys, key_strs, host_buffers, direction):
        result = super()._batch_xfer(keys, key_strs, host_buffers, direction)
        if direction == 'READ':
            row = {'time_unix': time.time(), 'rank': self._rank, 'success': bool(result) and all(result),
                   'objects': [{'key': key, 'bytes': size} for key, (_, size) in zip(key_strs, host_buffers)]}
            encoded = (json.dumps(row, sort_keys=True) + '\n').encode()
            fd = os.open(self._keys_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            try:
                if os.write(fd, encoded) != len(encoded):
                    raise OSError('short append to NIXL key trace')
            finally:
                os.close(fd)
        return result


class KeyTracingNixl(KeyTraceMixin, MeasuredNixl):
    pass


class KeyTracingFastInt8Nixl(KeyTraceMixin, FastInt8Nixl):
    pass
