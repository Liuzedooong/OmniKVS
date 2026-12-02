"""Replace only payload checks on an isolated GG restore worker."""
import copy
import ctypes
import hashlib
import json
import os
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def install():
    import rev15_restore as restore

    if getattr(restore, '_osdi_crc_installed', False):
        return
    manifest = json.loads((HERE / 'crc-libraries.json').read_text())
    hashes = {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in manifest}
    if hashes != manifest or set(hashes) != {'libdeflate.so.0','libhq_restore_crc.so'}:
        raise RuntimeError('restore CRC library signature mismatch')
    fast = ctypes.CDLL(str(HERE / 'libhq_restore_crc.so'))
    fast.rev2_crc.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                              ctypes.POINTER(ctypes.c_uint32), ctypes.c_int, ctypes.c_int]
    fast.rev2_crc.restype = ctypes.c_int
    original_prepare = restore.RestoreResolver.prepare
    original_check = restore._check_sealed

    def prepare(resolver, requests, host_guard, **options):
        requests = tuple(requests)
        for request in requests:
            request.metadata['_osdi_crc_context'] = resolver.context
        return original_prepare(resolver, requests, host_guard, **options)

    def check(bundle, items, mode):
        if mode != 'GG':
            return original_check(bundle, items, mode)
        from rev15_observability import trace
        from rev3_int4_cpu import layout
        items = tuple(items)
        context = items[0].metadata['_osdi_crc_context']
        if any(r.metadata['_osdi_crc_context'] != context for r in items):
            raise ValueError('mixed restore attempt in CRC job')
        proxy = copy.copy(bundle)
        proxy.codec = copy.copy(bundle.codec)
        proxy.codec.crc_lib = fast
        payload_bytes = sum(layout(r.raw_bytes, r.code).payload_bytes for r in items if r.code)
        begin = time.monotonic_ns()
        successful = False
        try:
            result = original_check(proxy, items, mode)
            successful = True
            return result
        finally:
            trace('osdi_hq_crc_restore_check', **context, frames=sum(bool(r.code) for r in items),
                  crc_payload_bytes=payload_bytes, success=successful, threads=proxy.codec.threads,
                  affinity=sorted(os.sched_getaffinity(0)), tid=threading.get_native_id(),
                  duration_ms=(time.monotonic_ns()-begin)/1e6, library_sha256=hashes)

    restore.RestoreResolver.prepare = prepare
    restore._check_sealed = check
    restore._osdi_crc_installed = True
