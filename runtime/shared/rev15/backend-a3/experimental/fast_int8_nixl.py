"""Optional AVX2/OpenMP codec for the isolated CPU/CPU NIXL experiment.

Shares exactly the v1 INT8 header, scale and payload layout. It is not enabled
in the native baseline or prior runs; use only after bitwise and model-quality
checks on the compiled library.
"""
import ctypes
import os
import zlib
import torch
import int8_nixl as base

LIBRARY = os.environ.get('FAST_CODEC_LIBRARY', '/work/experimental/build/libfast_int8.so')
THREADS = int(os.environ.get('FAST_CODEC_THREADS', '8'))
lib = ctypes.CDLL(LIBRARY)
signature = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
             ctypes.c_int64, ctypes.c_int, ctypes.c_int]
for name in ('encode_int8_groups', 'decode_int8_groups'):
    fn = getattr(lib, name)
    fn.argtypes = signature
    fn.restype = ctypes.c_int


def encode(source, target, dtype_code):
    raw_bytes = source.numel() * source.element_size()
    n, payload, encoded = base.layout(raw_bytes, dtype_code)
    if source.dtype != base.DTYPES[dtype_code] or target.dtype != torch.uint8 or target.numel() != encoded:
        raise ValueError('unexpected fast-codec tensor layout')
    q_addr = target.data_ptr() + base.ALIGN
    scale_addr = q_addr + n
    rc = lib.encode_int8_groups(source.data_ptr(), q_addr, scale_addr, n, dtype_code, THREADS)
    if rc:
        raise ValueError(f'fast encoder rejected input, rc={rc}')
    crc = zlib.crc32(memoryview(target.numpy())[base.ALIGN : base.ALIGN + payload])
    header = base.HEADER.pack(base.MAGIC, base.VERSION, base.GROUP, dtype_code, 0, raw_bytes, n, payload, crc)
    target[:len(header)].copy_(torch.frombuffer(bytearray(header), dtype=torch.uint8))


def decode(source, target, dtype_code):
    raw_bytes = target.numel() * target.element_size()
    n, payload, encoded = base.layout(raw_bytes, dtype_code)
    if source.dtype != torch.uint8 or source.numel() != encoded or target.dtype != base.DTYPES[dtype_code]:
        raise ValueError('unexpected fast-codec tensor layout')
    header = base.HEADER.unpack(bytes(source[:base.HEADER.size].tolist()))
    magic, version, group, dtype_stored, reserved, raw_stored, n_stored, size_stored, crc = header
    if (magic, version, group, dtype_stored, reserved, raw_stored, n_stored, size_stored) != (
        base.MAGIC, base.VERSION, base.GROUP, dtype_code, 0, raw_bytes, n, payload
    ):
        raise ValueError('incompatible or corrupt INT8 object header')
    if zlib.crc32(memoryview(source.numpy())[base.ALIGN : base.ALIGN + payload]) != crc:
        raise ValueError('corrupt INT8 object payload')
    q_addr = source.data_ptr() + base.ALIGN
    scale_addr = q_addr + n
    rc = lib.decode_int8_groups(q_addr, scale_addr, target.data_ptr(), n, dtype_code, THREADS)
    if rc:
        raise ValueError(f'fast decoder rejected object, rc={rc}')


class FastInt8Nixl(base.Int8Nixl):
    def __init__(self, storage_config, factory_kwargs=None):
        if THREADS < 1 or THREADS > 16:
            raise ValueError('FAST_CODEC_THREADS must be between 1 and 16')
        # This dynamic backend runs in its own scheduler process; the original
        # module file and all separately launched baselines remain untouched.
        base.encode = encode
        base.decode = decode
        super().__init__(storage_config, factory_kwargs)
        base.LOG.warning('AVX2/OpenMP CPU codec active, threads=%s, library=%s', THREADS, LIBRARY)
