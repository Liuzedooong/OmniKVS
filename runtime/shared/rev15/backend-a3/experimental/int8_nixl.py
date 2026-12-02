"""Experimental CPU/CPU INT8 NIXL backend for an isolated HiCache study.

This is a correctness prototype, not an optimized codec or a production
storage format. It assumes this study's BF16 K/V and conv, FP32 temporal
sidecars, and zero-copy component naming. Keep its SSD directory separate
from every raw or differently configured backend.
"""
import ctypes
import dataclasses
import json
import logging
import os
import struct
import time
import zlib

import torch

from sglang.srt.mem_cache.storage.mmap import alloc_mmap
from sglang.srt.mem_cache.storage.nixl.hicache_nixl import HiCacheNixl

LOG = logging.getLogger(__name__)
MAGIC = b"HICINT8\0"
VERSION = 1
GROUP = 256
ALIGN = 4096
HEADER = struct.Struct("<8sIIIIQQQI")
DTYPES = {1: torch.bfloat16, 2: torch.float32}


def component(key):
    if key.endswith("_mamba_temporal"):
        return "temporal", 2
    if key.endswith("_mamba_conv_0"):
        return "conv", 1
    if key.endswith("_k"):
        return "k", 1
    if key.endswith("_v"):
        return "v", 1
    raise ValueError(f"unsupported or non-zero-copy cache object: {key}")


def layout(raw_bytes, dtype_code):
    itemsize = torch.empty((), dtype=DTYPES[dtype_code]).element_size()
    if raw_bytes <= 0 or raw_bytes % (itemsize * GROUP):
        raise ValueError("raw bytes do not contain complete quantization groups")
    n = raw_bytes // itemsize
    payload = n + n // GROUP * 4
    encoded = (ALIGN + payload + ALIGN - 1) // ALIGN * ALIGN
    return n, payload, encoded


def _view_ptr(ptr, nbytes, dtype):
    return torch.frombuffer((ctypes.c_uint8 * nbytes).from_address(ptr), dtype=dtype)


def encode(source, target, dtype_code):
    raw_bytes = source.numel() * source.element_size()
    n, payload, encoded = layout(raw_bytes, dtype_code)
    if source.dtype != DTYPES[dtype_code] or target.dtype != torch.uint8 or target.numel() != encoded:
        raise ValueError("unexpected codec tensor layout")
    x = source.float().reshape(-1, GROUP)
    if not torch.isfinite(x).all().item():
        raise ValueError("non-finite input rejected")
    maxima = x.abs().amax(dim=1, keepdim=True)
    scale = torch.where(maxima == 0, torch.ones_like(maxima), maxima / 127.0)
    q = torch.round(x / scale).clamp_(-127, 127).to(torch.int8).reshape(-1)
    target[ALIGN : ALIGN + n].view(torch.int8).copy_(q)
    target[ALIGN + n : ALIGN + payload].view(torch.float32).copy_(scale.reshape(-1))
    crc = zlib.crc32(memoryview(target.numpy())[ALIGN : ALIGN + payload])
    header = HEADER.pack(MAGIC, VERSION, GROUP, dtype_code, 0, raw_bytes, n, payload, crc)
    target[: len(header)].copy_(torch.frombuffer(bytearray(header), dtype=torch.uint8))


def decode(source, target, dtype_code):
    raw_bytes = target.numel() * target.element_size()
    n, payload, encoded = layout(raw_bytes, dtype_code)
    if source.dtype != torch.uint8 or source.numel() != encoded or target.dtype != DTYPES[dtype_code]:
        raise ValueError("unexpected codec tensor layout")
    header = HEADER.unpack(bytes(source[: HEADER.size].tolist()))
    magic, version, group, dtype_stored, reserved, raw_stored, n_stored, size_stored, crc = header
    if (magic, version, group, dtype_stored, reserved, raw_stored, n_stored, size_stored) != (
        MAGIC, VERSION, GROUP, dtype_code, 0, raw_bytes, n, payload
    ):
        raise ValueError("incompatible or corrupt INT8 object header")
    if zlib.crc32(memoryview(source.numpy())[ALIGN : ALIGN + payload]) != crc:
        raise ValueError("corrupt INT8 object payload")
    q = source[ALIGN : ALIGN + n].view(torch.int8).reshape(-1, GROUP)
    scale = source[ALIGN + n : ALIGN + payload].view(torch.float32).reshape(-1, 1)
    if not torch.isfinite(scale).all().item() or (scale <= 0).any().item():
        raise ValueError("invalid quantization scale")
    target.copy_((q.float() * scale).reshape(-1).to(target.dtype))


class Int8Nixl(HiCacheNixl):
    """CPU encoding before NIXL writes, CPU decoding after NIXL reads."""

    def __init__(self, storage_config, factory_kwargs=None):
        extra = dict(storage_config.extra_config or {})
        # The controller consumes interface_v1; NIXL does not.
        for key in ("backend_name", "module_path", "class_name", "interface_v1"):
            extra.pop(key, None)
        if extra != {"use_direct_io": True, "l3_cleaner_enabled": False}:
            raise ValueError(f"unexpected INT8 prototype configuration: {extra}")
        super().__init__(dataclasses.replace(storage_config, extra_config=extra))
        if not self.needs_page_alignment or self.backend_selector.mem_type != "FILE":
            raise ValueError("prototype requires file storage with O_DIRECT")
        self._trace_path = os.environ.get("INT8_NIXL_TRACE", "/work/logs/e2-int8-transfers.jsonl")
        self._rank = storage_config.tp_rank
        LOG.warning("INT8 prototype active: CPU encode/decode, group=256, rank=%s", self._rank)

    def _record(self, fields):
        fields.update(rank=self._rank, time_unix=time.time(), pid=os.getpid())
        data = (json.dumps(fields, sort_keys=True) + "\n").encode()
        fd = os.open(self._trace_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            if os.write(fd, data) != len(data):
                raise OSError('short append to INT8 NIXL trace')
        finally:
            os.close(fd)

    def _batch_xfer(self, keys, key_strs, host_buffers, direction):
        result_len = len(key_strs) if direction == "READ" else len(keys)
        if not key_strs or len(key_strs) != len(host_buffers) or direction not in ("READ", "WRITE"):
            return [False] * result_len
        started = time.perf_counter()
        entry = {"direction": direction, "objects": len(key_strs), "raw_bytes": 0,
                 "encoded_bytes": 0, "kinds": {}, "codec_s": 0.0, "io_s": 0.0}
        try:
            scratch = []
            buffers = []
            components = []
            for key, (ptr, raw_bytes) in zip(key_strs, host_buffers):
                kind, code = component(key)
                _, _, encoded_bytes = layout(raw_bytes, code)
                buf = alloc_mmap((encoded_bytes,), torch.uint8)
                if buf.data_ptr() % ALIGN:
                    raise ValueError("scratch buffer is not O_DIRECT aligned")
                scratch.append(buf)
                buffers.append((buf.data_ptr(), encoded_bytes))
                components.append((kind, code, ptr, raw_bytes))
                entry["raw_bytes"] += raw_bytes
                entry["encoded_bytes"] += encoded_bytes
                stats = entry["kinds"].setdefault(kind, {"count": 0, "raw_bytes": 0, "encoded_bytes": 0})
                stats["count"] += 1
                stats["raw_bytes"] += raw_bytes
                stats["encoded_bytes"] += encoded_bytes
            if direction == "WRITE":
                start = time.perf_counter()
                for buf, (_, code, ptr, raw_bytes) in zip(scratch, components):
                    encode(_view_ptr(ptr, raw_bytes, DTYPES[code]), buf, code)
                entry["codec_s"] = time.perf_counter() - start
            registrations = [(ptr, size, 0, "") for ptr, size in buffers]
            with self.registry._registered(registrations, "DRAM") as reg:
                if reg is None:
                    raise RuntimeError("scratch buffer registration failed")
                start = time.perf_counter()
                result = super()._batch_xfer(keys, key_strs, buffers, direction)
                entry["io_s"] = time.perf_counter() - start
                if len(result) != result_len or not all(result):
                    raise RuntimeError("NIXL batch transfer failed")
            if direction == "READ":
                start = time.perf_counter()
                for buf, (_, code, ptr, raw_bytes) in zip(scratch, components):
                    decode(buf, _view_ptr(ptr, raw_bytes, DTYPES[code]), code)
                entry["codec_s"] = time.perf_counter() - start
            entry["success"] = True
            return [True] * result_len
        except Exception as exc:
            entry.update(success=False, error=repr(exc))
            LOG.exception("INT8 prototype transfer failed")
            return [False] * result_len
        finally:
            entry["total_s"] = time.perf_counter() - started
            try:
                self._record(entry)
            except Exception:
                LOG.exception("Could not record INT8 prototype transfer")
