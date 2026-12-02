"""Partial-layer decoder for Rev3 HICINT4 frames.

The frame remains byte-compatible with Rev3. CRC is checked once per frame
when a restore session is created; range decode then expands only complete
256-value quantization groups belonging to the requested layer.
"""
from __future__ import annotations
import ctypes
import os
from pathlib import Path
from typing import Iterable


class _Job4(ctypes.Structure):
    _fields_ = [
        ("raw", ctypes.c_void_p),
        ("encoded", ctypes.c_void_p),
        ("count", ctypes.c_uint64),
        ("dtype", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class RangeDecoder:
    def __init__(self, codec, library: str | None = None, threads: int | None = None):
        self.codec = codec
        path = Path(library or os.getenv(
            "REV9_RANGE_CODEC_LIB",
            str(Path(__file__).with_name("rev3_build") / "librev9_int4_range.so"),
        ))
        if not path.is_file():
            raise FileNotFoundError(f"Rev9 range decoder library missing: {path}")
        self.lib = ctypes.CDLL(str(path))
        self.lib.rev9_decode_int4_range.argtypes = [
            ctypes.POINTER(_Job4), ctypes.c_int, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_int,
        ]
        self.lib.rev9_decode_int4_range.restype = ctypes.c_int
        self.threads = max(1, int(threads or os.getenv("REV3_HOST_CPU_THREADS", "8")))

    @staticmethod
    def _element_size(dtype_code: int) -> int:
        if dtype_code == 1:
            return 2
        if dtype_code == 2:
            return 4
        raise ValueError(f"unsupported Rev3 dtype code: {dtype_code}")

    def check_many(self, items: Iterable[tuple[int, int, int]]) -> None:
        items = list(items)
        self.codec.check_many(items)

    def decode_range_many(
        self,
        items: Iterable[tuple[int, int, int, int]],
        start_element: int,
        element_count: int,
        *,
        checked: bool = False,
    ) -> None:
        """Decode [start_element, start_element+element_count) per frame.

        Each item is (encoded_ptr, output_ptr, full_raw_bytes, dtype_code).
        Both range endpoints must align to the 256-value quantization group.
        """
        items = list(items)
        if not items:
            return
        if start_element < 0 or element_count <= 0:
            raise ValueError("invalid Rev9 decode range")
        if start_element % 256 or element_count % 256:
            raise ValueError("Rev9 decode range must align to group256")
        jobs = (_Job4 * len(items))()
        check_items = []
        for i, (encoded_ptr, output_ptr, raw_bytes, dtype_code) in enumerate(items):
            elem_size = self._element_size(dtype_code)
            if raw_bytes % elem_size:
                raise ValueError("raw bytes not aligned to dtype")
            total_elements = raw_bytes // elem_size
            if start_element + element_count > total_elements:
                raise ValueError("Rev9 decode range exceeds frame")
            jobs[i] = _Job4(
                ctypes.c_void_p(int(output_ptr)),
                ctypes.c_void_p(int(encoded_ptr)),
                ctypes.c_uint64(total_elements),
                ctypes.c_uint32(dtype_code),
                ctypes.c_uint32(0),
            )
            check_items.append((int(encoded_ptr), int(raw_bytes), int(dtype_code)))
        if not checked:
            self.codec.check_many(check_items)
        rc = self.lib.rev9_decode_int4_range(
            jobs, len(items), int(start_element), int(element_count), self.threads
        )
        if rc != 0:
            raise RuntimeError(f"Rev9 INT4 range decoder failed: rc={rc}")
