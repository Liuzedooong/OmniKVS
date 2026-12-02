"""Synchronous pointer-based, format-compatible batched CPU INT8 codec.

Descriptor ownership belongs to the caller; every referenced buffer must remain
alive until a method returns. No torch dependency. Compile the adjacent C++ once
outside any timed experiment. ISA 0/auto, 1/avx2, 2/avx512 are selectable controls.
"""
from __future__ import annotations
import ctypes as C
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path

MAGIC=b"HICINT8\0"
VERSION=1
GROUP=256
ALIGN=4096
HEADER=struct.Struct("<8sIIIIQQQI")

@dataclass(frozen=True)
class Layout:
    raw_bytes: int
    dtype_code: int
    count: int
    payload_bytes: int
    encoded_bytes: int

def layout(raw_bytes: int,dtype_code: int) -> Layout:
    itemsize={1:2,2:4}.get(dtype_code)
    if itemsize is None or raw_bytes<=0 or raw_bytes%itemsize:
        raise ValueError((raw_bytes,dtype_code))
    n=raw_bytes//itemsize
    if n%GROUP: raise ValueError("element count must be a multiple of 256")
    payload=n+4*(n//GROUP)
    return Layout(raw_bytes,dtype_code,n,payload,((ALIGN+payload+ALIGN-1)//ALIGN)*ALIGN)

def component(key: str):
    for suffix,kind,dtype in (("_mamba_temporal","temporal",2),("_mamba_conv_0","conv",1),("_k","k",1),("_v","v",1)):
        if key.endswith(suffix): return kind,dtype
    raise ValueError(f"unsupported state key suffix: {key[-48:]}")

class _Job(C.Structure):
    _fields_=[("raw",C.c_uint64),("encoded",C.c_uint64),("count",C.c_uint64),("dtype",C.c_int32),("reserved",C.c_int32)]

class BatchCodec:
    def __init__(self,threads=8,isa="auto",library=None,math_variant=None):
        self.threads=int(threads)
        if self.threads<1: raise ValueError("threads must be positive")
        self.isa={"auto":0,"avx2":1,"avx512":2}[isa]
        self.math_variant=math_variant or os.getenv("REV2_CODEC_MATH","exact")
        if self.math_variant not in ("exact","reciprocal"):raise ValueError("math_variant must be exact or reciprocal")
        path=library or os.getenv("REV2_CODEC_LIB") or Path(__file__).with_name("build")/"librev2_codec.so"
        self.lib=C.CDLL(str(path))
        for name in ("rev2_encode","rev2_encode_reciprocal","rev2_decode"):
            f=getattr(self.lib,name);f.argtypes=[C.POINTER(_Job),C.c_int,C.c_int,C.c_int];f.restype=C.c_int
        self.lib.rev2_crc.argtypes=[C.POINTER(C.c_uint64),C.POINTER(C.c_uint64),C.POINTER(C.c_uint32),C.c_int,C.c_int]
        self.lib.rev2_crc.restype=C.c_int
        self.lib.rev2_copy.argtypes=[C.POINTER(C.c_uint64),C.POINTER(C.c_uint64),C.POINTER(C.c_uint64),C.c_int,C.c_int]
        self.lib.rev2_copy.restype=C.c_int
        self.lib.rev2_has_avx512.restype=C.c_int
        self.selected_isa="avx512" if self.isa==2 or (self.isa==0 and self.lib.rev2_has_avx512()) else "avx2"

    def _payload(self,items,encode):
        items=list(items)
        if not items:return {"kernel_s":0.0,"header_s":0.0,"crc_s":0.0}
        t0=time.perf_counter()
        jobs=(_Job*len(items))()
        for i,(first,second,raw_bytes,dtype) in enumerate(items):
            l=layout(raw_bytes,dtype)
            raw,encoded=(first,second) if encode else (second,first)
            jobs[i]=_Job(raw,encoded,l.count,dtype,0)
        encode_fn=self.lib.rev2_encode_reciprocal if self.math_variant=="reciprocal" else self.lib.rev2_encode
        rc=(encode_fn if encode else self.lib.rev2_decode)(jobs,len(jobs),self.threads,self.isa)
        if rc: raise RuntimeError(f"INT8 {'encode' if encode else 'decode'} rejected buffers/input: {rc}")
        return {"kernel_s":time.perf_counter()-t0,"header_s":0.0,"crc_s":0.0}

    def encode_payload_many(self,items):return self._payload(items,True)
    def decode_payload_many(self,items):return self._payload(items,False)

    def _crcs(self,items):
        n=len(items);ptrs=(C.c_uint64*n)();sizes=(C.c_uint64*n)();out=(C.c_uint32*n)()
        for i,(ptr,raw_bytes,dtype) in enumerate(items):
            l=layout(raw_bytes,dtype);ptrs[i]=ptr+ALIGN;sizes[i]=l.payload_bytes
        rc=self.lib.rev2_crc(ptrs,sizes,out,n,self.threads)
        if rc:raise RuntimeError(f"CRC rejected buffers: {rc}")
        return out

    def seal_many(self,items):
        items=list(items)
        if not items:return {"kernel_s":0.0,"header_s":0.0,"crc_s":0.0}
        t0=time.perf_counter();crcs=self._crcs(items);t1=time.perf_counter()
        for (ptr,raw_bytes,dtype),crc in zip(items,crcs):
            l=layout(raw_bytes,dtype)
            h=HEADER.pack(MAGIC,VERSION,GROUP,dtype,0,raw_bytes,l.count,l.payload_bytes,crc)
            C.memmove(ptr,h,len(h))
        return {"kernel_s":0.0,"crc_s":t1-t0,"header_s":time.perf_counter()-t1}

    def check_many(self,items):
        items=list(items)
        if not items:return {"kernel_s":0.0,"header_s":0.0,"crc_s":0.0}
        t0=time.perf_counter();expected=[]
        for ptr,raw_bytes,dtype in items:
            l=layout(raw_bytes,dtype);header=HEADER.unpack(C.string_at(ptr,HEADER.size))
            if header[:-1]!=(MAGIC,VERSION,GROUP,dtype,0,raw_bytes,l.count,l.payload_bytes):
                raise ValueError("INT8 frame header/layout mismatch")
            expected.append(header[-1])
        t1=time.perf_counter();got=self._crcs(items)
        if list(got)!=expected:raise ValueError("INT8 frame CRC mismatch")
        return {"kernel_s":0.0,"header_s":t1-t0,"crc_s":time.perf_counter()-t1}

    @staticmethod
    def _add(a,b):return {k:a[k]+b[k] for k in a}

    def encode_many(self,items):
        items=list(items)
        return self._add(self.encode_payload_many(items),self.seal_many([(dst,n,d) for _,dst,n,d in items]))

    def decode_many(self,items):
        items=list(items)
        checked=self.check_many([(src,n,d) for src,_,n,d in items])
        return self._add(checked,self.decode_payload_many(items))

    def copy_many(self,items):
        """items: (src_ptr,dst_ptr,nbytes). Returns wall seconds including descriptors."""
        items=list(items)
        if not items:return 0.0
        t0=time.perf_counter();n=len(items)
        a=(C.c_uint64*n)(*(x[0] for x in items));b=(C.c_uint64*n)(*(x[1] for x in items));s=(C.c_uint64*n)(*(x[2] for x in items))
        rc=self.lib.rev2_copy(a,b,s,n,self.threads)
        if rc:raise RuntimeError(f"copy rejected buffers: {rc}")
        return time.perf_counter()-t0
