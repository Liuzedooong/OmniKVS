"""Group256 INT4 frame format and batched CPU codec for real HiCache/NIXL I/O.

Signed symmetric [-7,7], two quantized elements per byte and FP32 scales.
Header/CRC reject wrong family, object shape, version or corrupt SSD pages.
The existing rev2 CRC/COPY library is reused unchanged; INT4 kernel has its
own separate C++ source and dynamic library. Nothing modifies INT8 baselines.
"""
from __future__ import annotations
import ctypes as C
from dataclasses import dataclass
import os
from pathlib import Path
import struct
import time

MAGIC=b"HICINT4\0"
VERSION=1
GROUP=256
ALIGN=4096
HEADER=struct.Struct("<8sIIIIQQQI")

@dataclass(frozen=True)
class Layout:
    raw_bytes:int
    dtype_code:int
    count:int
    payload_bytes:int
    encoded_bytes:int

def layout(raw_bytes:int,dtype_code:int)->Layout:
    size={1:2,2:4}.get(dtype_code)
    if size is None or raw_bytes<=0 or raw_bytes%size:
        raise ValueError((raw_bytes,dtype_code))
    n=raw_bytes//size
    if n%GROUP:raise ValueError("int4 element count must be multiple of 256")
    payload=n//2+4*(n//GROUP)
    frame=((ALIGN+payload+ALIGN-1)//ALIGN)*ALIGN
    return Layout(raw_bytes,dtype_code,n,payload,frame)

def component(key:str):
    from rev2_codec_cpu import component as parse
    return parse(key)

class _Job(C.Structure):
    _fields_=[("raw",C.c_uint64),("encoded",C.c_uint64),
              ("count",C.c_uint64),("dtype",C.c_int32),("reserved",C.c_int32)]

class BatchCodec4:
    def __init__(self,threads=8,isa="auto",library=None,math_variant=None):
        self.threads=int(threads)
        if not 1<=self.threads<=64:raise ValueError("threads outside 1..64")
        self.math_variant="int4_nearbyint"
        self.selected_isa="native_openmp"
        self.library_path=Path(library or os.getenv("REV3_INT4_CODEC_LIB") or
                               Path(__file__).with_name("rev3_build")/"librev3_int4.so")
        self.lib=C.CDLL(str(self.library_path))
        for name in ("rev3_encode_int4","rev3_decode_int4"):
            f=getattr(self.lib,name)
            f.argtypes=[C.POINTER(_Job),C.c_int,C.c_int]
            f.restype=C.c_int
        crc_path=Path(__file__).with_name("build")/"librev2_codec.so"
        self.crc_lib=C.CDLL(str(crc_path))
        self.crc_lib.rev2_crc.argtypes=[
            C.POINTER(C.c_uint64),C.POINTER(C.c_uint64),
            C.POINTER(C.c_uint32),C.c_int,C.c_int]
        self.crc_lib.rev2_crc.restype=C.c_int

    def _payload(self,items,encode):
        jobs=list(items)
        if not jobs:return {"kernel_s":0.0,"header_s":0.0,"crc_s":0.0}
        arr=(_Job*len(jobs))()
        for idx,(first,second,nbytes,dtype) in enumerate(jobs):
            s=layout(nbytes,dtype)
            raw,frame=(first,second) if encode else (second,first)
            arr[idx]=_Job(raw,frame,s.count,dtype,0)
        t0=time.perf_counter()
        fn=self.lib.rev3_encode_int4 if encode else self.lib.rev3_decode_int4
        rc=fn(arr,len(arr),self.threads)
        if rc:raise RuntimeError(f"INT4 payload codec returned {rc}")
        return {"kernel_s":time.perf_counter()-t0,"header_s":0.0,"crc_s":0.0}

    def _crcs(self,items):
        jobs=list(items);n=len(jobs)
        ptrs=(C.c_uint64*n)()
        sizes=(C.c_uint64*n)()
        crc=(C.c_uint32*n)()
        for i,(ptr,nbytes,dtype) in enumerate(jobs):
            s=layout(nbytes,dtype)
            ptrs[i]=ptr+ALIGN
            sizes[i]=s.payload_bytes
        rc=self.crc_lib.rev2_crc(ptrs,sizes,crc,n,self.threads)
        if rc:raise RuntimeError(f"INT4 CRC refused jobs {rc}")
        return list(crc)

    def seal_many(self,items):
        rows=list(items)
        if not rows:return {"kernel_s":0.0,"header_s":0.0,"crc_s":0.0}
        start=time.perf_counter()
        crcs=self._crcs(rows)
        t1=time.perf_counter()
        for (ptr,nbytes,dtype),crc in zip(rows,crcs):
            s=layout(nbytes,dtype)
            frame=HEADER.pack(MAGIC,VERSION,GROUP,dtype,0,
                              nbytes,s.count,s.payload_bytes,crc)
            C.memmove(ptr,frame,len(frame))
        return {"kernel_s":0.0,"header_s":time.perf_counter()-t1,
                "crc_s":t1-start}

    def check_many(self,items):
        rows=list(items)
        if not rows:return {"kernel_s":0.0,"header_s":0.0,"crc_s":0.0}
        start=time.perf_counter()
        expected=[]
        for ptr,nbytes,dtype in rows:
            s=layout(nbytes,dtype)
            head=HEADER.unpack(C.string_at(ptr,HEADER.size))
            if head[:-1]!=(MAGIC,VERSION,GROUP,dtype,0,nbytes,s.count,s.payload_bytes):
                raise ValueError("INT4 frame header/version/layout mismatch")
            expected.append(head[-1])
        t1=time.perf_counter()
        actual=self._crcs(rows)
        if actual!=expected:raise ValueError("INT4 frame CRC mismatch")
        return {"kernel_s":0.0,"header_s":t1-start,"crc_s":time.perf_counter()-t1}

    @staticmethod
    def _add(a,b):
        return {k:a[k]+b[k] for k in a}

    def encode_many(self,items):
        rows=list(items)
        a=self._payload(rows,True)
        b=self.seal_many([(dst,nbytes,dtype) for _,dst,nbytes,dtype in rows])
        return self._add(a,b)

    def decode_many(self,items):
        rows=list(items)
        a=self.check_many([(src,nbytes,dtype) for src,_,nbytes,dtype in rows])
        b=self._payload(rows,False)
        return self._add(a,b)
