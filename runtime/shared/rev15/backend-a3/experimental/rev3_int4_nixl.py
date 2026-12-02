"""Optimized CC experiment backend, preserving native NIXL I/O and cleaner.

Use a fresh SSD namespace for each raw/codec/component configuration. The codec
has the old HICINT8 format. This backend changes only batching, CRC parallelism,
fixed staging allocation, and persistent registration; it does not change the
quantizer, page cache policy, or omit integrity checks.
"""
import dataclasses
import json
import logging
import os
import threading
import time
from sglang.srt.mem_cache.storage.nixl.hicache_nixl import HiCacheNixl
from rev3_int4_cpu import BatchCodec4 as BatchCodec,component,layout
from rev3_int4_pool import RegisteredArenaPool
import e1_context_nixl as context
from rev2_endpoint_guard import install as install_endpoint_guard

LOG=logging.getLogger(__name__)

class Rev3Int4Nixl(HiCacheNixl):
    def __init__(self,storage_config,factory_kwargs=None):
        extra=dict(storage_config.extra_config or {})
        for k in ("backend_name","module_path","class_name","interface_v1"):extra.pop(k,None)
        if not extra.get("use_direct_io",False):raise ValueError("rev3 INT4 codec requires direct I/O")
        self._rev2_pool=None;self._rev2_fd=None;self._rev2_trace_lock=threading.Lock()
        self._rank=storage_config.tp_rank
        context.install()
        install_endpoint_guard()
        super().__init__(dataclasses.replace(storage_config,extra_config=extra))
        if self._l3_cleaner is not None:self._l3_cleaner.interval_sec=5.0
        if not self.needs_page_alignment or self.backend_selector.mem_type!="FILE":raise ValueError("rev3 INT4 codec requires NIXL FILE mode and O_DIRECT")
        selected=os.getenv("REV2_CODEC_COMPONENTS","k,v,temporal,conv")
        self._rev2_components=set(selected.split(",")) if selected else set()
        if not self._rev2_components<={"k","v","temporal","conv"}:raise ValueError("unknown component")
        self._rev2_codec=BatchCodec(threads=int(os.getenv("REV2_CODEC_THREADS","8")),isa=os.getenv("REV2_CODEC_ISA","auto"))
        def register(ptr,size):
            descs=self.agent.get_reg_descs([(ptr,size,0,"")],"DRAM")
            if descs is None:raise RuntimeError("NIXL could not describe codec arena")
            return self.agent.register_memory(descs)
        if self._rev2_components:
            self._rev2_pool=RegisteredArenaPool(arena_bytes=int(os.getenv("REV2_CODEC_ARENA_MIB","640"))*1024**2,
                pinned=False,register=register,unregister=self.agent.deregister_memory)
        path=os.getenv("REV2_CODEC_TRACE") or os.getenv("INT8_NIXL_TRACE")
        if path:self._rev2_fd=os.open(path,os.O_CREAT|os.O_APPEND|os.O_WRONLY,0o644)
        self._record({"event":"codec_setup","codec_family":"int4_group256","threads":self._rev2_codec.threads,"isa":self._rev2_codec.selected_isa,
            "math_variant":self._rev2_codec.math_variant,
            "crc":"zlib_parallel_ieee","components":sorted(self._rev2_components),
            "arena_allocated_bytes":self._rev2_pool.allocated_bytes if self._rev2_pool else 0,
            "arena_registered_bytes":self._rev2_pool.registered_bytes if self._rev2_pool else 0,
            "arena_registrations":self._rev2_pool.registrations if self._rev2_pool else 0,
            "arena_allocation_s":self._rev2_pool.allocation_s if self._rev2_pool else 0,
            "arena_registration_s":self._rev2_pool.registration_s if self._rev2_pool else 0,
            "arena_setup_s":self._rev2_pool.setup_s if self._rev2_pool else 0})

    def _record(self,record):
        if self._rev2_fd is not None:
            record.update(time_unix=time.time(),pid=os.getpid(),rank=self._rank)
            record.update(getattr(context._local,"operation",None) or {"rid":None,"attempt_id":None,"operation_id":None,"operation_start_monotonic_s":None})
            with self._rev2_trace_lock:os.write(self._rev2_fd,(json.dumps(record,separators=(",",":"))+"\n").encode())

    def _batch_xfer(self,keys,key_strs,host_buffers,direction):
        begin=time.perf_counter();start_ns=time.monotonic_ns();lease=None
        result_len=len(key_strs) if direction=="READ" else len(keys)
        if not key_strs or direction not in ("READ","WRITE"):return [False]*result_len
        record={"event":"xfer","codec_family":"int4_group256","direction":direction,"objects":len(host_buffers),"codec_s":0.,"kernel_s":0.,
                "header_s":0.,"crc_s":0.,"io_s":0.,"pool_wait_s":0.,"staging_buffer_allocations":0,"staging_dram_registrations":0,
                "math_variant":self._rev2_codec.math_variant}
        counts={};record["kinds"]=counts;record["raw_bytes"]=0;record["encoded_bytes"]=0
        try:
            if len(key_strs)!=len(host_buffers):raise ValueError("keys/buffers length mismatch")
            selected=[];selected_shapes=[]
            for i,(key,(ptr,nbytes)) in enumerate(zip(key_strs,host_buffers)):
                kind,dtype=component(key);encoded=layout(nbytes,dtype).encoded_bytes if kind in self._rev2_components else nbytes
                info=counts.setdefault(kind,{"count":0,"raw_bytes":0,"encoded_bytes":0})
                info["count"]+=1;info["raw_bytes"]+=nbytes;info["encoded_bytes"]+=encoded
                record["raw_bytes"]+=nbytes;record["encoded_bytes"]+=encoded
                if kind in self._rev2_components:selected.append((i,ptr,nbytes,dtype));selected_shapes.append((nbytes,dtype))
            io_buffers=list(host_buffers);jobs=[]
            if selected:
                lease=self._rev2_pool.acquire(direction,selected_shapes);record["pool_wait_s"]=lease.wait_s
                for (i,raw,nbytes,dtype),(enc,encoded_bytes) in zip(selected,lease.specs):
                    io_buffers[i]=(enc,encoded_bytes)
                    jobs.append((raw,enc,nbytes,dtype) if direction=="WRITE" else (enc,raw,nbytes,dtype))
            if direction=="WRITE" and jobs:
                timing=self._rev2_codec.encode_many(jobs)
                record.update(timing);record["codec_s"]=sum(timing.values())
            t0=time.perf_counter()
            record["io_start_monotonic_ns"]=time.monotonic_ns()
            result=super()._batch_xfer(keys,key_strs,io_buffers,direction)
            record["io_end_monotonic_ns"]=time.monotonic_ns()
            record["io_s"]=time.perf_counter()-t0
            if len(result)!=result_len or not all(result):raise RuntimeError("NIXL batch incomplete")
            if direction=="READ" and jobs:
                timing=self._rev2_codec.decode_many(jobs)
                record.update(timing);record["codec_s"]=sum(timing.values())
            record["success"]=True
            return result
        except Exception as exc:
            record["success"]=False;record["error"]=f"{type(exc).__name__}: {exc}"
            LOG.exception("rev3 INT4 CC batch failed")
            return [False]*result_len
        finally:
            if lease is not None:lease.release()
            record["total_s"]=time.perf_counter()-begin
            record["other_s"]=record["total_s"]-record["codec_s"]-record["io_s"]-record["pool_wait_s"]
            record["start_monotonic_ns"]=start_ns;record["end_monotonic_ns"]=time.monotonic_ns()
            try:self._record(record)
            except Exception:LOG.exception("could not append rev3 INT4 trace")
            if os.getenv("E1_CONTEXT_NIXL_TRACE"):
                context._append({"event":"nixl_batch","time_unix":time.time(),"pid":os.getpid(),"rank":self._rank,
                    "direction":direction,"components":{k:{"count":v["count"],"bytes":v["raw_bytes"],"encoded_bytes":v["encoded_bytes"]} for k,v in counts.items()},
                    "success":record.get("success",False),"start_monotonic_ns":start_ns,"end_monotonic_ns":record["end_monotonic_ns"],
                    "batch_elapsed_s":record["total_s"],"scope":"CC complete synchronous batch, including codec, staging wait and native I/O; overlapping request/rank spans are not additive",
                    **(getattr(context._local,"operation",None) or {"rid":None,"attempt_id":None,"operation_id":None,"operation_start_monotonic_s":None})})

    def close(self):
        if getattr(self,"_rev2_pool",None) is not None:
            self._rev2_pool.close();self._rev2_pool=None
        if getattr(self,"_rev2_fd",None) is not None:
            os.close(self._rev2_fd);self._rev2_fd=None
        super().close()
