"""Rev8 async, bounded and correctly acknowledged L2 Host INT4 backup pipeline.

Opt-in only via REV8_ASYNC_HOST=1 in dedicated SGLang workers.
Persistent format: unchanged rev3 HICINT4 group256 for BF16 KV and FP32
recurrent, full-fidelity raw BF16 conv state.

Correct pipeline:
  GPU producer event
    -> CUDA D2H stream gather/encode (depending on codec location)
    -> async copy into pinned CPU staging (no .cpu() or host sync)
    -> CUDA D2H-ready event
    -> bounded CPU worker waits for D2H event then encodes/CRC/seals
    -> final per-batch HOST-READY event -> HiCache write ACK publication

Host cache pages may not become readable or evictable before all their CPU
compression futures complete. The physical GPU state remains retained by
HiCache's existing write-through locks until HOST-READY ack. Future failures
fail closed, never silently acknowledge invalid Host frames.

Both CC/CG and GG are async on the D2H/write path; CC H2D still uses CPU
decode and CG/GG H2D uses GPU decode, which is a required data dependency.
The download stream and worker are single-purpose per rank. A bounded pinned
staging budget (default 1.5 GiB, under the 2GiB rank reserve) prevents
unbounded scheduler-visible memory use. Backpressure wait is measured, not
hidden; no claim of zero blocking under oversubscription.

One note: ordinary HiCache per-layer H2D restoration has synchronous CUDA
events in rev4; this is not altered in this backup-specific experiment.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, Future
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import atexit
import ctypes
import os
import threading
import time
from typing import Callable

import torch

import rev5_live_host as v5
from rev3_host_compressed_pool import trace, _cpu_ids
from rev4_host_int4_paths import gpu4

CAPACITY = int(os.getenv("REV8_PINNED_BUDGET_MB","1536")) * 1024**2
if CAPACITY<=0 or CAPACITY>2*1024**3:
    raise RuntimeError("Rev8 staging budget outside (0,2GiB]")
WORKERS=int(os.getenv("REV8_CPU_WORKERS","1"))
if WORKERS!=1:
    raise RuntimeError("use one ordered native-OpenMP CPU worker per rank in rev8")


@dataclass
class _Pinned:
    arena: "PinnedArena"
    tensor: torch.Tensor
    bytes: int
    key: tuple
    released: bool=False

    def free(self):
        if self.released:
            raise RuntimeError("double free of pinned staging buffer")
        self.released=True
        self.arena.put(self)


class PinnedArena:
    """Reusable, capacity-bounded pinned CPU stage memory.

    The scheduler can wait briefly for pool capacity under genuine overload,
    which is recorded as measured backpressure. Retained allocations live
    inside a 1.5GiB cap and are reused, never leaked per request.
    """
    def __init__(self,limit=CAPACITY):
        self.limit=limit
        self.condition=threading.Condition()
        self.available=defaultdict(list)
        self.total=0
        self.in_use=0
        self.peak=0
        self.backpressure_s=0.
        self.wait_count=0

    def get(self,shape,dtype):
        shape=tuple(map(int,shape))
        dtype=torch.empty((),dtype=dtype).dtype
        count=1
        for dim in shape:
            count*=dim
        nbytes=count*torch.empty((),dtype=dtype).element_size()
        if nbytes>self.limit:
            raise RuntimeError(f"one pinned stage {nbytes} exceeds limit {self.limit}")
        key=(shape,str(dtype))
        start=time.perf_counter()
        with self.condition:
            while True:
                if self.in_use+nbytes<=self.limit:
                    cache=self.available[key]
                    if cache:
                        tensor=cache.pop()
                        break
                    # If a distinct shape does not fit existing retained
                    # allocations, discard idle stages before new cudaHostAlloc.
                    while self.total+nbytes>self.limit:
                        victim_key=next((k for k,v in self.available.items() if v),None)
                        if victim_key is None:break
                        old=self.available[victim_key].pop()
                        self.total-=old.numel()*old.element_size()
                        del old
                    if self.total+nbytes<=self.limit:
                        tensor=torch.empty(shape,dtype=dtype,device="cpu",pin_memory=True)
                        self.total+=nbytes
                        break
                self.wait_count+=1
                self.condition.wait(timeout=.025)
            self.in_use+=nbytes
            self.peak=max(self.peak,self.in_use)
            elapsed=time.perf_counter()-start
            self.backpressure_s+=elapsed
        if elapsed>.030:
            trace(event="rev8_staging_backpressure",wait_s=elapsed,
                  in_use_bytes=self.in_use,limit_bytes=self.limit)
        return _Pinned(self,tensor,nbytes,key)

    def put(self,lease):
        with self.condition:
            self.available[lease.key].append(lease.tensor)
            self.in_use-=lease.bytes
            if self.in_use<0:
                raise RuntimeError("pinned staging use count underflow")
            self.condition.notify_all()

    def report(self):
        with self.condition:
            return {
                "capacity_bytes":self.limit,
                "pinned_retained_bytes":self.total,
                "pinned_in_use_bytes":self.in_use,
                "peak_pinned_in_use_bytes":self.peak,
                "staging_wait_events":self.wait_count,
                "cumulative_scheduler_staging_wait_s":self.backpressure_s,
            }


class AsyncHostPipeline:
    def __init__(self):
        self.arena=PinnedArena()
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix="rev8-host-int4")
        self.outstanding=set()
        self.lock=threading.Lock()
        self.counts=defaultdict(int)
        self.errors=[]
        atexit.register(self.shutdown)

    def enqueue(self,pool,direction,mode,cuda_event,stage_leases,keep_gpu,work_fn,kwargs):
        submitted=time.perf_counter()
        # CPU worker may wait for a transfer on the CUDA copy stream while the
        # main scheduler keeps issuing subsequent model batches.
        def operation():
            ready_at=None
            started_cpu=None
            error=None
            try:
                cuda_event.synchronize()
                ready_at=time.perf_counter()
                started_cpu=ready_at
                work_fn()
            except BaseException as e:
                error=e
                with self.lock:
                    self.errors.append((pool,mode,repr(e)))
                raise
            finally:
                done=time.perf_counter()
                for lease in stage_leases:
                    lease.free()
                # keep_gpu is captured until GPU D2H completed; references
                # live through this function, preventing CUDA source reuse.
                _=keep_gpu
                trace(event="rev8_async_stage_complete",
                      pool=pool,direction=direction,mode=mode,
                      cpu_codec_s=(done-started_cpu) if started_cpu else None,
                      gpu_to_cpu_event_wait_s=(ready_at-submitted) if ready_at else None,
                      end_to_end_from_submit_s=done-submitted,
                      successful=error is None,stage_bytes=sum(x.bytes for x in stage_leases),
                      **kwargs)
        future=self.executor.submit(operation)
        with self.lock:
            self.outstanding.add(future)
            self.counts[(pool,mode,direction)]+=1
        future.add_done_callback(self._done)
        return future

    def _done(self,future):
        with self.lock:
            self.outstanding.discard(future)

    def shutdown(self):
        self.executor.shutdown(wait=True,cancel_futures=False)
        trace(event="rev8_pipeline_shutdown",pending=len(self.outstanding),
              staging=self.arena.report(),errors=list(self.errors)[-5:])


_PIPELINE=None
_PIPELINE_LOCK=threading.Lock()
_LOCAL=threading.local()


def pipeline():
    global _PIPELINE
    if _PIPELINE is None:
        with _PIPELINE_LOCK:
            if _PIPELINE is None:
                _PIPELINE=AsyncHostPipeline()
                trace(event="rev8_pipeline_installed",capacity_bytes=CAPACITY,
                      workers=WORKERS)
    return _PIPELINE


class FinalHostReadyEvent:
    """HiCache-compatible query/synchronize completion for async Host writes.

    The original CUDA finish event protects producer memory and transfer stream
    lifetime. Futures additionally protect the persistent compressed Host
    frames. Cache nodes stay write-through-pending until BOTH are complete.
    """
    def __init__(self,cuda_event,futures):
        self.cuda_event=cuda_event
        self.futures=tuple(futures)

    def query(self):
        if not self.cuda_event.query():
            return False
        for f in self.futures:
            if not f.done():return False
            f.result() # propagate any failure, never publish bad cache.
        return True

    def synchronize(self):
        self.cuda_event.synchronize()
        for f in self.futures:
            f.result()

    def elapsed_time(self,other):
        raise RuntimeError("Rev8 composite Host ack cannot use CUDA elapsed_time")


def _submit_async(self,transfers):
    """Wrap only D2H submissions; preserve native HiCache ACK lifetime."""
    from sglang.srt.mem_cache.l2_transfer import TransferCompletion
    pending=getattr(_LOCAL,"futures",None)
    if pending is not None:
        raise RuntimeError("nested L2 device_to_host submission")
    _LOCAL.futures=[]
    started=time.perf_counter()
    try:
        completion=_ORIGINAL_SUBMIT(self,transfers)
        staged=tuple(_LOCAL.futures)
    finally:
        _LOCAL.futures=None
    # On current native Host pools, these are submitted before cpu async
    # encode. Returning the composite ACK cannot expose unencoded Host pages.
    trace(event="rev8_l2_enqueue_complete",
          cuda_stage_enqueue_s=time.perf_counter()-started,
          pending_cpu_futures=len(staged),
          staging=pipeline().arena.report())
    return TransferCompletion(completion.start_event,
                              FinalHostReadyEvent(completion.finish_event,staged),
                              False)


def _pending(future):
    active=getattr(_LOCAL,"futures",None)
    if active is None:
        # Direct unit/smoke calls outside the HiCache transfer engine must
        # synchronously verify host data, preserving the public method contract.
        future.result()
    else:
        active.append(future)


def _cpu_stage(src,leases,keep_gpu,arena):
    if not src.is_cuda:raise ValueError("D2H src must be on GPU")
    lease=arena.get(src.shape,src.dtype)
    lease.tensor.copy_(src,non_blocking=True)
    leases.append(lease)
    keep_gpu.append(src)
    return lease.tensor


def _copy_or_encode(pool,mode,jobs):
    """CPU work occurs after all staged D2H CUDA copies are complete."""
    if not jobs:return
    if mode=="GG":
        seals=[]
        for stage,dest,nbytes,dtype in jobs:
            dest.copy_(stage)
            seals.append((dest.data_ptr(),nbytes,dtype))
        pool.codec.seal_many(seals)
    else:
        cpu_jobs=[
            (stage.data_ptr(),dest.data_ptr(),nbytes,dtype)
            for stage,dest,nbytes,dtype in jobs
        ]
        pool.codec.encode_many(cpu_jobs)


def _event():
    e=torch.cuda.Event(blocking=False)
    e.record(torch.cuda.current_stream())
    return e


def _stage_kv(self,device_pool,host_indices,device_indices,io_backend):
    if io_backend!="direct":raise RuntimeError("rev8 requires native HiCache direct D2H")
    mode=self.exec_mode
    started=time.perf_counter()
    host=_cpu_ids(host_indices)
    if not host:return
    dev=device_indices.to(device_pool.device,dtype=torch.long)
    if len(host)!=len(dev) or len(host)%self.page_size:
        raise ValueError("Rev8 KV page IDs differ")
    arena=pipeline().arena
    total_pages=len(host)//self.page_size
    # 8 pages × K+V × 4MiB/page is only 64MiB staging per chunk
    # per rank; this is also the original CPU codec batching granularity.
    stage_chunk=8
    for first in range(0,total_pages,stage_chunk):
        n=min(stage_chunk,total_pages-first)
        offset=first*self.page_size
        ids=dev[offset:offset+n*self.page_size]
        pages=[h//self.page_size for h in host[offset:offset+n*self.page_size:self.page_size]]
        leases=[];keep_gpu=[];jobs=[]
        for kind,buffers in (("k",device_pool.k_buffer),("v",device_pool.v_buffer)):
            raw=torch.stack([x.index_select(0,ids) for x in buffers],dim=0)
            raw=(raw.reshape(self.layer_num,n,self.page_size,self.head_num,self.head_dim)
                 .permute(1,0,2,3,4).contiguous().reshape(n,-1))
            if mode=="GG":
                src=torch.empty((n,self._frame_bytes),dtype=torch.uint8,device=device_pool.device)
                gpu4.encode_batch(raw,src)
                keep_gpu.append(raw)
            else:src=raw
            stage=_cpu_stage(src,leases,keep_gpu,arena)
            target=self.k_buffer if kind=="k" else self.v_buffer
            jobs.extend((stage[i],target[page],self._page_raw_bytes,1)
                        for i,page in enumerate(pages))
        event=_event()
        # Capture all per-job tensors in defaults. The worker will use them
        # only after CUDA event completion. No _compressed_lock across
        # CPU codec: each Host slot belongs to the pending native HiCache node.
        def complete(batch=tuple(jobs),kind=mode):
            _copy_or_encode(self,kind,batch)
        ticket=pipeline().enqueue("kv","D2H",mode,event,leases,keep_gpu,complete,
            {"pages":n,"raw_bytes":2*n*self._page_raw_bytes,
             "compressed_bytes":2*n*self._frame_bytes})
        _pending(ticket)
    trace(event="rev8_codec_stage_enqueued",pool="kv",mode=mode,
          pages=total_pages,stage_enqueue_s=time.perf_counter()-started)


def _stage_mamba(self,device_pool,host_indices,device_indices,io_backend="direct"):
    if io_backend!="direct":raise RuntimeError("rev8 Mamba direct only")
    mode=self.exec_mode
    started=time.perf_counter()
    host=_cpu_ids(host_indices)
    if not host:return
    dev=device_indices.to(device_pool.device,dtype=torch.long)
    if len(host)!=len(dev):
        raise ValueError("Rev8 Mamba slot IDs differ")
    arena=pipeline().arena
    # 4 × 75MiB temporal (~288 MiB) plus conv staging per chunk.
    for start in range(0,len(host),4):
        slots=host[start:start+4]
        ids=dev[start:start+4]
        n=len(slots)
        leases=[];keep_gpu=[]
        raw=torch.stack([
            layer.index_select(0,ids)
            for layer in device_pool.mamba_cache.temporal
        ],dim=1).contiguous().reshape(n,-1)
        if mode=="GG":
            src=torch.empty((n,self._frame_temporal_bytes),
                            dtype=torch.uint8,device=device_pool.device)
            gpu4.encode_batch(raw,src)
            keep_gpu.append(raw)
        else:src=raw
        staged=_cpu_stage(src,leases,keep_gpu,arena)
        jobs=[(staged[i],self.temporal_buffer[slot],
               self._raw_temporal_bytes,2) for i,slot in enumerate(slots)]
        conv_jobs=[]
        for ci,layers in enumerate(device_pool.mamba_cache.conv):
            src=torch.stack([layer.index_select(0,ids) for layer in layers],dim=1)
            src=src.contiguous().reshape(n,-1)
            stage=_cpu_stage(src,leases,keep_gpu,arena)
            conv_jobs.append((ci,stage,tuple(slots)))
        event=_event()
        def complete(rows=tuple(jobs),others=tuple(conv_jobs),kind=mode):
            _copy_or_encode(self,kind,rows)
            for ci,stage,host_slots in others:
                buffer=self.conv_buffer[ci]
                for i,slot in enumerate(host_slots):
                    buffer[slot].copy_(stage[i].reshape(buffer[slot].shape))
        future=pipeline().enqueue("mamba","D2H",mode,event,leases,keep_gpu,complete,
            {"slots":n,"raw_bytes":n*self._raw_temporal_bytes,
             "compressed_bytes":n*self._frame_temporal_bytes})
        _pending(future)
    trace(event="rev8_codec_stage_enqueued",pool="mamba",mode=mode,
          slots=len(host),stage_enqueue_s=time.perf_counter()-started)


class AsyncLiveMHAHost(v5.LiveMHAHost):
    def backup_from_device_all_layer(self,*args,**kwargs):
        return self._execute("kv","D2H",_stage_kv,*args,**kwargs)


class AsyncLiveMambaHost(v5.LiveMambaHost):
    def backup_from_device_all_layer(self,*args,**kwargs):
        return self._execute("mamba","D2H",_stage_mamba,*args,**kwargs)


_ORIGINAL_SUBMIT=None


def install():
    if os.getenv("REV8_ASYNC_HOST")!="1":
        raise RuntimeError("explicit REV8_ASYNC_HOST=1 required")
    v5.get_control()
    import rev4_host_int4_paths as base
    from sglang.srt.mem_cache.l2_transfer import L2TransferEngine
    global _ORIGINAL_SUBMIT
    if _ORIGINAL_SUBMIT is not None:
        return
    _ORIGINAL_SUBMIT=L2TransferEngine.submit_device_to_host
    L2TransferEngine.submit_device_to_host=_submit_async
    # Retain rev5 mode-hotpatch, but replace all backed-up Host pool classes
    # before the model allocates its physical Host buffers.
    base.OptimizedMHAHost=AsyncLiveMHAHost
    base.OptimizedMambaHost=AsyncLiveMambaHost
    base.patch_sglang_host_pools()
    pipeline()
    trace(event="rev8_async_host_installed",pinned_budget=CAPACITY,
          cpu_workers=WORKERS,sitecustomize=__file__)
