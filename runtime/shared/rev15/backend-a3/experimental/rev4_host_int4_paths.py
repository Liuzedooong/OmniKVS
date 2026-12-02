"""E2-B Host INT4 execution-location variants: CC optimized, CG, GG.

The persistent Host frame layout is exactly rev3 HICINT4 group256:
K/V BF16 and recurrent FP32 are physically compressed in host DRAM, conv
remains raw. No shared SGLang installation modification. This module changes
only the execution path in dedicated, opt-in worker processes.

CC: GPU raw -> CPU -> CPU encode, CPU decode ONCE -> GPU raw.
CG: GPU raw -> CPU -> CPU encode, compressed Host -> GPU -> Triton decode.
GG: GPU Triton encode -> compressed D2H to Host, compressed Host -> GPU
    -> Triton decode.

Unlike the old prototype, the first L2 load callback for a transfer restores
all layers; following per-layer callbacks for that same transfer skip work.
Bounded chunks limit temporary raw and compressed staging. All paths log
actual H2D/D2H bytes and CUDA/staging latency, and synchronize GPU writes
before the callback returns to avoid cross-stream hazards.

SSD RawNIXL passes through the same compressed Host frame bytes.
"""
from __future__ import annotations

import os
import time
import threading

import torch

from rev3_host_compressed_pool import (
    CompressedMHAHost, CompressedMambaHost, trace,
    _cpu_ids,
)
from rev3_int4_cpu import layout as layout4
import rev3_int4_gpu as gpu4


def _mode():
    value=os.getenv("REV4_HOST_VARIANT","").upper()
    if value not in ("CC","CG","GG"):
        raise ValueError("REV4_HOST_VARIANT must be CC, CG or GG")
    return value


def _block_key(host_indices,device_indices):
    # This is deliberately the full index identity, not a hash:
    # no false cache hit even if two independent requests have same length.
    return (tuple(_cpu_ids(host_indices)),tuple(_cpu_ids(device_indices)))


def _skip_or_start(pool,key,layer,all_layers):
    prev=getattr(pool,"_last_restored_batch",None)
    if prev is not None and prev["key"]==key and layer in prev["left"]:
        prev["left"].remove(layer)
        if not prev["left"]:
            pool._last_restored_batch=None
        return True
    pool._last_restored_batch={"key":key,"left":set(all_layers)-{layer}}
    if not pool._last_restored_batch["left"]:
        pool._last_restored_batch=None
    return False


def _gpu_frames_from_cpu(rows,device):
    # Source Host pool is pinned; torch.stack produces compact, temporary
    # contiguous frames, not an uncompressed Host replica.
    cpu=torch.stack(rows,dim=0).contiguous()
    gpu=cpu.to(device,non_blocking=False)
    return gpu, cpu.numel()


def _cpu_frame_write(pool, dest, raw_src, dtype_code):
    sizes=raw_src.element_size()*raw_src.numel()
    return pool.codec.encode_many([(raw_src.data_ptr(),dest.data_ptr(),sizes,dtype_code)])


def _copy_gpu_encoded_to_host(pool,dest_rows,encoded_gpu,raw_bytes,dtype_code):
    data=encoded_gpu.to("cpu",non_blocking=False)
    payload=[]
    for dst,src in zip(dest_rows,data):
        dst.copy_(src)
        payload.append((dst.data_ptr(),raw_bytes,dtype_code))
    # Header + CRC are CPU metadata; no raw payload moves to Host in GG.
    return pool.codec.seal_many(payload)


class OptimizedMHAHost(CompressedMHAHost):
    def __init__(self,*args,**kwargs):
        self.exec_mode=_mode()
        super().__init__(*args,**kwargs)
        self._last_restored_batch=None
        self._restore_lock=threading.RLock()
        trace(event="host_execution_setup",pool="kv",path=self.exec_mode,
              all_layers_restore=True,persistent_frame_bytes=self._frame_bytes)

    def backup_from_device_all_layer(self,device_pool,host_indices,device_indices,io_backend):
        if io_backend!="direct":
            raise NotImplementedError("optimized Host requires direct")
        if self.exec_mode!="GG":
            t=time.perf_counter()
            super().backup_from_device_all_layer(device_pool,host_indices,device_indices,io_backend)
            trace(event="rev4_l2",pool="kv",path=self.exec_mode,direction="D2H",
                  method="CPU_encode",elapsed_s=time.perf_counter()-t)
            return
        t=time.perf_counter()
        host_ids=_cpu_ids(host_indices)
        device_ids=device_indices.to(device_pool.device,dtype=torch.long)
        if len(host_ids)!=len(device_ids) or len(host_ids)%self.page_size:
            raise ValueError("Host/Device indices malformed")
        total_raw=0;total_encoded=0;total_kernel=0.0
        with self._compressed_lock:
            for offset in range(0,len(host_ids),self.page_size*8):
                chunk=min(len(host_ids)-offset,8*self.page_size)
                host_pages=[x//self.page_size for x in host_ids[offset:offset+chunk:self.page_size]]
                ids=device_ids[offset:offset+chunk]
                count=len(host_pages)
                for kind,buffers in (("k",device_pool.k_buffer),("v",device_pool.v_buffer)):
                    # Source layers are gathered on GPU and encoded there.
                    raw=torch.stack([x.index_select(0,ids) for x in buffers],dim=0)
                    raw=(raw.reshape(self.layer_num,count,self.page_size,
                                     self.head_num,self.head_dim)
                         .permute(1,0,2,3,4).contiguous().reshape(count,-1))
                    frame_gpu=torch.empty((count,self._frame_bytes),dtype=torch.uint8,
                                          device=device_pool.device)
                    start=torch.cuda.Event(enable_timing=True)
                    end=torch.cuda.Event(enable_timing=True)
                    start.record()
                    gpu4.encode_batch(raw,frame_gpu)
                    end.record();end.synchronize()
                    total_kernel+=start.elapsed_time(end)/1000
                    dest=[self.k_buffer[page] if kind=="k" else self.v_buffer[page]
                          for page in host_pages]
                    _copy_gpu_encoded_to_host(self,dest,frame_gpu,
                                              self._page_raw_bytes,1)
                    total_raw+=count*self._page_raw_bytes
                    total_encoded+=count*self._frame_bytes
        trace(event="rev4_l2",pool="kv",path="GG",direction="D2H",
              method="GPU_encode",raw_D2H_bytes=0,compressed_D2H_bytes=total_encoded,
              kernel_cuda_s=total_kernel,elapsed_s=time.perf_counter()-t)

    def load_to_device_per_layer(self,device_pool,host_indices,device_indices,
                                 layer_id,io_backend,*,is_draft=False):
        if io_backend!="direct" or is_draft:
            raise NotImplementedError("optimized Host direct, no draft")
        if not self._is_device_layer_owned(device_pool,layer_id):
            return
        t=time.perf_counter()
        key=_block_key(host_indices,device_indices)
        all_layers=range(getattr(device_pool,"start_layer",0),
                         getattr(device_pool,"start_layer",0)+self.layer_num)
        with self._restore_lock:
            if _skip_or_start(self,key,layer_id,all_layers):
                trace(event="rev4_layer_skip",pool="kv",path=self.exec_mode,
                      layer=layer_id,reason="all layers decoded on first L2 callback")
                return
            host_ids=list(key[0])
            device_ids=device_indices.to(device_pool.device,dtype=torch.long)
            total_h2d=0;total_decode=0.0;count_pages=0
            for pos in range(0,len(host_ids),self.page_size*8):
                chunk=min(len(host_ids)-pos,8*self.page_size)
                indices=device_ids[pos:pos+chunk]
                pages=[x//self.page_size for x in host_ids[pos:pos+chunk:self.page_size]]
                count=len(pages)
                count_pages+=count
                for kind,buffers in (("k",device_pool.k_buffer),("v",device_pool.v_buffer)):
                    encoded=[self.k_buffer[pg] if kind=="k" else self.v_buffer[pg]
                             for pg in pages]
                    if self.exec_mode=="CC":
                        # One CPU decode per page/kind, not once per layer.
                        raw_cpu=torch.empty((count,self._page_raw_bytes//2),
                                            dtype=torch.bfloat16,device="cpu")
                        jobs=[(frame.data_ptr(),raw_cpu[i].data_ptr(),
                               self._page_raw_bytes,1)
                              for i,frame in enumerate(encoded)]
                        t0=time.perf_counter()
                        self.codec.decode_many(jobs)
                        total_decode+=time.perf_counter()-t0
                        raw_gpu=raw_cpu.to(device_pool.device,non_blocking=False)
                        total_h2d+=count*self._page_raw_bytes
                    else:
                        frame_gpu,number=_gpu_frames_from_cpu(encoded,device_pool.device)
                        total_h2d+=number
                        raw_gpu=torch.empty((count,self._page_raw_bytes//2),
                                            dtype=torch.bfloat16,device=device_pool.device)
                        start=torch.cuda.Event(enable_timing=True)
                        end=torch.cuda.Event(enable_timing=True)
                        start.record()
                        gpu4.decode_batch(frame_gpu,raw_gpu)
                        end.record();end.synchronize()
                        total_decode+=start.elapsed_time(end)/1000
                    layers=raw_gpu.reshape(count,self.layer_num,self.page_size,
                                           self.head_num,self.head_dim)
                    for local in range(self.layer_num):
                        lid=getattr(device_pool,"start_layer",0)+local
                        part=layers[:,local].reshape(
                            count*self.page_size,self.head_num,self.head_dim)
                        buffers[lid].index_copy_(0,indices,part)
            torch.cuda.synchronize(device=device_pool.device)
        trace(event="rev4_l2",pool="kv",path=self.exec_mode,direction="H2D",
              pages=count_pages,layer=layer_id,
              compressed_H2D_bytes=total_h2d if self.exec_mode!="CC" else 0,
              raw_H2D_bytes=total_h2d if self.exec_mode=="CC" else 0,
              decode_kernel_s=total_decode,
              elapsed_s=time.perf_counter()-t,
              decoded_all_layers=True)


class OptimizedMambaHost(CompressedMambaHost):
    def __init__(self,*args,**kwargs):
        self.exec_mode=_mode()
        super().__init__(*args,**kwargs)
        self._last_restored_batch=None
        self._restore_lock=threading.RLock()
        trace(event="host_execution_setup",pool="mamba",path=self.exec_mode,
              all_layers_restore=True,persistent_frame_bytes=self._frame_temporal_bytes)

    def backup_from_device_all_layer(self,device_pool,host_indices,device_indices,
                                     io_backend="kernel"):
        if io_backend!="direct":raise NotImplementedError("optimized Mamba requires direct")
        if self.exec_mode!="GG":
            t=time.perf_counter()
            super().backup_from_device_all_layer(
                device_pool,host_indices,device_indices,io_backend)
            trace(event="rev4_l2",pool="mamba",path=self.exec_mode,
                  direction="D2H",method="CPU_encode",
                  elapsed_s=time.perf_counter()-t)
            return
        t=time.perf_counter()
        host_ids=_cpu_ids(host_indices)
        device_ids=device_indices.to(device_pool.device,dtype=torch.long)
        raw_bytes=0;encoded_bytes=0;kernel=0.0
        with self._compressed_lock:
            for offset in range(0,len(host_ids),4):
                slots=host_ids[offset:offset+4]
                ids=device_ids[offset:offset+4]
                n=len(slots)
                raw_gpu=torch.stack([
                    t.index_select(0,ids)
                    for t in device_pool.mamba_cache.temporal
                ],dim=1).contiguous().reshape(n,-1)
                frames=torch.empty((n,self._frame_temporal_bytes),
                                   dtype=torch.uint8,device=device_pool.device)
                start=torch.cuda.Event(enable_timing=True)
                end=torch.cuda.Event(enable_timing=True)
                start.record();gpu4.encode_batch(raw_gpu,frames)
                end.record();end.synchronize()
                kernel+=start.elapsed_time(end)/1000
                dest=[self.temporal_buffer[x] for x in slots]
                _copy_gpu_encoded_to_host(self,dest,frames,
                                          self._raw_temporal_bytes,2)
                for i,conv_host in enumerate(self.conv_buffer):
                    src=torch.stack([layer.index_select(0,ids)
                                     for layer in device_pool.mamba_cache.conv[i]],
                                    dim=1).contiguous().cpu()
                    conv_host[slots]=src.reshape(conv_host[slots].shape)
                raw_bytes+=n*self._raw_temporal_bytes
                encoded_bytes+=n*self._frame_temporal_bytes
        trace(event="rev4_l2",pool="mamba",path="GG",direction="D2H",
              method="GPU_encode",raw_D2H_bytes=0,
              compressed_D2H_bytes=encoded_bytes,
              kernel_cuda_s=kernel,elapsed_s=time.perf_counter()-t)

    def load_to_device_per_layer(self,device_pool,host_indices,device_indices,
                                 layer_id,io_backend="kernel",*,is_draft=False):
        if io_backend!="direct" or is_draft:
            raise NotImplementedError("optimized Mamba Host direct/no draft")
        t=time.perf_counter()
        key=_block_key(host_indices,device_indices)
        all_layers=range(self.num_mamba_layers)
        with self._restore_lock:
            if _skip_or_start(self,key,layer_id,all_layers):
                trace(event="rev4_layer_skip",pool="mamba",path=self.exec_mode,
                      layer=layer_id,reason="full checkpoint restored on first callback")
                return
            host_ids=list(key[0])
            device_ids=device_indices.to(device_pool.device,dtype=torch.long)
            total_h2d=0;total_decode=0.0
            for offset in range(0,len(host_ids),4):
                slots=host_ids[offset:offset+4]
                idx=device_ids[offset:offset+4]
                n=len(slots)
                encoded=[self.temporal_buffer[x] for x in slots]
                if self.exec_mode=="CC":
                    raw_cpu=torch.empty((n,self._raw_temporal_bytes//4),
                                        dtype=torch.float32,device="cpu")
                    jobs=[(frame.data_ptr(),raw_cpu[i].data_ptr(),
                           self._raw_temporal_bytes,2)
                          for i,frame in enumerate(encoded)]
                    start=time.perf_counter()
                    self.codec.decode_many(jobs)
                    total_decode+=time.perf_counter()-start
                    raw_gpu=raw_cpu.to(device_pool.device,non_blocking=False)
                    total_h2d+=n*self._raw_temporal_bytes
                else:
                    frame_gpu,nbytes=_gpu_frames_from_cpu(encoded,device_pool.device)
                    total_h2d+=nbytes
                    raw_gpu=torch.empty((n,self._raw_temporal_bytes//4),
                                        dtype=torch.float32,device=device_pool.device)
                    start=torch.cuda.Event(enable_timing=True)
                    end=torch.cuda.Event(enable_timing=True)
                    start.record()
                    gpu4.decode_batch(frame_gpu,raw_gpu)
                    end.record();end.synchronize()
                    total_decode+=start.elapsed_time(end)/1000
                temporal=raw_gpu.reshape(n,self.num_mamba_layers,
                                         self.temporal_state_elem_size)
                for lid in range(self.num_mamba_layers):
                    dst=device_pool.mamba_cache.temporal[lid]
                    values=temporal[:,lid].reshape((n,)+tuple(dst.shape[1:]))
                    dst.index_copy_(0,idx,values)
                    for ci,conv_buffer in enumerate(self.conv_buffer):
                        dst_conv=device_pool.mamba_cache.conv[ci][lid]
                        host_conv=conv_buffer[slots,lid].reshape(
                            (n,)+tuple(dst_conv.shape[1:]))
                        dst_conv.index_copy_(
                            0,idx,host_conv.to(device_pool.device,non_blocking=False))
            torch.cuda.synchronize(device=device_pool.device)
        trace(event="rev4_l2",pool="mamba",path=self.exec_mode,direction="H2D",
              slots=len(host_ids),layer=layer_id,
              compressed_H2D_bytes=total_h2d if self.exec_mode!="CC" else 0,
              raw_H2D_bytes=total_h2d if self.exec_mode=="CC" else 0,
              decode_kernel_s=total_decode,elapsed_s=time.perf_counter()-t,
              decoded_all_layers=True)


def patch_sglang_host_pools():
    if _mode() not in ("CC","CG","GG"):
        raise RuntimeError("unknown Host variant")
    from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler as assembler
    if getattr(assembler,"_rev4_host_patched",False):
        return
    from sglang.srt.runtime_context import get_memory
    from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import _get_allocator_type

    def build_kv_host_pool(*,kv_pool,page_size,use_mla,
                           override_kv_cache_dim=None,host_size=None,
                           mtp_draft_device_pools=(),pool_label="kv"):
        if use_mla or override_kv_cache_dim is not None:
            raise NotImplementedError("rev4 only MHA+Mamba")
        req=get_memory().hicache_size if host_size is None else host_size
        return OptimizedMHAHost(
            kv_pool,get_memory().hicache_ratio,req,page_size,
            get_memory().hicache_mem_layout,
            allocator_type=_get_allocator_type(),pool_label=pool_label,
            mtp_draft_device_pools=mtp_draft_device_pools)
    assembler.build_kv_host_pool=build_kv_host_pool
    assembler.MambaPoolHost=OptimizedMambaHost
    assembler._rev4_host_patched=True
    trace(event="rev4_patch_installed",mode=_mode(),source=__file__)
