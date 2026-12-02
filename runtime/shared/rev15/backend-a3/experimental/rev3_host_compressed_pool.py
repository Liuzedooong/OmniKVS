"""Isolated prototype of physical INT4 Host pools for SGLang hybrid HiCache.

It does NOT edit shared SGLang package files. Loaded only with
REV3_COMPRESSED_HOST=1 and a dedicated sitecustomize under experimental/host_override.

Physical memory: persistent page-aligned INT4 K/V and temporal frames in CPU
DRAM instead of original BF16 / FP32 arrays. Conv remains BF16, small and
necessary for checkpoint compatibility. Dynamic L2 sends native GPU values to
CPU for encoding and restores from compressed CPU frames into native HBM.
CPU codec costs, raw staging and H2D/D2H are recorded. This is deliberately
a correctness-first native proof, not the optimal GPU-decode variant.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import threading
import time

import torch

from rev3_int4_cpu import BatchCodec4, layout as layout4
from sglang.srt.mem_cache.pool_host.base import HostKVCache
from sglang.srt.mem_cache.pool_host.common import ALLOC_MEMORY_FUNCS
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost

log = logging.getLogger(__name__)
_TRACE = os.getenv("REV3_HOST_TRACE")
_TRACE_LOCK = threading.Lock()


def trace(**row):
    if not _TRACE:
        return
    line=json.dumps({"time_unix":time.time(),"pid":os.getpid(),**row})+"\n"
    with _TRACE_LOCK:
        fd=os.open(_TRACE,os.O_CREAT|os.O_APPEND|os.O_WRONLY,0o644)
        try:os.write(fd,line.encode())
        finally:os.close(fd)


def _cpu_ids(indices):
    return indices.detach().to(device="cpu",dtype=torch.long).tolist()


def _host_alloc(device_pool, shape, *, byte_stride, allocator):
    f=ALLOC_MEMORY_FUNCS[device_pool.device]
    return f(shape,dtype=torch.uint8,device="cpu",pin_memory=True,
             allocator=allocator,
             registration_granularity_bytes=byte_stride)


class CompressedMHAHost(MHATokenToKVPoolHost):
    """Physical uint8 Host frames, two per anchor KV page, all MHA layers."""

    def __init__(
        self, device_pool, host_to_device_ratio, host_size,
        page_size, layout, pin_memory=True,device="cpu",
        allocator_type="default", *, mtp_draft_device_pools=(),
        pool_label="kv",**extra
    ):
        if layout != "page_first_direct":
            raise NotImplementedError("CompressedMHAHost requires page_first_direct")
        if mtp_draft_device_pools:
            raise NotImplementedError("MTP draft compressed Host not yet supported")
        if extra:
            raise NotImplementedError(f"unsupported extra Host flags: {extra}")
        self.mtp_draft_device_pools=()
        self.target_layer_num=device_pool.layer_num
        self.codec=BatchCodec4(threads=int(os.getenv("REV3_HOST_CPU_THREADS","8")))
        HostKVCache.__init__(
            self,device_pool,host_to_device_ratio,host_size,page_size,layout,
            pin_memory,device,allocator_type,pool_label=pool_label
        )
        self.element_dim=self.head_num*self.head_dim
        self.token_stride_size=self.element_dim*self.dtype.itemsize
        self.layout_dim=self.token_stride_size*self.layer_num
        self.can_use_write_back_jit=False
        self.k_data_refs=[];self.v_data_refs=[]
        self.host_kv_data_refs=[]
        self._compressed_lock=threading.RLock()
        trace(event="host_pool_setup",pool="kv",
              raw_token_bytes=self.raw_size_per_token,
              compressed_token_bytes=self.size_per_token,
              logical_tokens=self.size,logical_pages=self.page_num,
              compressed_host_allocation_bytes=self.kv_buffer.numel(),
              persistent_dtype=str(self.kv_buffer.dtype),
              frame_bytes=self._frame_bytes,
              raw_host_duplicate_bytes=0)

    def get_size_per_token(self):
        self.layer_num=self.target_layer_num
        self.head_num=self.device_pool.row_dim//self.device_pool.head_dim
        self.head_dim=self.device_pool.head_dim
        self.raw_size_per_token=(
            2*self.head_num*self.head_dim*self.layer_num*self.dtype.itemsize)
        self._page_raw_bytes=(self.page_size*self.raw_size_per_token)//2
        self._frame_bytes=layout4(self._page_raw_bytes,1).encoded_bytes
        return 2*self._frame_bytes//self.page_size

    def init_kv_buffer(self):
        result=_host_alloc(self.device_pool,
                           (2,self.page_num,self._frame_bytes),
                           byte_stride=self._frame_bytes,allocator=self.allocator)
        return result

    @property
    def k_buffer(self):
        return self.kv_buffer[0]

    @property
    def v_buffer(self):
        return self.kv_buffer[1]

    def get_hybrid_pool_buffer(self):
        return [self.k_buffer,self.v_buffer]

    def _frame_ptr(self,kind,index):
        return int(self.kv_buffer[0 if kind=="k" else 1,
                                  index].data_ptr())

    def backup_from_device_all_layer(self,device_pool,host_indices,device_indices,io_backend):
        if io_backend!="direct":
            raise NotImplementedError(f"Host compression L2 requires direct: {io_backend}")
        t=time.perf_counter()
        host_ids=_cpu_ids(host_indices)
        dev_ids=device_indices.to(device_pool.device,dtype=torch.long)
        if len(host_ids)!=len(dev_ids) or len(host_ids)%self.page_size:
            raise ValueError("KV pages/indices must be paired")
        copied=0
        encoded=0
        kernel_s=0.0
        crc_s=0.0
        # Limit transient CPU raw staging to <= 8 KV pages per op.
        with self._compressed_lock:
            for start_page in range(0,len(host_ids),self.page_size*8):
                items=[];owners=[]
                stop=min(len(host_ids),start_page+self.page_size*8)
                for b in range(start_page,stop,self.page_size):
                    hp=host_ids[b]//self.page_size
                    di=dev_ids[b:b+self.page_size]
                    for kind,buffers in (
                        ("k",device_pool.k_buffer),("v",device_pool.v_buffer)
                    ):
                        data=torch.stack([source.index_select(0,di)
                                          for source in buffers],dim=0)
                        raw=data.contiguous().view(torch.uint8).cpu()
                        if raw.numel()!=self._page_raw_bytes:
                            raise RuntimeError(f"raw KV page mismatch {raw.numel()} vs {self._page_raw_bytes}")
                        owners.append(raw)
                        copied+=raw.numel()
                        encoded+=self._frame_bytes
                        items.append((raw.data_ptr(),self._frame_ptr(kind,hp),
                                      self._page_raw_bytes,1))
                result=self.codec.encode_many(items)
                kernel_s+=result["kernel_s"];crc_s+=result["crc_s"]
        trace(event="host_l2",pool="kv",direction="D2H",
              pages=len(host_ids)//self.page_size,
              raw_bytes=copied,compressed_bytes=encoded,
              codec_kernel_s=kernel_s,crc_s=crc_s,
              max_transient_raw_bytes=min(len(host_ids)//self.page_size,8)*2*self._page_raw_bytes,
              elapsed_s=time.perf_counter()-t)

    def load_to_device_per_layer(self,device_pool,host_indices,device_indices,
                                 layer_id,io_backend,*,is_draft=False):
        if io_backend!="direct" or is_draft:
            raise NotImplementedError("compressed Host direct no draft")
        if not self._is_device_layer_owned(device_pool,layer_id):
            return
        t=time.perf_counter()
        host_ids=_cpu_ids(host_indices)
        dev_ids=device_indices.to(device_pool.device,dtype=torch.long)
        local=self._host_layer_index(layer_id)
        if len(host_ids)!=len(dev_ids) or len(host_ids)%self.page_size:
            raise ValueError("KV Host/HBM restore mismatched")
        decoded_bytes=0;read_bytes=0;kernel_s=0.0
        with self._compressed_lock:
            for b in range(0,len(host_ids),self.page_size):
                hp=host_ids[b]//self.page_size
                di=dev_ids[b:b+self.page_size]
                for kind,buffers in (
                    ("k",device_pool.k_buffer),("v",device_pool.v_buffer)
                ):
                    raw=torch.empty((self.layer_num,self.page_size,
                                     self.head_num,self.head_dim),
                                    dtype=self.dtype,device="cpu")
                    ptr=self._frame_ptr(kind,hp)
                    result=self.codec.decode_many(
                        [(ptr,raw.data_ptr(),self._page_raw_bytes,1)])
                    kernel_s+=result["kernel_s"]
                    part=raw[local].to(device_pool.device,non_blocking=False)
                    buffers[layer_id].index_copy_(0,di,part)
                    decoded_bytes+=raw.numel()*raw.element_size()
                    read_bytes+=self._frame_bytes
        trace(event="host_l2",pool="kv",direction="H2D",layer=layer_id,
              pages=len(host_ids)//self.page_size,codec_kernel_s=kernel_s,
              raw_decoded_bytes=decoded_bytes,compressed_read_bytes=read_bytes,
              elapsed_s=time.perf_counter()-t)

    def get_page_buffer_meta(self,indices):
        ids=_cpu_ids(indices)
        if len(ids)%self.page_size:
            raise ValueError("host metadata requires full page")
        pointers=[];lengths=[]
        for i in range(0,len(ids),self.page_size):
            page=ids[i]//self.page_size
            if page<0 or page>=self.page_num:raise IndexError(page)
            for kind in ("k","v"):
                pointers.append(self._frame_ptr(kind,page))
                lengths.append(self._frame_bytes)
        return pointers,lengths

    def get_data_page(self,index,flat=True):
        page=index//self.page_size
        return torch.cat([self.k_buffer[page],self.v_buffer[page]])

    def get_dummy_flat_data_page(self):
        return torch.zeros((2*self._frame_bytes,),dtype=torch.uint8,device="cpu")

    def set_from_flat_data_page(self,index,data_page):
        page=index//self.page_size
        flat=data_page.reshape(-1).view(torch.uint8)
        if flat.numel()!=2*self._frame_bytes:raise ValueError("frame size mismatch")
        self.k_buffer[page].copy_(flat[:self._frame_bytes])
        self.v_buffer[page].copy_(flat[self._frame_bytes:])

    def is_stride_page_aligned(self,page_size_bytes=4096):
        return (self._frame_bytes%page_size_bytes==0 and
                self.k_buffer.data_ptr()%page_size_bytes==0 and
                self.v_buffer.data_ptr()%page_size_bytes==0)


class CompressedMambaHost(MambaPoolHost):
    """FP32 recurrent Host frames use INT4, BF16 conv remains native."""

    def __init__(self,*args,**kwargs):
        self.codec=BatchCodec4(threads=int(os.getenv("REV3_HOST_CPU_THREADS","8")))
        super().__init__(*args,**kwargs)
        self._compressed_lock=threading.RLock()
        trace(event="host_pool_setup",pool="mamba",
              raw_state_bytes=self._raw_temporal_bytes,
              encoded_state_bytes=self._frame_temporal_bytes,
              logical_slots=self.size,
              allocated_host_bytes=sum(t.numel()*t.element_size()
                                       for t in self.kv_buffer),
              raw_host_duplicate_bytes=0)

    def get_size_per_token(self):
        self._raw_temporal_bytes=(
            self.temporal_state_elem_size*self.temporal_dtype.itemsize*self.num_mamba_layers)
        if self._raw_temporal_bytes<=0:
            raise NotImplementedError("conv-only unsupported")
        self._frame_temporal_bytes=layout4(self._raw_temporal_bytes,2).encoded_bytes
        self._conv_raw_bytes=[
            n*self.num_mamba_layers*self.conv_dtype.itemsize
            for n in self.conv_state_elem_sizes]
        return self._frame_temporal_bytes+sum(self._conv_raw_bytes)

    def init_kv_buffer(self):
        self.temporal_buffer=_host_alloc(
            self.device_pool,(self.size,self._frame_temporal_bytes),
            byte_stride=self._frame_temporal_bytes,allocator=self.allocator)
        f=ALLOC_MEMORY_FUNCS[self.device_pool.device]
        self.conv_buffer=[]
        for conv_shape in self.conv_state_shapes:
            dims=(self.size,self.num_mamba_layers,1)+tuple(conv_shape)
            buf=f(dims,dtype=self.conv_dtype,device=self.device,
                  pin_memory=self.pin_memory,allocator=self.allocator,
                  registration_granularity_bytes=
                      int(self.num_mamba_layers*__import__("math").prod(conv_shape)
                          *self.conv_dtype.itemsize))
            self.conv_buffer.append(buf)
        return [self.temporal_buffer,*self.conv_buffer]

    def backup_from_device_all_layer(self,device_pool,host_indices,device_indices,io_backend="kernel"):
        if io_backend!="direct":raise NotImplementedError("Mamba compressed Host requires direct")
        t=time.perf_counter()
        hp=_cpu_ids(host_indices)
        di=device_indices.to(device_pool.device,dtype=torch.long)
        kernel_s=0.0
        with self._compressed_lock:
            for b in range(0,len(hp),4):
                slots=hp[b:b+4]
                idx=di[b:b+4]
                raw=torch.stack([
                    tensor.index_select(0,idx)
                    for tensor in device_pool.mamba_cache.temporal
                ],dim=1).contiguous().view(len(slots),-1).cpu()
                if raw.numel()*raw.element_size()!=len(slots)*self._raw_temporal_bytes:
                    raise RuntimeError("Mamba temporal state geometry mismatch")
                jobs=[(raw[i].data_ptr(),self.temporal_buffer[slot].data_ptr(),
                       self._raw_temporal_bytes,2)
                      for i,slot in enumerate(slots)]
                stats=self.codec.encode_many(jobs)
                kernel_s+=stats["kernel_s"]
                for conv_i,buf in enumerate(self.conv_buffer):
                    state=torch.stack([
                        tensor.index_select(0,idx)
                        for tensor in device_pool.mamba_cache.conv[conv_i]
                    ],dim=1).contiguous().cpu()
                    buf[slots]=state.reshape(buf[slots].shape)
        trace(event="host_l2",pool="mamba",direction="D2H",
              slots=len(hp),compressed_bytes=len(hp)*self._frame_temporal_bytes,
              codec_s=kernel_s,
              max_transient_raw_bytes=min(len(hp),4)*self._raw_temporal_bytes,
              elapsed_s=time.perf_counter()-t)

    def load_to_device_per_layer(self,device_pool,host_indices,device_indices,
                                 layer_id,io_backend="kernel",*,is_draft=False):
        if io_backend!="direct" or is_draft:
            raise NotImplementedError("Mamba compressed Host requires direct/no draft")
        hp=_cpu_ids(host_indices)
        di=device_indices.to(device_pool.device,dtype=torch.long)
        t=time.perf_counter()
        kernel_s=0.0
        with self._compressed_lock:
            for b in range(0,len(hp),4):
                slots=hp[b:b+4]
                idx=di[b:b+4]
                raw=torch.empty((len(slots),self._raw_temporal_bytes//4),
                                dtype=torch.float32,device="cpu")
                jobs=[(self.temporal_buffer[slot].data_ptr(),
                       raw[i].data_ptr(),self._raw_temporal_bytes,2)
                      for i,slot in enumerate(slots)]
                stats=self.codec.decode_many(jobs)
                kernel_s+=stats["kernel_s"]
                layer_width=self.temporal_state_elem_size
                frag=raw[:,layer_id*layer_width:(layer_id+1)*layer_width]
                dest=device_pool.mamba_cache.temporal[layer_id]
                frag=frag.reshape((len(slots),)+tuple(dest.shape[1:]))
                dest.index_copy_(0,idx,frag.to(device_pool.device,non_blocking=False))
                for i,conv in enumerate(self.conv_buffer):
                    dest=device_pool.mamba_cache.conv[i][layer_id]
                    frag=conv[slots,layer_id].reshape((len(slots),)+tuple(dest.shape[1:]))
                    dest.index_copy_(0,idx,frag.to(device_pool.device,non_blocking=False))
        trace(event="host_l2",pool="mamba",direction="H2D",
              slots=len(hp),layer=layer_id,codec_s=kernel_s,
              compressed_bytes=len(hp)*self._frame_temporal_bytes,
              max_transient_raw_bytes=min(len(hp),4)*self._raw_temporal_bytes,
              elapsed_s=time.perf_counter()-t)

    def get_page_buffer_meta(self,indices):
        hp=_cpu_ids(indices)
        ptrs=[];sizes=[]
        for slot in hp:
            ptrs.append(self.temporal_buffer[slot].data_ptr())
            sizes.append(self._frame_temporal_bytes)
            for conv in self.conv_buffer:
                ptrs.append(conv[slot].data_ptr())
                sizes.append(conv[slot].numel()*conv.element_size())
        return ptrs,sizes

    def is_stride_page_aligned(self,page_size_bytes=4096):
        return (self._frame_temporal_bytes%page_size_bytes==0 and
                self.temporal_buffer.data_ptr()%page_size_bytes==0 and
                all((buf.shape[0] <= 1 or
                     buf[0].numel()*buf.element_size()%page_size_bytes==0)
                    for buf in self.conv_buffer))

    def get_data_page(self,index,flat=True):
        return torch.cat([self.temporal_buffer[index].flatten()]+[
            c[index].contiguous().view(torch.uint8).flatten()
            for c in self.conv_buffer])

    def set_from_flat_data_page(self,index,data_page):
        t=data_page.contiguous().view(torch.uint8).flatten()
        offset=0
        self.temporal_buffer[index].copy_(t[:self._frame_temporal_bytes])
        offset+=self._frame_temporal_bytes
        for conv in self.conv_buffer:
            n=conv[index].numel()*conv.element_size()
            conv[index].copy_(t[offset:offset+n].view(conv.dtype).reshape(conv[index].shape))
            offset+=n
        if offset!=t.numel():raise RuntimeError("mamba sidecar page size mismatch")

    def get_dummy_flat_data_page(self):
        return torch.empty((self.size_per_token,),dtype=torch.uint8,device="cpu")


def patch_sglang_host_pools():
    """Install only for isolated server worker with explicit env opt-in."""
    if os.getenv("REV3_COMPRESSED_HOST")!="1":
        return
    from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler as assembler
    if getattr(assembler,"_rev3_host_patched",False):
        return
    native_builder=assembler.build_kv_host_pool
    def kv_host_builder(*,kv_pool,page_size,use_mla,
                        override_kv_cache_dim=None,host_size=None,
                        mtp_draft_device_pools=(),pool_label="kv"):
        if use_mla:
            raise NotImplementedError("Compressed Host only MHA+Mamba model")
        from sglang.srt.runtime_context import get_memory
        from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import _get_allocator_type
        ratio=get_memory().hicache_ratio
        requested=get_memory().hicache_size if host_size is None else host_size
        return CompressedMHAHost(
            kv_pool,ratio,requested,page_size,get_memory().hicache_mem_layout,
            allocator_type=_get_allocator_type(),
            mtp_draft_device_pools=mtp_draft_device_pools,
            pool_label=pool_label
        )
    assembler.build_kv_host_pool=kv_host_builder
    assembler.MambaPoolHost=CompressedMambaHost
    assembler._rev3_host_patched=True
    trace(event="host_patch_installed",patch_file=__file__)
