"""Fixed-budget aligned arenas with persistent registration and explicit leases.

One arena per direction matches native NIXL's one get/one set storage worker.
The lease must outlive I/O and every CUDA consumer. A release carrying an event
defers reuse until that event completes. Pool creation is cold setup, not hidden
from memory accounting; allocated_bytes includes 4095 alignment bytes per arena.
"""
from __future__ import annotations
import threading
import time
from rev2_codec_cpu import ALIGN,layout

class _Bank:
    def __init__(self,capacity,pinned,register):
        import torch
        started=time.perf_counter()
        self.owner=torch.empty(capacity+ALIGN-1,dtype=torch.uint8,pin_memory=pinned)
        self.owner.zero_()
        shift=(-self.owner.data_ptr())%ALIGN
        self.tensor=self.owner[shift:shift+capacity]
        self.ptr=self.tensor.data_ptr();self.capacity=capacity
        self.allocation_s=time.perf_counter()-started
        started=time.perf_counter()
        self.handle=register(self.ptr,capacity) if register else None
        self.registration_s=time.perf_counter()-started
        self.cv=threading.Condition();self.busy=False;self.pending=None;self.closed=False

class ArenaLease:
    def __init__(self,bank,shapes,wait_s):
        self._bank=bank;self._released=False;self.wait_s=wait_s
        self.specs=[];self.tensors=[];self.layouts=[];off=0
        for raw_bytes,dtype in shapes:
            l=layout(raw_bytes,dtype)
            self.layouts.append(l);self.specs.append((bank.ptr+off,l.encoded_bytes))
            self.tensors.append(bank.tensor[off:off+l.encoded_bytes]);off+=l.encoded_bytes
        self.used_bytes=off

    def release(self,cuda_event=None):
        with self._bank.cv:
            if self._released:raise RuntimeError("arena lease already released")
            self._released=True;self._bank.pending=cuda_event;self._bank.busy=False
            self._bank.cv.notify_all()

    def __enter__(self):return self
    def __exit__(self,exc_type,exc,tb):self.release()

class RegisteredArenaPool:
    def __init__(self,arena_bytes=640*1024**2,directions=("READ","WRITE"),pinned=False,register=None,unregister=None):
        if arena_bytes<=0 or arena_bytes%ALIGN:raise ValueError("arena_bytes must be positive and 4096 aligned")
        self._unregister=unregister;self._banks={};self._closed=False
        t0=time.perf_counter()
        try:
            for direction in directions:self._banks[direction]=_Bank(arena_bytes,pinned,register)
        except BaseException:
            for bank in self._banks.values():
                if unregister and bank.handle is not None:unregister(bank.handle)
            self._banks.clear();raise
        self.setup_s=time.perf_counter()-t0
        self.allocation_s=sum(bank.allocation_s for bank in self._banks.values())
        self.registration_s=sum(bank.registration_s for bank in self._banks.values())
        self.allocated_bytes=len(self._banks)*(arena_bytes+ALIGN-1)
        self.registered_bytes=len(self._banks)*arena_bytes
        self.registrations=len(self._banks) if register else 0
        self.pinned=pinned

    def acquire(self,direction,shapes):
        shapes=list(shapes);bank=self._banks[direction]
        needed=sum(layout(n,d).encoded_bytes for n,d in shapes)
        if needed>bank.capacity:raise ValueError(f"encoded batch {needed} exceeds fixed arena budget {bank.capacity}")
        t0=time.perf_counter()
        with bank.cv:
            while bank.busy and not bank.closed:bank.cv.wait()
            if bank.closed:raise RuntimeError("arena pool closed")
            if bank.pending is not None:
                # Synchronize only a previously released lease, never a live lease.
                bank.pending.synchronize();bank.pending=None
            bank.busy=True
        try:return ArenaLease(bank,shapes,time.perf_counter()-t0)
        except BaseException:
            with bank.cv:bank.busy=False;bank.cv.notify_all()
            raise

    def close(self):
        if self._closed:return
        # Call only after storage workers have quiesced. Refuse a live lease.
        for bank in self._banks.values():
            with bank.cv:
                if bank.busy:raise RuntimeError("cannot close arena with live I/O/CUDA lease")
                if bank.pending is not None:bank.pending.synchronize();bank.pending=None
                bank.closed=True;bank.cv.notify_all()
        for bank in self._banks.values():
            if self._unregister and bank.handle is not None:
                self._unregister(bank.handle);bank.handle=None
        self._banks.clear();self._closed=True
