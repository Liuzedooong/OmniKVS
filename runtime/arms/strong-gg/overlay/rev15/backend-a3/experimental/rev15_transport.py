"""Bounded event-driven D2H transport primitives for the Rev15 pipeline.

Copy completion means the recorded CUDA event both queried complete and
synchronized successfully. On failed enqueue or event failure, callers must
quarantine every lease touched by a possibly outstanding DMA. The poller holds
strong references to source/destination tensors through event completion.
"""
import ctypes
import os
from concurrent.futures import Future
from dataclasses import dataclass
import threading
import time


@dataclass(frozen=True)
class DmaCompletion:
    event: object
    future: Future
    metrics: object = None


@dataclass(frozen=True)
class CopySpan:
    source: object
    destination: object


def contiguous_runs(indices):
    """Return (input-position, device-index, length), preserving input order."""
    values=list(indices)
    if any(type(i) is not int or i < 0 for i in values):
        raise ValueError('device indices must be nonnegative integers')
    result=[]
    for pos, idx in enumerate(values):
        if result and idx == result[-1][1] + result[-1][2]:
            a,b,n=result[-1];result[-1]=(a,b,n+1)
        else:
            result.append((pos,idx,1))
    return result


def plan_raw_frame(layers, device_indices, destination):
    """Map one frame directly: layer-major contiguous rows, no GPU gather.

    Indices must already be available on CPU; caller is responsible for
    producer synchronization, index-mirror lifetime, and any device-index
    translation. Each layer must have a contiguous storage layout and identical
    row dimensions. Destination must be a flat pinned Host tensor of the same
    dtype. No tensor is copied by this function.
    """
    layers=list(layers);indices=list(device_indices)
    if not layers or not indices:
        raise ValueError('frame needs layers and device indices')
    if destination.device.type != 'cpu' or not destination.is_pinned() or not destination.is_contiguous() or destination.ndim != 1:
        raise ValueError('destination must be flat contiguous pinned Host memory')
    if any(type(x) is not int or x < 0 for x in indices):raise ValueError('invalid device indices')
    dtype=layers[0].dtype
    if destination.dtype != dtype:raise ValueError('destination dtype mismatch')
    widths=[]
    for layer in layers:
        if layer.device.type != 'cuda' or layer.ndim < 1 or layer.dtype != dtype or not layer.is_contiguous():
            raise ValueError('unsupported noncontiguous or non-CUDA source layer')
        if max(indices) >= layer.shape[0]:raise ValueError('device index exceeds source capacity')
        widths.append(layer.numel() // layer.shape[0])
    if len(set(widths)) != 1:raise ValueError('heterogeneous layer row size')
    row=widths[0];expected=len(layers)*len(indices)*row
    if destination.numel() != expected:raise ValueError('frame size does not match source layout')
    spans=[]
    for layer_no,layer in enumerate(layers):
        for position,index,count in contiguous_runs(indices):
            source=layer.narrow(0,index,count).view(-1)
            offset=(layer_no*len(indices)+position)*row
            dest=destination.narrow(0,offset,count*row)
            spans.append(CopySpan(source,dest))
    return spans


class EventPoller:
    """One process-local event poller; callbacks never run under its lock."""
    def __init__(self, interval_s=0.001, cpu_affinity=None):
        if not 0 < interval_s <= 1:raise ValueError('invalid polling interval')
        self.interval_s=interval_s;self._cv=threading.Condition();self._pending={};self._closed=False;self._next=1
        self._affinity=None if cpu_affinity is None else frozenset(cpu_affinity)
        if self._affinity is not None and (not self._affinity or not hasattr(os,'sched_setaffinity')):
            raise ValueError('invalid or unsupported poller CPU affinity')
        self._effective_affinity=None;self._startup_error=None;self._started=threading.Event()
        self._done=0;self._failed=0
        self._thread=threading.Thread(target=self._run,name='rev15-dma-poll',daemon=True);self._thread.start()
        if not self._started.wait(10):raise TimeoutError('poller did not start')
        if self._startup_error is not None:raise RuntimeError('poller affinity failed') from self._startup_error

    def watch(self,event,owners=()):
        if not callable(getattr(event,'query',None)) or not callable(getattr(event,'synchronize',None)):
            raise ValueError('event must support query and synchronize')
        f=Future();f.set_running_or_notify_cancel()
        with self._cv:
            if self._closed:raise RuntimeError('event poller is closed')
            ident=self._next;self._next+=1;self._pending[ident]=(event,tuple(owners),f);self._cv.notify()
        return f

    def snapshot(self):
        with self._cv:return {'pending':len(self._pending),'completed':self._done,'failed':self._failed,'closed':self._closed,'effective_affinity':self._effective_affinity}

    def _run(self):
        try:
            if self._affinity is not None:
                os.sched_setaffinity(0,self._affinity)
                self._effective_affinity=sorted(os.sched_getaffinity(0))
                if set(self._effective_affinity)!=set(self._affinity):raise RuntimeError('poller affinity mismatch')
        except BaseException as exc:
            self._startup_error=exc;self._started.set();return
        self._started.set()
        while True:
            with self._cv:
                while not self._pending and not self._closed:self._cv.wait()
                if self._closed:return
                pending=list(self._pending.items())
            completed=[]
            for ident,(event,owners,future) in pending:
                try:
                    query_at=stamp()
                    complete=event.query()
                    record('event_poller_query',query_at)
                    if not complete:continue
                    event.synchronize() # returns immediately if query was truthful, and propagates errors
                    completed.append((ident,future,None))
                except BaseException as exc:
                    completed.append((ident,future,exc))
            for ident,future,error in completed:
                with self._cv:
                    if self._pending.pop(ident,None) is None:continue
                    if error is None:self._done+=1
                    else:self._failed+=1
                callback_at=stamp()
                if error is None:future.set_result(None)
                else:future.set_exception(error)
                record('event_poller_callback',callback_at)
            if not completed:
                with self._cv:
                    if not self._closed:self._cv.wait(self.interval_s)

    def close(self):
        with self._cv:
            self._closed=True;items=list(self._pending.values());self._pending.clear();self._cv.notify_all()
        # Pending DMA is not cancelled by failing its Future. Callers must
        # quarantine associated leases and keep source tensors alive as needed.
        for event,owners,future in items:
            future.set_exception(RuntimeError('event poller closed while DMA may be in flight'))
        if threading.current_thread() is not self._thread:self._thread.join()


class _NativeCopy(ctypes.Structure):
    _fields_=[(name,ctypes.c_uint64) for name in
              ('src','dst','src_base','src_size','dst_base','dst_size','width','height','src_pitch','dst_pitch')]


class NativeBatch:
    """Batch-validate and submit D2H spans with one GIL-releasing CDLL call."""
    def __init__(self,library_path):
        self.lib=ctypes.CDLL(str(library_path))
        self.call=self.lib.rev15_copy_d2h_batch
        self.call.argtypes=[ctypes.c_int,ctypes.c_uint64,ctypes.POINTER(_NativeCopy),ctypes.c_int,ctypes.POINTER(ctypes.c_int)]
        self.call.restype=ctypes.c_int

    def copy(self,spans,stream):
        descriptors=[];src_storages={};device=None
        for span in spans:
            src,dst=span.source,span.destination
            if src.device.index is None:raise ValueError('source GPU index unavailable')
            if device is None:device=src.device.index
            if device!=src.device.index:raise ValueError('mixed GPU sources are unsupported')
            n=src.numel()*src.element_size()
            if n<=0:raise ValueError('empty copy span')
            src_storage=src.untyped_storage();dst_storage=dst.untyped_storage()
            src_base=src_storage.data_ptr();dst_base=dst_storage.data_ptr()
            src_size=src_storage.nbytes();dst_size=dst_storage.nbytes()
            src_storages[src_base]=src
            sp=src.data_ptr();dp=dst.data_ptr()
            # Only merge adjacent views backed by the same two storages.
            if descriptors and descriptors[-1][2:6]==(src_base,src_size,dst_base,dst_size) and descriptors[-1][0]+descriptors[-1][6]==sp and descriptors[-1][1]+descriptors[-1][6]==dp:
                old=descriptors[-1];descriptors[-1]=(old[0],old[1],old[2],old[3],old[4],old[5],old[6]+n)
            else:descriptors.append((sp,dp,src_base,src_size,dst_base,dst_size,n))
        for tensor in src_storages.values():tensor.record_stream(stream)
        array=(_NativeCopy*len(descriptors))(*[_NativeCopy(src,dst,sb,ss,db,ds,n,1,n,n) for src,dst,sb,ss,db,ds,n in descriptors])
        failed=ctypes.c_int(-1)
        rc=self.call(device,int(stream.cuda_stream),array,len(array),ctypes.byref(failed))
        if rc:raise RuntimeError(f'rev15 D2H batch failed rc={rc} descriptor={failed.value}; prior DMA may remain in flight')
        return {'input_spans':len(spans),'copy_descriptors':len(descriptors),'bytes':sum(x[6] for x in descriptors)}


class CudaTransport:
    def __init__(self,torch_module,poller,native=None):
        self.torch=torch_module;self.poller=poller;self.native=native

    def enqueue(self,stream,spans,producer_event=None):
        spans=tuple(spans)
        if not spans:raise ValueError('empty frame transfer')
        for span in spans:
            src,dst=span.source,span.destination
            if (src.device.type!='cuda' or dst.device.type!='cpu' or not dst.is_pinned() or
                not src.is_contiguous() or not dst.is_contiguous() or src.dtype!=dst.dtype or src.numel()!=dst.numel()):
                raise ValueError('invalid or non-contiguous DMA span')
        with self.torch.cuda.stream(stream):
            if producer_event is not None:stream.wait_event(producer_event)
            if self.native is not None:
                started=stamp()
                metrics={'path':'native',**self.native.copy(spans,stream)}
                record('native_batch_copy_submit',started)
            else:
                metrics={'path':'torch_fallback','input_spans':len(spans),'copy_descriptors':len(spans),
                         'bytes':sum(s.source.numel()*s.source.element_size() for s in spans)}
                for span in spans:
                    span.destination.copy_(span.source,non_blocking=True)
                    span.source.record_stream(stream)
            event=self.torch.cuda.Event();event.record(stream)
        # Do not synchronize here: owners remain alive while the poller watches.
        started=stamp()
        receipt=self.poller.watch(event,owners=spans)
        record('event_poller_watch',started)
        return DmaCompletion(event,receipt,metrics)

from round3_profile import stamp, record
