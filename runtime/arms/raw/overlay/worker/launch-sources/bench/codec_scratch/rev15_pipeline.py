"""Rev15 ticket admission and frame pipeline coordination primitives.

Native integration must bind pre-admitted node reservations to the actual
merged controller ACK and prove full destination coverage. This module does not
install hooks or silently infer that mapping from transfer order.
"""
import ctypes
import os
from collections import deque
from concurrent.futures import Future, InvalidStateError
from contextlib import nullcontext
from dataclasses import dataclass
import threading
import time

from rev15_cpu_workers import QueueFull


@dataclass(frozen=True)
class FrameIntent:
    component: str
    raw_bytes: int
    staging_bytes: int


class Admission:
    """Whole-action atomic reservations with explicit per-node ownership."""
    def __init__(self, pool):
        self.pool=pool;self._lock=threading.Lock();self._pending={}
        self.declined=0;self.declined_bytes=0

    def try_reserve_action(self, node_plans):
        """Reserve all node frames before any native Host allocation or pin.

        node_plans is an ordered mapping node_id -> nonempty FrameIntent list.
        Returns False with no effects if budget/fragmentation cannot fit; raises
        for malformed or overlapping reservations. A reservation must later be
        consumed by take_node or returned by release_node.
        """
        items=list(node_plans.items())
        if not items or len({k for k,_ in items})!=len(items):raise ValueError('invalid node plan')
        flattened=[]
        for node,frames in items:
            frames=tuple(frames)
            if not frames:raise ValueError('empty node frame plan')
            for frame in frames:
                if (not isinstance(frame,FrameIntent) or frame.component not in ('k','v','temporal','conv') or
                    type(frame.raw_bytes) is not int or frame.raw_bytes<=0 or type(frame.staging_bytes) is not int or frame.staging_bytes<=0):
                    raise ValueError('invalid frame intent')
                flattened.append((node,frame))
        with self._lock:
            if any(node in self._pending for node,_ in items):raise ValueError('node already reserved')
            leases=self.pool.try_reserve_many([f.staging_bytes for _,f in flattened])
            if leases is None:
                self.declined+=1;self.declined_bytes+=sum(f.staging_bytes for _,f in flattened)
                return False
            for (node,frame),lease in zip(flattened,leases):self._pending.setdefault(node,[]).append((frame,lease))
            return True

    def take_node(self,node):
        with self._lock:
            if node not in self._pending:raise ValueError('node has no reservation')
            return tuple(self._pending.pop(node))

    def release_node(self,node):
        for _,lease in self.take_node(node):self.pool.release(lease)

    def snapshot(self):
        with self._lock:
            return {'pending_nodes':len(self._pending),'pending_frames':sum(map(len,self._pending.values())),
                    'declined_actions':self.declined,'declined_bytes':self.declined_bytes}


class TicketAck:
    """Two distinct readiness boundaries compatible with FutureAck polling."""
    def __init__(self,capture,seal):self.capture_future=capture;self.ticket=seal
    def query(self):
        if not self.ticket.done():return False
        self.ticket.result();return True
    def synchronize(self):self.ticket.result()


@dataclass(frozen=True)
class FrameWork:
    spec: object
    completion: object  # DmaCompletion(event, future)
    kind: str           # kv or recurrent
    seal_fn: object     # callable(bundle, spec) -> result; owns its source ref


class _Ticket:
    def __init__(self,ident,frames,destinations,capture=None,seal=None):
        if (capture is None)!=(seal is None):raise ValueError('both external futures are required')
        self.ident=ident;self.frames=frames;self.destinations=destinations
        if capture is None:
            capture=Future();seal=Future()
            capture.set_running_or_notify_cancel();seal.set_running_or_notify_cancel()
        elif not isinstance(capture,Future) or not isinstance(seal,Future) or not capture.running() or not seal.running():
            raise ValueError('external futures must already be running')
        self.capture=capture;self.seal=seal
        self.ready=0;self.sealed=0;self.error=None;self.seen=set();self.state='capturing'


class Pipeline:
    """Asynchronous frame completion, seal scheduling and final ticket ACK.

    Registration must precede native receipt release. Input DMA completions may
    be in flight already, but every corresponding destination/raw lease must be
    exclusively reserved and retained. Queue retries happen on the dispatcher,
    never on the scheduler; sufficient whole-ticket pool capacity permits all
    captures to proceed despite CPU queue pressure.
    """
    def __init__(self,pool,workers,registry,poller,trace=lambda **kw:None,cpu_affinity=()):
        self.pool=pool;self.workers=workers;self.registry=registry;self.poller=poller;self.trace=trace
        self.admission=Admission(pool);self._cv=threading.Condition();self._tickets={};self._ready=deque();self._closed=False;self._error=None
        self._dispatcher_affinity=cpu_affinity;self._dispatch_started=threading.Event();self._dispatch_error=None
        self._dispatcher=threading.Thread(target=self._dispatch,name='rev15-seal-dispatch',daemon=True);self._dispatcher.start()
        if not self._dispatch_started.wait(10):raise TimeoutError('seal dispatcher startup timed out')
        if self._dispatch_error is not None:raise RuntimeError('seal dispatcher affinity failed') from self._dispatch_error

    def track(self,ticket_id,frame_work,destination_indices,*,capture_future=None,seal_future=None):
        if type(ticket_id) is not int or not isinstance(destination_indices,dict) or set(destination_indices)!={'kv','mamba'}:
            raise ValueError('ticket and native destination indices required')
        destinations={}
        for kind,values in destination_indices.items():
            values=list(values)
            if any(type(x) is not int or x<0 for x in values):raise ValueError('invalid native host destination index')
            destinations[kind]=sorted(set(values))
        if not destinations['kv'] and not destinations['mamba']:raise ValueError('empty native destination indices')
        frames=tuple(frame_work)
        if not frames or any(not isinstance(f,FrameWork) or f.kind not in ('kv','recurrent') or not callable(f.seal_fn) for f in frames):
            raise ValueError('invalid ticket frames')
        if len({x.spec.key for x in frames})!=len(frames):raise ValueError('duplicate frame key')
        t=_Ticket(ticket_id,frames,destinations,capture_future,seal_future)
        with self._cv:
            if self._closed or self._error is not None or ticket_id in self._tickets:raise ValueError('pipeline closed, failed, or duplicate ticket')
            self.registry.begin_ticket(ticket_id,[f.spec for f in frames]);self._tickets[ticket_id]=t
        # Register callbacks outside _cv: an already-completed Future runs them
        # immediately, and can re-enter ticket state transitions.
        for frame in frames:
            frame.completion.future.add_done_callback(lambda future, frame=frame:self._captured(t,frame,future))
        return TicketAck(t.capture,t.seal)

    def _captured(self,t,frame,future):
        try:
            future.result()
            self.registry.mark_raw_ready(t.ident,frame.spec.key,frame.spec.generation,frame.completion.event)
            self.trace(event='rev15_frame_captured',sequence=t.ident,component=frame.spec.component,
                       representation=frame.spec.metadata.get('representation'),raw_bytes=frame.spec.raw_bytes,
                       staging_bytes=frame.spec.lease.requested)
            with self._cv:
                if t.error is not None:return
                if frame.spec.key in t.seen:raise RuntimeError('duplicate frame capture')
                t.seen.add(frame.spec.key);t.ready+=1
                # Registry owns the original lease; independent encoder ref
                # survives registry failure and reader/owner release races.
                ref=self.pool.retain(frame.spec.lease)
                self._ready.append((t,frame,ref));done=t.ready==len(t.frames)
                if done:t.state='raw_ready'
                self._cv.notify_all()
            if done:
                self.trace(event='rev15_ticket_capture_complete',sequence=t.ident,frames=len(t.frames),
                           destination_counts={k:len(v) for k,v in t.destinations.items()})
                self._settle(t.capture,result={'sequence':t.ident,'frames':len(t.frames),'destination_indices':t.destinations})
        except BaseException as exc:self._fail(t,exc)

    def _dispatch(self):
        try:_bind_cpu(self._dispatcher_affinity)
        except BaseException as exc:
            self._dispatch_error=exc;self._dispatch_started.set();return
        self._dispatch_started.set()
        while True:
            with self._cv:
                while not self._ready and not self._closed:self._cv.wait()
                if not self._ready and self._closed:return
                t,frame,ref=self._ready.popleft()
                failed=t.error is not None
            if failed:
                self.pool.release(ref);continue
            try:
                f=self.workers.submit(frame.kind,frame.spec.lease.size,frame.seal_fn,frame.spec)
            except QueueFull:
                with self._cv:
                    if self._closed or t.error is not None:
                        discard=True
                    else:
                        self._ready.append((t,frame,ref));discard=False;self._cv.wait(.005)
                if discard:self.pool.release(ref)
            except BaseException as exc:
                self.pool.release(ref);self._fail(t,exc)
            else:
                try:
                    self.trace(event='rev15_cpu_job_submitted',sequence=t.ident,job_id=f.rev15_job_id,
                               component=frame.spec.component,kind=frame.kind,staging_bytes=frame.spec.lease.requested)
                except BaseException as exc:
                    self._fail(t,exc)
                finally:
                    f.add_done_callback(lambda future,t=t,frame=frame,ref=ref:self._sealed(t,frame,ref,future))

    def _sealed(self,t,frame,ref,future):
        try:
            stats=future.result()
            self.trace(event='rev15_frame_sealed',sequence=t.ident,job_id=getattr(future,'rev15_job_id',None),component=frame.spec.component,
                       representation=frame.spec.metadata.get('representation'),raw_bytes=frame.spec.raw_bytes,
                       staging_bytes=frame.spec.lease.requested,codec_s=stats.get('kernel_s') if isinstance(stats,dict) else None,
                       crc_s=stats.get('crc_s') if isinstance(stats,dict) else None)
            with self._cv:
                if t.error is not None:return
                t.sealed+=1;done=t.sealed==len(t.frames)
            if done:
                # Native scheduler must observe the complete-capture ticket
                # before its final ACK can become visible; otherwise it can
                # consume the ACK without ever registering the merged nodes.
                # This wait runs only on a background seal callback.
                t.capture.result()
                self.registry.seal_ticket(t.ident,[f.spec.key for f in t.frames])
                self.trace(event='rev15_ticket_seal_complete',sequence=t.ident,frames=len(t.frames))
                with self._cv:t.state='sealed'
                self._settle(t.seal,result=None)
        except BaseException as exc:self._fail(t,exc)
        finally:
            self.pool.release(ref)
            with self._cv:self._cv.notify_all()

    @staticmethod
    def _settle(future, *, result=None, error=None):
        try:
            if error is None:future.set_result(result)
            else:future.set_exception(error)
        except InvalidStateError:
            pass  # Another completion/fail-stop transition won the race.

    def _fail(self,t,error):
        # A consumer can fail after another ticket captures. Fail-stop all
        # unsealed tickets, not just the one whose callback observed the error.
        with self._cv:
            if self._error is not None:return
            # Every failure, including DMA and tracing, linearizes under the
            # same lock as scheduler healthy_guard before source release.
            # No Future callbacks are invoked while either lock is held.
            failure_token=self.workers.fence_failure(error)
            self._error=error
            failed=[]
            for ticket in self._tickets.values():
                if ticket.state not in ('sealed','failed'):
                    ticket.error=error;ticket.state='failed';failed.append(ticket)
            self._cv.notify_all()
        self.pool.poison(error)
        for ticket in failed:
            try:self.registry.fail_ticket(ticket.ident,error,dma_quiescent=False)
            except BaseException as exc:
                try:self.trace(event='rev15_registry_failure',error=repr(exc))
                except BaseException:pass
        self.workers.finish_fence(failure_token)
        for ticket in failed:
            self._settle(ticket.capture,error=error);self._settle(ticket.seal,error=error)
            try:self.trace(event='rev15_ticket_failed',ticket=ticket.ident,error=repr(error))
            except BaseException:pass

    def snapshot(self):
        with self._cv:
            return {'capture_pending':sum(t.state=='capturing' for t in self._tickets.values()),
                    'seal_pending':sum(t.state in ('capturing','raw_ready') for t in self._tickets.values()),
                    'ready_waiting':len(self._ready),'tickets':len(self._tickets),
                    'raw':self.pool.snapshot(),'cpu':self.workers.snapshot(),
                    'transport':self.poller.snapshot(),'admission':self.admission.snapshot()}

    def forget(self,ticket_id):
        self.registry.forget_ticket(ticket_id)
        with self._cv:
            t=self._tickets[ticket_id]
            if t.state not in ('sealed','failed'):raise RuntimeError('ticket not finished')
            del self._tickets[ticket_id]

    def shutdown(self):
        with self._cv:
            self._closed=True;tickets=[t for t in self._tickets.values() if t.state not in ('sealed','failed')];self._cv.notify_all()
        for t in tickets:self._fail(t,RuntimeError('pipeline shutdown with live ticket'))
        self._dispatcher.join();self.workers.shutdown();self.poller.close()

# Runtime integration. v9.install itself remains the responsibility of the
# entrypoint; admission hooks are installed separately after v9.install.
_V9=None
_CONFIG=None
_SHARED={}
_SHARED_LOCK=threading.Lock()


def _device_key(device):
    import torch
    d=torch.device(device)
    if d.type!='cuda':raise ValueError('Rev15 backup requires CUDA')
    return (d.type,torch.cuda.current_device() if d.index is None else d.index)


def shared_for_device(device):
    with _SHARED_LOCK:
        obj=_SHARED.get(_device_key(device))
        if obj is None:raise RuntimeError('Rev15 Backup must be constructed before Restore')
        return obj


def _bind_cpu(cpus):
    if not cpus:return
    import os
    if not hasattr(os,'sched_setaffinity'):raise RuntimeError('thread affinity unavailable')
    os.sched_setaffinity(0,cpus)
    if set(os.sched_getaffinity(0))!=set(cpus):raise RuntimeError('thread affinity mismatch')


class _DeferredEvent:
    """An event-bound Future for registration before the DMA is enqueued."""
    def __init__(self):
        self.future=Future();self.future.set_running_or_notify_cancel();self._lock=threading.Lock();self._event=None
    @property
    def event(self):return self
    def query(self):
        with self._lock:event=self._event
        return event is not None and event.query()
    def synchronize(self):
        with self._lock:event=self._event
        if event is None:raise RuntimeError('DMA event not recorded')
        event.synchronize()
    def link(self,completion):
        with self._lock:
            if self._event is not None:raise RuntimeError('DMA completion already linked')
            self._event=completion.event
        def completed(future):
            try:future.result()
            except BaseException as exc:Pipeline._settle(self.future,error=exc)
            else:Pipeline._settle(self.future,result=None)
        completion.future.add_done_callback(completed)


def _copy_host_frame(source,destination):
    """Copy one complete contiguous Host frame without a Torch intra-op team."""
    if (source.device.type!='cpu' or destination.device.type!='cpu' or
        not source.is_contiguous() or not destination.is_contiguous() or
        source.dtype!=destination.dtype or source.numel()!=destination.numel() or
        source.element_size()!=destination.element_size()):
        raise ValueError('Host frame copy requires equal contiguous CPU buffers')
    size=source.numel()*source.element_size()
    if size<=0:raise ValueError('Host frame copy cannot be empty')
    # ctypes.memmove calls the native C function without holding the GIL;
    # the caller holds all source/destination references and completion fences.
    ctypes.memmove(destination.data_ptr(),source.data_ptr(),size)


class Rev15Backup:
    """Experimental shared CG/CC/GG backup; requires installed admission."""
    def __init__(self,device):
        if _V9 is None or _CONFIG is None:raise RuntimeError('Rev15 pipeline not prepared')
        import os
        import torch
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path
        from rev15_cpu_workers import CodecWorkers
        from rev15_lifecycle import Registry
        from rev15_resources import HostLeasePool
        from rev15_transport import CudaTransport,EventPoller,NativeBatch
        self.v9=_V9;self.config=_CONFIG;self.torch=torch;self.device=torch.device(device)
        self.slab=torch.empty(self.config.raw_pool_bytes,device='cpu',dtype=torch.uint8,pin_memory=True)
        self.pool=HostLeasePool(self.config.raw_pool_bytes)
        # Count the permanently held mirror within the one actual Host slab.
        mirror_size=8*1024**2
        reserved=self.pool.try_reserve_many([mirror_size])
        if reserved is None:raise ValueError('raw pool cannot hold index mirror')
        self._index_lease=reserved[0]
        self.gpu_temp=HostLeasePool(512*1024**2)
        self.scratch_policy=os.environ.get('REV15_GG_PACK_SCRATCH','baseline')
        if self.scratch_policy not in ('baseline','ordered'):
            raise ValueError('invalid GG scratch policy')
        if self.scratch_policy=='ordered' and self.config.mode!='GG':
            raise ValueError('ordered scratch requires GG mode')
        self._scratch_lease=None;self._scratch_geometry=None;self._scratch_stream=None
        self._scratch_lock=threading.RLock();self._scratch_error=None
        self._gpu_wait_count=0;self._gpu_wait_s=0.0;self._gpu_wait_retries=0
        self.gpu_slab=(torch.empty(self.gpu_temp.capacity,device=self.device,dtype=torch.uint8) if self.config.mode=='GG' else None)
        self._gpu_cv=threading.Condition();self._gpu_quarantined=[]
        affinity=self.config.codec_cpus or None
        self.registry=Registry()
        self.workers=CodecWorkers(workers=self.config.cpu_workers,total_codec_threads=self.config.cpu_total_threads,
                                  max_bytes=self.config.raw_pool_bytes,cpu_affinity=affinity)
        self.poller=EventPoller(cpu_affinity=affinity)
        self.pipeline=Pipeline(self.pool,self.workers,self.registry,self.poller,trace=self.v9.trace,cpu_affinity=self.config.codec_cpus)
        self.capture_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='rev15-capture',
                                                 initializer=_bind_cpu,initargs=(self.config.codec_cpus,))
        library=os.environ.get('REV15_TRANSFER_LIB',str(Path(__file__).parent/'build/librev15_transfer.so'))
        if os.path.isfile(library):native=NativeBatch(library)
        elif os.environ.get('REV15_ALLOW_TORCH_FALLBACK')=='1':native=None
        else:raise RuntimeError('Rev15 native D2H library missing; compile before startup')
        self.transport=CudaTransport(torch,self.poller,native)
        self.capture_executor.submit(lambda:None).result(timeout=10)
        self.admission=None;self.sequence=0;self._capture_pending=0;self._state_lock=threading.Lock()
        self._error=None
        with _SHARED_LOCK:
            key=_device_key(device)
            if key in _SHARED:raise RuntimeError('duplicate Rev15 Backup on same device')
            _SHARED[key]=self
        self.v9.trace(event='rev15_gpu_scratch_config',policy=self.scratch_policy,total_backing_bytes=self.gpu_temp.capacity)
        self.v9.trace(event='rev15_backup_installed',mode=self.config.mode,raw_pool_bytes=self.slab.numel(),
                      index_mirror_bytes=mirror_size,gpu_temp_capacity_bytes=self.gpu_temp.capacity,
                      transport='native' if native else 'torch_fallback')

    def bind_scratch_geometry(self,host_group):
        """Reserve one source scratch within the existing 512 MiB GPU slab.

        The sole capture executor uses this only for GPU-encoded K/V/state;
        all encoder kernels and writes to it must stay on one CUDA stream.
        """
        if self.scratch_policy!='ordered':return
        pools=[entry.host_pool for entry in host_group.entry_map.values()]
        kv=[p for p in pools if isinstance(p,self.v9.base.OptimizedMHAHost)]
        mamba=[p for p in pools if isinstance(p,self.v9.base.OptimizedMambaHost)]
        if len(kv)!=1 or len(mamba)!=1:raise RuntimeError('scratch requires Qwen KV/Mamba pools')
        geometry=(kv[0]._page_raw_bytes,mamba[0]._raw_temporal_bytes)
        if geometry!=(8*1024**2,144*1024**2):
            raise RuntimeError('scratch geometry differs from frozen Qwen TP1')
        if self._scratch_geometry is not None:
            if self._scratch_geometry!=geometry:raise RuntimeError('scratch geometry changed')
            return
        if self.gpu_slab is None:raise RuntimeError('ordered scratch backing missing')
        if self.gpu_temp.snapshot()['active_leases']!=0:
            raise RuntimeError('scratch must be reserved before any GPU work')
        size=max(geometry)
        if size%self.gpu_temp.alignment:raise RuntimeError('unaligned scratch geometry')
        lease=self.gpu_temp.try_reserve_many([size])
        if lease is None or len(lease)!=1:raise RuntimeError('scratch reservation failed')
        self._scratch_lease=lease[0];self._scratch_geometry=geometry
        self.v9.trace(event='rev15_gpu_scratch_geometry',policy=self.scratch_policy,
                      kv_raw_bytes=geometry[0],temporal_raw_bytes=geometry[1],
                      scratch_bytes=self._scratch_lease.size,total_backing_bytes=self.gpu_temp.capacity)

    def _check_scratch_stream(self,stream):
        if self._error is not None or self._scratch_error is not None:
            raise RuntimeError('scratch unavailable after failure') from (self._error or self._scratch_error)
        if self._scratch_lease is None:raise RuntimeError('scratch geometry not bound')
        device_index=self.torch.cuda.current_device()
        if stream.device.index!=device_index or self.gpu_slab.device.index!=device_index:
            raise RuntimeError('scratch stream or backing device mismatch')
        key=(device_index,int(stream.cuda_stream))
        if self._scratch_stream is None:self._scratch_stream=(key,stream)
        elif self._scratch_stream[0]!=key:raise RuntimeError('scratch stream changed')

    def host_allocation_bytes(self):return self.slab.numel()*self.slab.element_size()

    def snapshot(self):
        value=self.pipeline.snapshot()
        with self._state_lock:value['capture_pending']+=self._capture_pending
        value['capture_pending_semantics']='conservative sum; may double-count a ticket during enqueue'
        value['raw']=self.pool.snapshot(persistent_leases=(self._index_lease,))
        value['raw_pipeline_active_leases']=value['raw']['transient_active_leases']
        value['raw_pipeline_reserved_bytes']=value['raw']['transient_reserved_bytes']
        value['raw_waiters']=0
        gpu=self.gpu_temp.snapshot(persistent_leases=(() if self._scratch_lease is None else (self._scratch_lease,)))
        gpu['physical_active_leases']=gpu['active_leases']
        gpu['active_leases']=gpu['transient_active_leases']
        gpu['active_leases_semantics']='transient only; physical_active_leases includes persistent scratch'
        gpu['scratch_policy']=self.scratch_policy
        gpu['scratch_reserved_bytes']=gpu['persistent_bytes']
        gpu['dynamic_capacity_bytes']=gpu['capacity_bytes']-gpu['persistent_bytes']
        gpu['wait_count']=self._gpu_wait_count;gpu['wait_retries']=self._gpu_wait_retries;gpu['wait_s']=self._gpu_wait_s
        value['gpu_temp']=gpu
        value['host_allocation_bytes']=self.host_allocation_bytes()
        value['gpu_slab_allocated_bytes']=0 if self.gpu_slab is None else self.gpu_slab.numel()
        return value

    def submit(self,engine,transfers):
        from sglang.srt.mem_cache.l2_transfer import TransferCompletion
        if self.admission is None:raise RuntimeError('Rev15 admission adapter not installed')
        if self._error is not None:raise RuntimeError('Rev15 backup failed') from self._error
        # claim_transfers checks exact destination identities before any new
        # device work; ownership of every claimed lease transfers here.
        try:
            claims,destinations=self.admission.claim_transfers(engine,transfers)
        except BaseException as exc:
            self._fail_before_registry({},exc)
            raise
        try:
            if not claims:raise RuntimeError('empty Rev15 merged transfer claim')
            engine.rev15_registry=self.registry;engine.rev15_workers=self.workers
            producer=self.v9.event();capture=Future();seal=Future()
            capture.set_running_or_notify_cancel();seal.set_running_or_notify_cancel()
            sequence=self.sequence;self.sequence+=1
            # Trace before scheduling: a logging error cannot orphan an active
            # capture while pretending no submission was accepted.
            self.v9.trace(event='rev9_backup_submitted',mode=self.config.mode,rev15=True,sequence=sequence)
            with self._state_lock:self._capture_pending+=1
            try:self.capture_executor.submit(self._capture,engine,transfers,claims,destinations,producer,sequence,capture,seal)
            except BaseException:
                with self._state_lock:self._capture_pending-=1
                raise
            return TransferCompletion(producer,TicketAck(capture,seal),False)
        except BaseException as exc:
            self._fail_before_registry(claims,exc)
            raise

    def _fail_before_registry(self,claims,error):
        # Native admission may already be committed; prevent early source
        # release for every ticket before any potentially slow cleanup.
        failure_token=self.workers.fence_failure(error)
        self._error=error;self.pool.poison(error);self.gpu_temp.poison(error)
        for claim in claims.values():
            try:self.pool.quarantine(claim.lease,error);self.pool.release(claim.lease)
            except BaseException:pass
        with self.pipeline._cv:existing=next((x for x in self.pipeline._tickets.values() if x.state not in ('sealed','failed')),None)
        if existing is not None:self.pipeline._fail(existing,error)
        self.workers.finish_fence(failure_token)

    def _indices(self,stream,device_indices):
        if not device_indices.is_cuda:return device_indices.tolist()
        if device_indices.ndim!=1 or not device_indices.is_contiguous():raise ValueError('unsupported source index tensor')
        nbytes=device_indices.numel()*device_indices.element_size()
        if nbytes>self._index_lease.requested:raise ValueError('index mirror capacity exceeded')
        target=self.slab[self._index_lease.offset:self._index_lease.offset+nbytes].view(device_indices.dtype)
        from rev15_transport import CopySpan
        start=time.monotonic()
        try:
            completion=self.transport.enqueue(stream,[CopySpan(device_indices,target)])
            completion.future.result(timeout=60)
        except BaseException as exc:
            # This persistent mirror must never be reused after unknown DMA.
            self.pool.quarantine(self._index_lease,exc)
            raise
        self.v9.trace(event='rev15_index_mirror',index_bytes=nbytes,wait_ms=(time.monotonic()-start)*1000,**completion.metrics)
        return target.tolist()

    def _seal_frame(self,bundle,work):
        spec,pool,group=work
        if group.code:
            if self.config.mode=='GG':
                # GPU output lives in the staging lease, not the persistent
                # frame. Copy its payload before computing CRC/header.
                _copy_host_frame(spec.raw,spec.sealed)
                return bundle.seal_many(pool,[(spec.sealed.data_ptr(),group.raw_bytes,group.code)])
            return bundle.encode_many(pool,[(spec.raw.data_ptr(),spec.sealed.data_ptr(),group.raw_bytes,group.code)])
        _copy_host_frame(spec.raw,spec.sealed)
        return None

    def _reserve_gpu_temp(self,sizes,*,sequence=None,component=None):
        needed=sum(((n+self.gpu_temp.alignment-1)//self.gpu_temp.alignment)*self.gpu_temp.alignment for n in sizes)
        persistent=0 if self._scratch_lease is None else self._scratch_lease.size
        if needed>self.gpu_temp.capacity-persistent:raise ValueError('one frame exceeds dynamic GPU temporary cap')
        waited_at=None;retries=0
        with self._gpu_cv:
            while True:
                if self._error is not None or self._scratch_error is not None:
                    raise RuntimeError('Rev15 GPU temporary pool failed') from (self._error or self._scratch_error)
                reservation=self.gpu_temp.try_reserve_many(sizes)
                if reservation is not None:break
                if waited_at is None:waited_at=time.monotonic()
                retries+=1;self._gpu_cv.wait(.005)
        if waited_at is not None:
            duration=time.monotonic()-waited_at
            self._gpu_wait_count+=1;self._gpu_wait_retries+=retries;self._gpu_wait_s+=duration
            try:
                self.v9.trace(event='rev15_gpu_temp_wait',sequence=sequence,component=component,
                              wait_s=duration,retries=retries,requested_bytes=needed,policy=self.scratch_policy)
            except BaseException:
                # Observation cannot strand already reserved device leases.
                pass
        return reservation

    def _enqueue_frame(self,stream,group,index_values,frame_index,stage,*,sequence=None,component=None):
        from rev15_transport import CopySpan,plan_raw_frame
        start=frame_index*group.page_size;ids=index_values[start:start+group.page_size]
        if len(ids)!=group.page_size or any(type(x) is not int or x<0 for x in ids):raise ValueError('invalid device/source frame indices')
        if len(group.layers) == 0 or any(layer.device.type!='cuda' or layer.dtype!=group.dtype or
                                   layer.ndim<1 or max(ids)>=layer.shape[0] for layer in group.layers):
            raise ValueError('invalid GPU source frame')
        gpu_encode=self.config.mode=='GG' and bool(group.code)
        pack_fallback=not gpu_encode and any(not layer.is_contiguous() for layer in group.layers)
        if not gpu_encode and not pack_fallback:
            completion=self.transport.enqueue(stream,plan_raw_frame(group.layers,ids,stage))
            completion.metrics.update({'pack_fallback':False,'gpu_pack_bytes':0})
            return completion,None
        # GG always packs for the GPU codec. CG/CC lazily allocate this bounded
        # slab only when a strided source requires a real pack fallback.
        if self.gpu_slab is None:
            self.gpu_slab=self.torch.empty(self.gpu_temp.capacity,device=self.device,dtype=self.torch.uint8)
            self.v9.trace(event='rev15_gpu_slab_allocated',bytes=self.gpu_slab.numel(),reason='strided_pack_fallback')
        index_source=group.device_indices[start:start+group.page_size]
        cpu_indices=not index_source.is_cuda
        if index_source.dtype not in (self.torch.int32,self.torch.int64):raise ValueError('unsupported GPU pack index dtype')
        index_nbytes=index_source.numel()*index_source.element_size()
        shared_raw=gpu_encode and self.scratch_policy=='ordered'
        if shared_raw:
            self._check_scratch_stream(stream)
            if group.raw_bytes not in self._scratch_geometry:
                raise RuntimeError('scratch source frame violates frozen geometry')
            if group.raw_bytes>self._scratch_lease.requested:
                raise RuntimeError('scratch source frame exceeds reservation')
        sizes=[] if shared_raw else [group.raw_bytes]
        if gpu_encode:sizes.append(stage.numel()*stage.element_size())
        if cpu_indices:sizes.append(index_nbytes)
        temps=self._reserve_gpu_temp(sizes,sequence=sequence,component=component)
        try:
            # Linearize ordered scratch use against an already recorded worker
            # failure. Do not hold this guard while waiting for GPU capacity.
            guard=self.workers.healthy_guard() if shared_raw else nullcontext()
            scratch_guard=self._scratch_lock if shared_raw else nullcontext()
            with scratch_guard, guard:
                if shared_raw:
                    # This frame is admitted before any later worker failure.
                    # Its leases and backing remain alive until its DMA fence.
                    self._check_scratch_stream(stream)
            with self.torch.cuda.stream(stream):
                if cpu_indices:
                    # CPU producer indices are copied into a bounded GPU-slab
                    # lease. Retain their source until the frame D2H event.
                    idx_lease=temps[-1]
                    indices=self.gpu_slab[idx_lease.offset:idx_lease.offset+index_nbytes].view(index_source.dtype)
                    indices.copy_(index_source,non_blocking=True)
                else:indices=index_source
                raw_lease=self._scratch_lease if shared_raw else temps[0]
                raw=self.gpu_slab[raw_lease.offset:raw_lease.offset+group.raw_bytes].view(group.dtype).view(1,-1)
                flat=raw.view(-1);offset=0
                for layer in group.layers:
                    count=group.page_size*(layer.numel()//layer.shape[0])
                    target=flat.narrow(0,offset,count).view(group.page_size,*layer.shape[1:])
                    self.torch.index_select(layer,0,indices,out=target)
                    offset+=count
                if offset!=flat.numel():raise ValueError('GPU pack shape mismatch')
                if gpu_encode:
                    encoded_lease=temps[0] if shared_raw else temps[1]
                    encoded=self.gpu_slab[encoded_lease.offset:encoded_lease.offset+stage.numel()].view(1,-1)
                    self.v9.base.gpu4.encode_batch(raw,encoded)
                    source=encoded.view(-1)
                else:source=raw.view(-1)
                completion=self.transport.enqueue(stream,[CopySpan(source,stage)])
            completion.metrics.update({'pack_fallback':pack_fallback,'gpu_pack_bytes':group.raw_bytes,
                                       'gpu_index_copy_bytes':index_nbytes if cpu_indices else 0})
            def release_gpu(future,leases=temps,index_owner=index_source):
                try:future.result()
                except BaseException as exc:
                    if shared_raw:
                        # A failed event cannot establish GPU quiescence. Keep
                        # the persistent slab and prevent any further reuse.
                        with self._scratch_lock:
                            self._scratch_error=exc
                            self.gpu_temp.poison(exc)
                    for lease in leases:self.gpu_temp.quarantine(lease,exc);self.gpu_temp.release(lease)
                else:
                    for lease in leases:self.gpu_temp.release(lease)
                with self._gpu_cv:self._gpu_cv.notify_all()
            completion.future.add_done_callback(release_gpu)
            return completion,temps
        except BaseException as exc:
            # A failed submission may already have work in flight; keep the
            # single GPU slab alive and the affected regions quarantined.
            for lease in temps:self.gpu_temp.quarantine(lease,exc);self.gpu_temp.release(lease)
            raise

    def _capture(self,engine,transfers,claims,destinations,producer,sequence,capture,seal):
        from rev15_lifecycle import FrameSpec
        plan=[];registered=False
        try:
            if self._error is not None or self.pipeline._error is not None:
                raise RuntimeError('Rev15 pipeline failed before capture started')
            stream=engine.device_to_host_stream
            with self.torch.cuda.device(self.device),self.torch.cuda.stream(stream):
                stream.wait_event(producer)
                prepared=engine._prepare_transfers(transfers)
                for transfer in prepared:
                    if transfer.device_indices.is_cuda:transfer.device_indices.record_stream(stream)
                    values=self._indices(stream,transfer.device_indices)
                    for group in self.v9.rows_for(transfer.host_pool,transfer.host_indices,transfer.device_pool,transfer.device_indices):
                        for i,slot in enumerate(group.slots):
                            key=(id(transfer.host_pool),group.host[slot].data_ptr())
                            claim=claims.get(key)
                            if claim is None:raise RuntimeError('frame absent from claimed reservation')
                            nbytes=claim.staging_bytes
                            if nbytes>claim.lease.requested:raise RuntimeError('staging size exceeds reservation')
                            dtype=self.torch.uint8 if self.config.mode=='GG' and group.code else group.dtype
                            raw=self.slab[claim.lease.offset:claim.lease.offset+nbytes].view(dtype)
                            expected=group.host[slot].numel()*group.host[slot].element_size() if self.config.mode=='GG' and group.code else group.raw_bytes
                            if nbytes!=expected:raise RuntimeError('reservation/frame size mismatch')
                            representation='encoded_unsealed' if self.config.mode=='GG' and group.code else 'raw_exact'
                            metadata={'representation':representation,'dtype':str(dtype),'layout':'layer_major',
                                      'layers':len(group.layers),'page_size':group.page_size}
                            component={'K':'k','V':'v','MAMBA':'temporal','CONV':'conv'}.get(claim.component)
                            if component is None:raise RuntimeError('unsupported claimed component')
                            spec=FrameSpec(key,self.registry.next_generation(key),component,self.pool,claim.lease,raw,
                                           group.host[slot],group.raw_bytes,metadata)
                            plan.append((spec,transfer.host_pool,group,values,i,_DeferredEvent()))
                if len(plan)!=len(claims) or {x[0].key for x in plan}!=set(claims):
                    raise RuntimeError('claimed frame coverage differs from merged transfer')
                frames=[FrameWork(spec,proxy,'kv' if spec.component in ('k','v') else 'recurrent',
                                  lambda bundle,ignored,spec=spec,pool=pool,group=group:self._seal_frame(bundle,(spec,pool,group)))
                        for spec,pool,group,values,i,proxy in plan]
                self.pipeline.track(sequence,frames,destinations,capture_future=capture,seal_future=seal)
                registered=True
                for spec,pool,group,values,i,proxy in plan:
                    if self._error is not None or self.pipeline._error is not None:
                        raise RuntimeError('Rev15 pipeline failed while issuing DMA')
                    completion,_=self._enqueue_frame(stream,group,values,i,spec.raw,sequence=sequence,component=spec.component)
                    self.v9.trace(event='rev15_frame_enqueued',sequence=sequence,component=spec.component,
                                  representation=spec.metadata['representation'],raw_bytes=group.raw_bytes,
                                  staging_bytes=spec.raw.numel()*spec.raw.element_size(),**completion.metrics)
                    proxy.link(completion)
        except BaseException as exc:
            if registered:
                with self.pipeline._cv:t=self.pipeline._tickets.get(sequence)
                if t is not None:self.pipeline._fail(t,exc)
                self._error=exc
            else:self._fail_before_registry(claims,exc)
            Pipeline._settle(capture,error=exc);Pipeline._settle(seal,error=exc)
        finally:
            with self._state_lock:self._capture_pending-=1


def prepare(v9,config):
    """Install Backup class only; caller invokes v9.install exactly once."""
    global _V9,_CONFIG
    if _V9 is not None:raise RuntimeError('Rev15 pipeline already prepared')
    if config.mode not in ('GG','CG','CC') or v9.MODE!=config.mode:raise ValueError('Rev15 mode mismatch')
    _V9=v9;_CONFIG=config;v9.Backup=Rev15Backup


def install_admission():
    if _V9 is None:raise RuntimeError('prepare and v9.install must precede admission')
    from rev15_admission import install
    return install(_V9,_CONFIG)
