"""Frame-scoped restore plans and operation-local storage dependencies.

A ``raw_exact`` CG/CC frame restores the captured original values. A later
``int4`` frame restores the lossy encoded representation; these are not
bit-identical and must be measured separately. GG ``encoded_unsealed`` is not
raw and must wait locally for the ticket's sealed, CRC-verifiable frame.

The scheduler must acquire a native Host receipt before preparing a plan and
hold it through the actual H2D completion event. This module never mutates the
radix tree or launches DMA; cancellation after enqueue requires a real fence or
quarantine. All verification work uses the caller's shared CPU workers.
"""
from concurrent.futures import Future
from dataclasses import dataclass, replace
from threading import RLock
from rev15_lifecycle import NotReady,UnknownFrame


@dataclass(frozen=True)
class FrameRequest:
    key: object
    component: str
    pool: object
    sealed: object
    raw_bytes: int
    code: int
    metadata: object = None
    cpu_decoded: object = None


@dataclass(frozen=True)
class FrameSource:
    key: object
    representation: str
    value: object
    request: FrameRequest
    lease: object = None


def _check_sealed(bundle,items,mode):
    groups={}
    for r in items:
        if r.code:
            ptr=r.sealed.data_ptr()
            if mode=='CC':
                if r.cpu_decoded is None:raise ValueError('CC sealed restore requires budgeted CPU output')
                entry=(ptr,r.cpu_decoded.data_ptr(),r.raw_bytes,r.code)
            else:entry=(ptr,r.raw_bytes,r.code)
            groups.setdefault(r.pool,[]).append(entry)
    for pool,checks in groups.items():
        if mode=='CC':bundle.decode_many(pool,checks) # includes header+CRC validation
        else:bundle.check_many(pool,checks)
    return True


class RestorePlan:
    def __init__(self,sources,verification,host_guard,emit):
        self.sources=tuple(sources);self.verification=verification
        self.host_guard=host_guard;self.emit=emit;self.started=False;self.done=False;self.context={}

    def ready(self):
        if not self.verification.done():return False
        self.verification.result()
        return True

    def begin_dma(self):
        if self.done or self.started:raise RuntimeError('restore DMA already started or released')
        if not self.ready():raise NotReady('restore CRC preparation incomplete')
        # Set this first: even a partial reader transition must follow the
        # conservative quarantine path if a later transition raises.
        self.started=True
        for s in self.sources:
            if s.lease is not None:s.lease.begin_dma()
        # Capture IDs identify source tickets, not request or GPU-slot IDs.
        from collections import Counter
        counts=Counter((s.representation,s.lease.ticket_id if s.lease is not None else None,
                        s.lease.source if s.lease is not None else 'untracked_sealed') for s in self.sources)
        groups=[{'representation':rep,'capture_sequence':seq,'source_state':state,'frames':n}
                for (rep,seq,state),n in sorted(counts.items(),key=lambda x:(x[0][0],str(x[0][1]),x[0][2]))]
        self.emit(event='rev15_restore_representation',**self.context,source_groups=groups,
                  crc_verified_frames=sum(s.representation in ('int4','int4_decoded_cpu') for s in self.sources))

    def complete_dma(self,event):
        if self.done or not self.started:raise RuntimeError('restore DMA was not started')
        if event is None or not callable(getattr(event,'query',None)) or not callable(getattr(event,'synchronize',None)):
            raise ValueError('queryable H2D completion event required')
        try:
            if not event.query():raise NotReady('restore H2D is still active')
            event.synchronize()
        except NotReady:raise
        except BaseException as exc:
            self.quarantine_dma(exc)
            raise
        for s in self.sources:
            if s.lease is not None:s.lease.release_after(event)
        self.sources=();self.host_guard.release();self.done=True
        self.emit(event='rev15_restore_h2d_complete',**self.context)

    def cancel_before_dma(self):
        if self.done or self.started:raise RuntimeError('cannot cancel a launched restore without a DMA fence')
        if not self.verification.done():
            if not self.verification.cancel():raise NotReady('restore verification still uses Host frames')
        # The verification may have failed; the Host receipt still must be
        # released after all workers have actually stopped.
        for s in self.sources:
            if s.lease is not None:s.lease.release_without_dma()
        self.sources=();self.host_guard.release();self.done=True

    def quarantine_dma(self,error):
        if self.done or not self.started:raise RuntimeError('no active restore DMA')
        for s in self.sources:
            if s.lease is not None and not s.lease._released:s.lease.quarantine(error)
        # Do not release the native Host receipt: unknown DMA may still read it.
        self.emit(event='rev15_restore_dma_quarantined',error=type(error).__name__)


class PermanentRestoreOversize(RuntimeError):
    """One complete validation job cannot fit the worker's static quota."""
    def __init__(self, job_bytes, class_limit_bytes):
        self.job_bytes = job_bytes
        self.class_limit_bytes = class_limit_bytes
        super().__init__(f'restore verification bytes={job_bytes} class_limit={class_limit_bytes}')


def _tensor_bytes(tensor):
    """Charge physical bytes touched, not the decoded size of encoded input."""
    count, width = tensor.numel(), tensor.element_size()
    if type(count) is not int or type(width) is not int or count <= 0 or width <= 0:
        raise ValueError('invalid restore frame byte geometry')
    return count * width


def _verification_costs(requests, mode):
    encoded_bytes = sum(_tensor_bytes(r.sealed) for r in requests)
    decoded_bytes = 0
    if mode == 'CC':
        # CC validates and materializes a raw destination; its output remains
        # separately subject to the existing pinned-memory restoration cap.
        for request in requests:
            if request.cpu_decoded is None:
                raise ValueError('CC decoded output missing')
            output_bytes = _tensor_bytes(request.cpu_decoded)
            if output_bytes != request.raw_bytes:
                raise ValueError('CC decoded output size mismatch')
            decoded_bytes += output_bytes
    return encoded_bytes, decoded_bytes


def _verification_cost(requests, mode):
    encoded_bytes, decoded_bytes = _verification_costs(requests, mode)
    return encoded_bytes + decoded_bytes


def _verification_waves(requests, mode, limit):
    wave = []
    used = 0
    for request in requests:
        size = _verification_cost((request,), mode)
        if size > limit:
            raise PermanentRestoreOversize(size, limit)
        if used + size > limit:
            yield used, tuple(wave)
            wave = []
            used = 0
        wave.append(request)
        used += size
    if wave:
        yield used, tuple(wave)



def _verification_shards(requests, mode, max_shards):
    """Balance complete frames, retaining exact encoded plus output charges."""
    if type(max_shards) is not int or max_shards < 1:
        raise ValueError('positive verification shard count required')
    requests = tuple(requests)
    if not requests:
        return ()
    count = min(max_shards, len(requests))
    buckets = [[] for _ in range(count)]
    costs = [0] * count
    weighted = [(_verification_cost((request,), mode), index, request)
                for index, request in enumerate(requests)]
    for cost, index, request in sorted(weighted, key=lambda item: (-item[0], item[1])):
        target = min(range(count), key=lambda slot: (costs[slot], slot))
        buckets[target].append((index, request))
        costs[target] += cost
    return tuple((cost, tuple(request for _, request in sorted(bucket)))
                 for cost, bucket in zip(costs, buckets))


def _join_verification(children):
    """An uncancellable barrier: an error does not release sibling readers."""
    children = tuple(children)
    joined = Future()
    # RestorePlan.cancel_before_dma must not cancel just this wrapper while
    # any child still owns its input/output. Individual children are private.
    joined.set_running_or_notify_cancel()
    joined.rev15_job_ids = tuple(getattr(child, 'rev15_job_id', None)
                                for child in children)
    if not children:
        joined.set_result(True)
        return joined
    lock = RLock()
    state = {'remaining': len(children), 'error': None}

    def finished(child):
        error = None
        try:
            child.result()
        except BaseException as exc:
            error = exc
        with lock:
            if error is not None and state['error'] is None:
                state['error'] = error
            state['remaining'] -= 1
            last = state['remaining'] == 0
            first_error = state['error']
        if last:
            if first_error is None:
                joined.set_result(True)
            else:
                joined.set_exception(first_error)

    try:
        for child in children:
            child.add_done_callback(finished)
    except BaseException:
        # Registration is normally nonthrowing. If setup itself fails, never
        # unwind the plan's leases until every already-submitted reader stops.
        for child in children:
            try:
                child.result()
            except BaseException:
                pass
        raise
    return joined


class RestoreResolver:
    def __init__(self,registry,workers,is_pending,mode,emit=lambda **kw:None,decoded_factory=None,context=None,parallel_cc=False):
        if mode not in ('CG','CC','GG'):raise ValueError('unsupported codec mode')
        self.registry=registry;self.workers=workers;self.is_pending=is_pending;self.mode=mode;self.emit=emit;self.decoded_factory=decoded_factory
        self.context=dict(context or {})
        if type(parallel_cc) is not bool or (parallel_cc and mode!='CC'):
            raise ValueError('parallel CPU restore requires CC and an explicit boolean')
        self.parallel_cc=parallel_cc

    def _sealed_source(self,r,lease=None):
        if not r.code:return FrameSource(r.key,'raw_exact',r.sealed,r,lease)
        if self.mode=='CC':
            if r.cpu_decoded is None:
                if not callable(self.decoded_factory):raise ValueError('CC requires pinned budgeted decoded output')
                r=replace(r,cpu_decoded=self.decoded_factory(r))
            return FrameSource(r.key,'int4_decoded_cpu',r.cpu_decoded,r,lease)
        return FrameSource(r.key,'int4',r.sealed,r,lease)

    def prepare(self,requests,host_guard,*,bounded=False):
        """Acquire a complete frame set and queue shared-budget CRC checks.

        ``is_pending(key)`` must return exact True/False; None means the caller
        cannot prove the frame is outside an unregistered in-flight backup.
        A non-None Host guard must already protect every node in the plan.
        On error the caller retains ownership of the Host guard.
        """
        requests=tuple(requests)
        if not requests or host_guard is None or not callable(getattr(host_guard,'release',None)):
            raise ValueError('complete frame set and native Host guard required')
        if len({r.key for r in requests})!=len(requests):raise ValueError('duplicate requested frame')
        sources=[]
        try:
            for r in requests:
                if not isinstance(r,FrameRequest) or type(r.raw_bytes) is not int or r.raw_bytes<=0:raise ValueError('invalid frame request')
                try:lease=self.registry.acquire_many([r.key])[0]
                except UnknownFrame:
                    pending=self.is_pending(r.key)
                    if pending is not False:raise NotReady('frame ownership unknown or pending')
                    sources.append(self._sealed_source(r));continue
                if lease.source=='raw':
                    metadata=lease.metadata if isinstance(lease.metadata,dict) else {}
                    rep=metadata.get('representation')
                    if rep=='encoded_unsealed':
                        lease.release_without_dma()
                        raise NotReady('requested GG frame is not sealed')
                    if rep!='raw_exact':
                        lease.release_without_dma()
                        raise NotReady('unknown capture representation')
                    sources.append(FrameSource(r.key,'raw_exact',lease.value,r,lease))
                else:
                    a=getattr(lease.value,'data_ptr',None);b=getattr(r.sealed,'data_ptr',None)
                    same=(a()==b()) if callable(a) and callable(b) else lease.value is r.sealed
                    if not same:
                        lease.release_without_dma()
                        raise ValueError('registry and native sealed destination differ')
                    try:sources.append(self._sealed_source(r,lease))
                    except BaseException:
                        lease.release_without_dma()
                        raise
            encoded=[s.request for s in sources if s.representation in ('int4','int4_decoded_cpu')]
            if encoded:
                encoded_bytes,decoded_bytes=_verification_costs(encoded,self.mode)
                nbytes=encoded_bytes+decoded_bytes
                # A job larger than an empty class can ever admit is not
                # transient backpressure. Return through the native bypass
                # path instead of permanently retrying an impossible job.
                class_limit=self.workers.max_bytes-self.workers.backup_reserved_bytes
                if nbytes>class_limit and bounded and self.mode=='GG':
                    # Complete each CRC batch before submitting the next one.
                    # This runs on the existing restore preparation thread.
                    for cost,frames in _verification_waves(encoded,self.mode,class_limit):
                        self.workers.submit('restore',cost,_check_sealed,frames,self.mode).result()
                        self.emit(event='osdi_restore_wave_verified',job_bytes=cost,
                                  class_limit_bytes=class_limit,frame_count=len(frames),
                                  **self.context)
                    future=Future();future.set_result(True)
                    return RestorePlan(sources,future,host_guard,self.emit)
                if nbytes>class_limit:
                    raise PermanentRestoreOversize(nbytes,class_limit)
                shards=((nbytes,tuple(encoded)),)
                if self.parallel_cc:
                    max_shards=min(self.workers.worker_count,
                                   self.workers.max_jobs-self.workers.backup_reserved_jobs)
                    shards=_verification_shards(encoded,self.mode,max_shards)
                if len(shards)==1:
                    future=self.workers.submit('restore',nbytes,_check_sealed,encoded,self.mode)
                else:
                    specs=tuple((cost,_check_sealed,(frames,self.mode),{})
                                for cost,frames in shards)
                    children=self.workers.submit_many('restore',specs)
                    future=_join_verification(children)
                # Submission transferred frame-read ownership to the worker;
                # telemetry must never unwind leases while it is running.
                try:
                    self.emit(event='rev15_restore_verification_submitted',
                              mode=self.mode,encoded_input_bytes=encoded_bytes,
                              cc_output_bytes=decoded_bytes,job_bytes=nbytes,
                              class_limit_bytes=class_limit,frame_count=len(encoded),
                              worker_job_id=getattr(future,'rev15_job_id',None),
                              worker_job_ids=getattr(future,'rev15_job_ids',(getattr(future,'rev15_job_id',None),)),
                              parallel_shards=len(shards),shard_bytes=[cost for cost,_ in shards],
                              **self.context)
                except BaseException:
                    pass
            else:
                future=Future();future.set_result(True)
            return RestorePlan(sources,future,host_guard,self.emit)
        except BaseException:
            for source in reversed(sources):
                if source.lease is not None:source.lease.release_without_dma()
            raise


class DependencyIndex:
    """Scheduler-thread node/frame conflicts; an unknown relation defers only that operation."""
    def __init__(self):self._lock=RLock();self._pending={}
    def add(self,ticket,nodes,frames):
        nodes=frozenset(nodes);frames=frozenset(frames)
        if not nodes or not frames:raise ValueError('pending ticket requires node and frame identity')
        with self._lock:
            if ticket in self._pending:raise ValueError('duplicate dependency ticket')
            self._pending[ticket]=(nodes,frames)
    def split(self,ticket,old_node,new_nodes):
        with self._lock:
            nodes,frames=self._pending[ticket];new_nodes=frozenset(new_nodes)
            if old_node not in nodes or not new_nodes:raise ValueError('unknown split or empty replacement')
            self._pending[ticket]=((nodes-{old_node})|new_nodes,frames)
    def remove(self,ticket):
        with self._lock:del self._pending[ticket]
    def classify(self,nodes,frames,*,ancestry_complete):
        """Only return clear with proven complete tree relation + frame set."""
        if type(ancestry_complete) is not bool:raise ValueError('ancestry completeness must be explicit')
        nodes=frozenset(nodes);frames=frozenset(frames)
        with self._lock:
            if not self._pending:return 'clear',()
            hits=tuple(ticket for ticket,(n,f) in self._pending.items() if nodes&n or frames&f)
            if hits:return 'defer_conflict',hits
            if not ancestry_complete or not (nodes or frames):return 'defer_unknown',()
            return 'clear',()


class _Collected(dict):
    def __init__(self,*args,pending,complete,**kwargs):
        super().__init__(*args,**kwargs);self.pending=pending;self.complete=complete


class _Prepared(dict):
    def __init__(self,*args,plan,guard,**kwargs):
        super().__init__(*args,**kwargs);self.plan=plan;self.guard=guard


class _AccountingGuard:
    """Native Rev9 ticket owns actual Host receipt; this tracks CC temp bytes."""
    def __init__(self,owner):self.owner=owner;self.bytes=0;self.released=False;self.finalized=False
    def allocate(self,request,dtype):
        n=request.raw_bytes
        with self.owner._rev15_lock:
            if self.owner._rev15_temp_bytes+n>self.owner._rev15_temp_cap:raise NotReady('CC restore physical budget exhausted')
            self.owner._rev15_temp_bytes+=n;self.owner._rev15_temp_peak=max(self.owner._rev15_temp_peak,self.owner._rev15_temp_bytes);self.bytes+=n
        try:
            return self.owner._rev15_torch.empty(n//dtype.itemsize,dtype=dtype,pin_memory=True)
        except BaseException:
            with self.owner._rev15_lock:self.owner._rev15_temp_bytes-=n;self.bytes-=n
            raise
    def release(self):
        if self.released:raise RuntimeError('temporary guard released twice')
        self.released=True
    def finalize(self):
        if self.finalized:raise RuntimeError('temporary accounting released twice')
        with self.owner._rev15_lock:
            self.owner._rev15_temp_bytes-=self.bytes
            if self.owner._rev15_temp_bytes<0:raise RuntimeError('temporary restore bytes underflow')
        self.finalized=True


def _pending_snapshot(tree,v9):
    """Capture exact native Host identities, independent of hashes and residency.

    Call on the scheduler thread and never cache across tree mutations. The
    private binding explicitly reports unsupported component schemas; missing
    metadata or stale nodes mean unknown, never absence of a pending frame.
    """
    pending=set();complete=True
    group=tree.cache_controller.mem_pool_host
    try:
        nodes={node for item in tree.ongoing_write_through.values()
               for node in (list(item.publish_node_ids)+[item.node_id])}
        getter=tree.tree_core._binding.rev15_pending_host_frames
        for node in nodes:
            frames=getter(node)
            if not isinstance(frames,tuple) or len(frames)!=2 or all(x is None for x in frames):
                raise ValueError('unsupported or empty pending node Host snapshot')
            for name,indices in zip(('kv','mamba'),frames):
                if indices is None:continue
                pool=group.entry_map[next(k for k in group.entry_map if getattr(k,'value',k)==name)].host_pool
                for rows in v9.rows_for(pool,indices):
                    pending.update((id(pool),v9.frame_key(rows,slot)) for slot in rows.slots)
    except Exception:complete=False
    return pending,complete


def prepare(v9,config):
    """Install the frame-aware Restore subclass before ``v9.install()``.

    Depends on ``rev15_pipeline.shared_for_device(device)`` and an integrated
    native lifecycle coordinator. Fails closed if either ownership source is
    unavailable; no raw or unverified compressed fallback is permitted.
    """
    if getattr(v9,'_rev15_restore_prepared',False):raise RuntimeError('Rev15 Restore already prepared')
    import os
    gpu_setting=os.environ.get('REV15_RESTORE_GPU_CREDIT_MB','0')
    tp2 = os.environ.get('OSDI_TP_STORAGE_SIZE') in ('2', '8')
    explicit_gpu_credit = os.environ.get('OSDI_RESTORE_CREDIT_MIB', '896' if tp2 else '1792')
    if gpu_setting not in ('0', explicit_gpu_credit):
        raise ValueError('restore GPU credit disagrees with the sealed TP width')
    independent_gpu_credit = gpu_setting == explicit_gpu_credit
    if independent_gpu_credit and config.mode not in ('GG','CG'):
        raise ValueError('independent GPU restore credit control requires GG or CG')
    parallel_setting=os.environ.get('REV15_CC_RESTORE_PARALLEL','0')
    if parallel_setting not in ('0','1'):
        raise ValueError('REV15_CC_RESTORE_PARALLEL must be 0 or 1')
    parallel_cc=parallel_setting=='1'
    if parallel_cc and config.mode!='CC':
        raise ValueError('parallel CPU restore requires CC')
    v9.trace(event='rev15_cpu_restore_parallel_policy',mode=config.mode,
             enabled=parallel_cc,max_shards=config.cpu_workers if parallel_cc else 1,
             total_codec_threads=config.cpu_total_threads)
    gpu_credit_bytes=int(gpu_setting)*1024**2 if independent_gpu_credit else config.restore_bytes
    wave_setting=os.environ.get('OSDI_RESTORE_OVERSIZE_WAVES','0')
    if wave_setting not in ('0','1') or (wave_setting=='1' and (config.mode!='GG' or not independent_gpu_credit)):
        raise ValueError('bounded oversize restore requires GG and its frozen independent GPU credit')
    oversize_waves=wave_setting=='1'
    ordinary_batch_direct=os.environ.get('OSDI_ORDINARY_BATCH_DIRECT', '0') == '1'
    if ordinary_batch_direct:
        from native_batch_bounded import PackedKV, pack_hq_kv
    window_bytes=int(os.environ.get('OSDI_RESTORE_WAVE_MIB', '128' if tp2 else '256'))*1024**2
    if oversize_waves:
        from restore_waves import upload_waves
        v9.trace(event='osdi_restore_waves_ready',gpu_credit_cap_bytes=gpu_credit_bytes,
                 window_bytes=window_bytes,exclusive_gpu_credit=True)
    v9.trace(event='rev15_restore_gpu_credit_policy',mode=config.mode,enabled=independent_gpu_credit,
             host_restore_reservation_bytes=config.restore_bytes,gpu_credit_cap_bytes=gpu_credit_bytes)
    Native=v9.Restore
    import torch
    from rev15_pipeline import shared_for_device
    class Restore(Native):
        def __init__(self,device):
            super().__init__(device)
            # Rev9 constructs this executor lazily; replace it before any job
            # starts so preparation does not inherit foreground CPU affinity.
            from concurrent.futures import ThreadPoolExecutor
            from rev15_pipeline import _bind_cpu
            self.executor.shutdown(wait=True)
            self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='rev15-restore',
                                               initializer=_bind_cpu,initargs=(__import__('tp2_storage').codec_cpus(config.codec_cpus),))
            self._rev15_torch=torch;self._rev15_lock=RLock();self._rev15_temp_bytes=0;self._rev15_temp_peak=0
            self._rev15_temp_cap=config.restore_bytes;self._rev15_shared=shared_for_device(device)
            self._rev15_plans=[];self._rev15_repr={}
        def get(self,tree,req,anchor):
            # Local dependencies are retried without turning an unsealed frame
            # into Rev9's permanent restore-bypass status.
            from rev15_cpu_workers import QueueFull
            import time
            handle=getattr(req,'cache_request_handle',None)
            if handle is None or getattr(handle,'rid',None)!=req.rid:
                raise RuntimeError('Rev15 restore requires an exact native request attempt')
            hash(handle)  # Native CacheRequestHandle must be usable as an identity.
            frames=self.collect(tree,anchor);key=(req.rid,anchor,tuple(frames),handle)
            if not frames:return None,2
            ticket=self.pending.get(key)
            if ticket is None:
                size=sum(rows.raw_bytes if not rows.code or config.mode=='CC' else rows.host[slot].numel()
                         for _,rows,slot in frames.values())
                oversized=size>gpu_credit_bytes
                if oversized and not oversize_waves:
                    v9.trace(event='rev15_restore_bypass',rid=req.rid,attempt_id=handle.attempt_id,
                             anchor=anchor,reason='size',bytes=size)
                    return None,2
                # An oversize restore runs alone and holds the same credit cap
                # through the native ACK even though each wave uses less.
                charge=gpu_credit_bytes if oversized else size
                live=len(self.pending)+len(self.active)+sum(len(tickets) for _,_,tickets,_ in self.inflight)
                if live>=v9.RESTORE_CREDITS or self.used+charge>gpu_credit_bytes:
                    v9.trace(event='rev15_restore_deferred',rid=req.rid,reason='credits',bytes=size)
                    return None,1
                pin=tree.inc_host_lock_ref(anchor).to_dec_params()
                try:future=self.executor.submit(self.prepare,frames,{'rid':req.rid,'attempt_id':handle.attempt_id},bounded=oversized)
                except BaseException:
                    tree.dec_host_lock_ref(anchor,pin)
                    raise
                ticket=v9.Preparation(key,anchor,pin,future,charge,time.monotonic())
                ticket.osdi_oversized=oversized
                self.pending[key]=ticket;self.used+=charge
                v9.trace(event='rev15_restore_prepare_queued',rid=req.rid,logical_admission_bytes=size)
                if oversized:
                    v9.trace(event='osdi_restore_oversize_queued',rid=req.rid,
                             attempt_id=handle.attempt_id,anchor=anchor,
                             total_source_bytes=size,reserved_credit_bytes=charge,window_bytes=window_bytes)
                self.peak=max(self.peak,self.used)
            ticket.touched_at=time.monotonic()
            if not ticket.future.done():return ticket,1
            try:ticket.future.result()
            except PermanentRestoreOversize as exc:
                # The existing status=2 caller removes and releases this
                # ticket's native Host receipt; leases were already unwound
                # by RestoreResolver.prepare's error path.
                v9.trace(event='rev15_restore_bypass',rid=req.rid,
                         reason='permanent_worker_oversize',job_bytes=exc.job_bytes,
                         class_limit_bytes=exc.class_limit_bytes,detail=str(exc))
                return ticket,2
            except (NotReady,QueueFull):
                refreshed=self.collect(tree,anchor)
                if tuple(refreshed)!=key[2]:
                    del self.pending[key];self.release(tree,ticket)
                    v9.trace(event='rev15_restore_deferred',rid=req.rid,reason='changed_frame_identity')
                    return None,1
                ticket.future=self.executor.submit(self.prepare,refreshed,{'rid':req.rid,'attempt_id':handle.attempt_id},bounded=ticket.osdi_oversized)
                v9.trace(event='rev15_restore_deferred',rid=req.rid,reason='frame_or_cpu_pending')
                return ticket,1
            except BaseException as exc:
                v9.trace(event='rev15_restore_failed',rid=req.rid,error=type(exc).__name__)
                raise
            return ticket,0
        def collect(self,tree,anchor):
            frames=super().collect(tree,anchor);pending,complete=_pending_snapshot(tree,v9)
            return _Collected(frames,pending=pending,complete=complete)
        def prepare(self,frames,context=None,*,bounded=False):
            guard=_AccountingGuard(self);requests=[];native_key_by_identity={}
            for key,(pool,rows,slot) in frames.items():
                identity=(id(pool),key);native_key_by_identity[identity]=key
                requests.append(FrameRequest(identity,'unknown',pool,rows.host[slot],rows.raw_bytes,rows.code,metadata={'rows':rows,'slot':slot}))
            def pending(key):return True if key in frames.pending else (False if frames.complete else None)
            def allocate(r):return guard.allocate(r,r.metadata['rows'].dtype)
            resolver=RestoreResolver(self._rev15_shared.registry,self._rev15_shared.workers,pending,config.mode,emit=v9.trace,decoded_factory=allocate,context=context,parallel_cc=parallel_cc)
            try:
                plan=resolver.prepare(requests,guard,bounded=bounded)
                # This function runs on Rev9's preparation thread, not scheduler.
                plan.verification.result()
                return _Prepared({native_key_by_identity[x.key]:x for x in plan.sources},plan=plan,guard=guard)
            except BaseException:
                if 'plan' in locals() and not plan.done:
                    try:plan.cancel_before_dma()
                    except BaseException:pass
                guard.finalize()
                raise
        def upload_rows(self,group,prepared,uploaded):
            if ordinary_batch_direct:
                from natural_pressure import hq_service
                packed = pack_hq_kv(torch,hq_service,v9,group,prepared,uploaded)
                if packed is not None:
                    return packed
            batches=[]
            for slot in group.slots:
                key=v9.frame_key(group,slot);source=prepared.get(key)
                if not isinstance(source,FrameSource):raise RuntimeError('unvalidated Host frame reached Rev15 upload')
                value=source.value
                batch=torch.empty((1,value.numel()),dtype=value.dtype,device=group.device_indices.device)
                if key in uploaded:batch[0].copy_(uploaded[key][0])
                else:
                    batch[0].copy_(value.view(-1),non_blocking=True);uploaded[key]=batch
                self._rev15_repr[batch.data_ptr()]=source.representation;batches.append(batch)
            return batches
        def scatter(self,group,lid,batches):
            if ordinary_batch_direct and isinstance(batches, PackedKV):
                if group.first_layer <= lid < len(group.layers):
                    from kv_direct import scatter as direct_scatter
                    first_token = 0
                    for stage in batches:
                        count, frame_bytes = stage.shape
                        direct_scatter(stage.view(-1), 0, count, frame_bytes, group, (lid,), first_token)
                        first_token += count * group.page_size
                return
            for index,batch in enumerate(batches):
                kind=self._rev15_repr.get(batch.data_ptr())
                if kind not in ('raw_exact','int4','int4_decoded_cpu'):raise RuntimeError('untracked restore batch representation')
                begin=index*group.page_size;end=begin+group.page_size
                row=replace(group,slots=group.slots[index:index+1],device_indices=group.device_indices[begin:end],code=group.code if kind=='int4' else 0)
                super().scatter(row,lid,[batch])
        def upload(self,engine,transfers,start_event,layer_count,on_layer_done):
            tickets=list(self.active.values());preps=[t.future.result() for t in tickets]
            if any(not isinstance(p,_Prepared) for p in preps):raise RuntimeError('untracked Rev15 prepare')
            try:
                for ticket,p in zip(tickets,preps):
                    handle=ticket.key[3]
                    p.plan.context={'rid':ticket.key[0],'attempt_id':getattr(handle,'attempt_id',None),'anchor':ticket.anchor}
                    p.plan.begin_dma()
                if any(t.osdi_oversized for t in tickets):
                    if len(tickets)!=1 or self.used!=gpu_credit_bytes:
                        raise RuntimeError('bounded oversize restore must hold exclusive restore credit')
                    completion=upload_waves(self,engine,transfers,start_event,layer_count,on_layer_done,window_bytes)
                else:
                    completion=super().upload(engine,transfers,start_event,layer_count,on_layer_done)
            except BaseException as exc:
                for p in preps:
                    if p.plan.started and not p.plan.done:p.plan.quarantine_dma(exc)
                raise
            finally:self._rev15_repr.clear()
            self._rev15_plans.append((completion.finish_event,preps))
            return completion
        def reap(self,tree):
            remaining=[]
            for event,preps in self._rev15_plans:
                if not event.query():remaining.append((event,preps));continue
                for p in preps:
                    p.plan.complete_dma(event);p.clear();p.guard.finalize()
            self._rev15_plans=remaining
            return super().reap(tree)
        def release(self,tree,ticket):
            if ticket.future.done():
                try:prepared=ticket.future.result()
                except BaseException:prepared=None
                if isinstance(prepared,_Prepared) and not prepared.plan.done:
                    if prepared.plan.started:raise RuntimeError('native Host receipt release before H2D completion')
                    prepared.plan.cancel_before_dma();prepared.clear();prepared.guard.finalize()
            return super().release(tree,ticket)
        def rev15_restore_memory(self):
            with self._rev15_lock:return {'temporary_host_active_bytes':self._rev15_temp_bytes,'temporary_host_peak_bytes':self._rev15_temp_peak,'temporary_host_cap_bytes':self._rev15_temp_cap,'source_pool_view_bytes':0,'source_pool_view_bytes_note':'views only; physical source pool accounted by capture registry','outstanding_restore_plans':len(self._rev15_plans)}
    v9.RESTORE_BYTES=config.restore_bytes;v9.Restore=Restore;v9._rev15_restore_prepared=True
    return Restore
