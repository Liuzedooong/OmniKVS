"""Bounded two-stage CG writeback with distinct raw-capture and final-seal futures.

Install BEFORE the frozen Rev9 backend's install(): this module replaces only
its Backup class. The scheduler owns all cache state and is responsible for
using capture_future safely; capture completion alone is never a native ACK.
"""
from __future__ import annotations
from concurrent.futures import Future, ThreadPoolExecutor
import math
import os
import queue
import threading
import time

_V9 = None


class Rev13FutureAck:
    """Native-compatible final ACK plus separate complete-source capture signal."""
    def __init__(self, seal_future: Future, capture_future: Future, activity):
        self.ticket = seal_future
        self.capture_future = capture_future
        self._seal_activity = activity

    def seal_activity_snapshot(self):
        return self._seal_activity.snapshot()

    def query(self):
        if not self.ticket.done():
            return False
        self.ticket.result()
        return True

    def synchronize(self):
        self.ticket.result()


class _SealActivity:
    """Per-ticket identity and synchronous CPU codec call interval."""
    def __init__(self,sequence):
        self.sequence=sequence;self.lock=threading.Lock()
        self.submitted=0;self.completed=0;self.jobs=set();self.active=None

    def register(self,job_id):
        with self.lock:
            if job_id in self.jobs:raise RuntimeError('duplicate Rev13 seal job')
            self.jobs.add(job_id);self.submitted+=1

    def phase(self,job_id,kind,code):
        with self.lock:
            if job_id not in self.jobs:raise RuntimeError('unknown Rev13 seal job')
            self.active={'job_id':job_id,'kind':kind,'dtype_code':code,
                         'since_monotonic_ns':time.monotonic_ns()}

    def finish(self,job_id):
        with self.lock:
            if job_id not in self.jobs:raise RuntimeError('Rev13 seal job finished twice')
            if self.active and self.active['job_id']==job_id:self.active=None
            self.jobs.remove(job_id);self.completed+=1

    def snapshot(self):
        with self.lock:
            return {'sequence':self.sequence,'submitted_jobs':self.submitted,
                    'completed_jobs':self.completed,'pending_jobs':len(self.jobs),
                    'active_job_id':self.active['job_id'] if self.active else None,
                    'active_kind':self.active['kind'] if self.active else None,
                    'active_dtype_code':self.active['dtype_code'] if self.active else None,
                    'active_since_monotonic_ns':self.active['since_monotonic_ns'] if self.active else None,
                    'snapshot_monotonic_ns':time.monotonic_ns()}


class _BoundedSlots:
    """One consumer and fixed caller-supplied raw buffers; never reuse in flight."""
    def __init__(self, slots, consumer):
        if len(slots) != 2:
            raise ValueError('exactly two bounded raw staging slots are required')
        self.free = queue.Queue(maxsize=len(slots))
        for slot in slots:self.free.put(slot)
        self.consumer=consumer
        self.lock=threading.Lock()
        self.first_error=None
        self.in_use=0
        self.peak=0
        # Across tickets, retain consumer futures until the callback has
        # recorded their result under the same lock used to publish capture.
        self.outstanding=set()

    def _get_error(self):
        with self.lock:return self.first_error

    def poison(self,error):
        with self.lock:
            if self.first_error is None:self.first_error=error

    def acquire(self):
        started=time.perf_counter()
        while True:
            error=self._get_error()
            if error is not None:raise RuntimeError('Rev13 staging pipeline failed') from error
            try:slot=self.free.get(timeout=.05)
            except queue.Empty:continue
            with self.lock:
                error=self.first_error
                if error is None:
                    self.in_use+=1;self.peak=max(self.peak,self.in_use)
                    used=self.in_use;peak=self.peak
            if error is not None:
                self.free.put(slot)
                raise RuntimeError('Rev13 staging pipeline failed') from error
            return slot,(time.perf_counter()-started)*1000,used,peak

    def release_unsubmitted(self,slot):
        with self.lock:
            self.in_use-=1
            if self.in_use<0:raise RuntimeError('staging slot released twice')
        self.free.put(slot)

    def submit(self,slot,fn,*args):
        try:future=self.consumer.submit(fn,*args)
        except BaseException:
            self.release_unsubmitted(slot)
            raise
        with self.lock:self.outstanding.add(future)
        def done(f):
            with self.lock:
                try:f.result()
                except BaseException as exc:
                    if self.first_error is None:self.first_error=exc
                finally:self.outstanding.discard(f)
            self.release_unsubmitted(slot)
        future.add_done_callback(done)
        return future

    def mark_captured(self,capture_future,details,pending):
        # Serialize failure observation with callbacks, and check tasks that
        # have finished before their completion callback acquires this lock.
        with self.lock:
            if self.first_error is not None:raise RuntimeError('Rev13 staging pipeline failed') from self.first_error
            for future in self.outstanding.union(pending):
                if future.done():future.result()
            capture_future.set_result(details)


class Rev13Backup:
    """CG backup using two sub-slabs and separate ordered capture/seal workers."""
    def __init__(self,device):
        if _V9 is None:raise RuntimeError('install Rev13 before constructing Backup')
        self.v9=_V9;self.torch=_V9.torch;self.device=self.torch.device(device)
        self.slot_bytes=_V9.BACKUP_BYTES//2
        if self.slot_bytes<1:raise ValueError('Rev13 backup budget too small for two slots')
        self.test_seal_delay=float(os.getenv('REV13_TEST_SEAL_DELAY_S','0'))
        if not math.isfinite(self.test_seal_delay) or not 0<=self.test_seal_delay<=10:
            raise ValueError('invalid bounded Rev13 test seal delay')
        self.slab=self.torch.empty(_V9.BACKUP_BYTES,dtype=self.torch.uint8,pin_memory=True)
        # The two slices own no additional allocation: total pinned raw staging
        # stays exactly the frozen Rev9 BACKUP_BYTES budget.
        self.consumer=ThreadPoolExecutor(max_workers=1,thread_name_prefix='rev13-seal')
        self.staging=_BoundedSlots([0,1],self.consumer)
        self.capture_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='rev13-capture')
        self.finalizer=ThreadPoolExecutor(max_workers=1,thread_name_prefix='rev13-finalize')
        self.capture_state='idle'
        self.sequence=0
        _V9.trace(event='rev13_pipeline_installed',mode='CG',staging_bytes=_V9.BACKUP_BYTES,
                  staging_slots=2,slot_bytes=self.slot_bytes,test_seal_delay_s=self.test_seal_delay)

    def submit(self,engine,transfers):
        from sglang.srt.mem_cache.l2_transfer import TransferCompletion
        v9=self.v9
        if v9.PROFILE_STOP_FILE and self.capture_state=='idle':
            self.torch.cuda.profiler.start();self.capture_state='started'
        submitted=time.perf_counter();producer=v9.event();capture=Future();seal=Future()
        # Scheduler only polls these futures; no cancellation means a consumer
        # cannot be abandoned while holding a reserved destination frame.
        capture.set_running_or_notify_cancel();seal.set_running_or_notify_cancel()
        sequence=self.sequence;self.sequence+=1;activity=_SealActivity(sequence)
        self.capture_executor.submit(self._capture,engine,transfers,producer,submitted,sequence,capture,seal,activity)
        v9.trace(event='rev9_backup_submitted',mode='CG',rev13=True,sequence=sequence,
                 submit_cpu_ms=(time.perf_counter()-submitted)*1000)
        return TransferCompletion(producer,Rev13FutureAck(seal,capture,activity),False)

    def _record_destination(self,pool,indices,destinations):
        if isinstance(pool,self.v9.base.OptimizedMHAHost):kind='kv'
        elif isinstance(pool,self.v9.base.OptimizedMambaHost):kind='mamba'
        else:raise TypeError(f'unsupported Rev13 destination pool {type(pool)!r}')
        if indices.is_cuda or indices.ndim!=1:raise ValueError('Rev13 host indices must be one-dimensional CPU values')
        values=indices.tolist()
        if any(type(value) is not int or value<0 for value in values):
            raise ValueError('Rev13 host indices must be nonnegative integers')
        # These are native indices: KV token slots, not compressed page IDs.
        destinations[kind].update(values)

    def _capture(self,engine,transfers,producer,submitted,sequence,capture,seal,activity):
        v9=self.v9;started=time.perf_counter();queue_ms=(started-submitted)*1000
        pending=[];capture_error=None;counts={'chunks':0,'raw_bytes':0,'slot_wait_ms':0.0,'peak_slots':0}
        destinations={'kv':set(),'mamba':set()}
        try:
            v9.trace(event='rev13_capture_started',mode='CG',sequence=sequence,worker_queue_ms=queue_ms)
            stream=engine.device_to_host_stream
            with self.torch.cuda.device(self.device),self.torch.cuda.stream(stream):
                stream.wait_event(producer)
                for transfer in engine._prepare_transfers(transfers):
                    self._record_destination(transfer.host_pool,transfer.host_indices,destinations)
                    for group in v9.rows_for(transfer.host_pool,transfer.host_indices,transfer.device_pool,transfer.device_indices):
                        if group.raw_bytes<=0:raise ValueError('invalid raw state size')
                        batch=min(8 if group.page_size>1 else 4,self.slot_bytes//group.raw_bytes)
                        if batch<1:raise ValueError('one raw state exceeds a Rev13 staging half-slab')
                        for start in range(0,len(group.slots),batch):
                            slots=group.slots[start:start+batch];n=len(slots);job_id=counts['chunks']
                            slot,wait_ms,used,peak=self.staging.acquire()
                            try:
                                indices=group.device_indices[start*group.page_size:(start+n)*group.page_size].to(
                                    self.device,dtype=self.torch.long,non_blocking=True)
                                begin=v9.event(stream,timing=True)
                                raw=self.torch.stack([layer.index_select(0,indices).reshape(n,-1)
                                                      for layer in group.layers],dim=1).reshape(n,-1)
                                gathered=v9.event(stream,timing=True)
                                stage=self.slab[slot*self.slot_bytes:slot*self.slot_bytes+n*group.raw_bytes].view(raw.dtype).reshape(raw.shape)
                                with v9.profile_range('rev9_backup_d2h'):
                                    stage.copy_(raw,non_blocking=True)
                                copied=v9.event(stream,timing=True)
                                # The producer owns the raw device state until this completes.
                                copied.synchronize()
                                gather_ms=begin.elapsed_time(gathered);d2h_ms=gathered.elapsed_time(copied)
                                v9.trace(event='rev13_raw_chunk_captured',mode='CG',sequence=sequence,job_id=job_id,slot=slot,
                                         count=n,dtype_code=group.code,raw_bytes=n*group.raw_bytes,
                                         slot_wait_ms=wait_ms,slots_at_acquire=used,slots_peak=peak,
                                         gather_ms=gather_ms,d2h_ms=d2h_ms)
                            except BaseException as exc:
                                # A failed capture may still have queued D2H on
                                # this stream. Do not reuse its slab until the
                                # stream is known quiescent; if CUDA sync fails,
                                # retain the slot and fail-stop the pipeline.
                                self.staging.poison(exc)
                                try:stream.synchronize()
                                except BaseException:
                                    pass
                                else:self.staging.release_unsubmitted(slot)
                                raise
                            activity.register(job_id)
                            try:
                                job=self.staging.submit(slot,self._seal_job,transfer.host_pool,group,slots,stage,
                                                        n,gather_ms,d2h_ms,sequence,activity,job_id)
                            except BaseException:
                                activity.finish(job_id)
                                raise
                            pending.append(job);counts['chunks']+=1;counts['raw_bytes']+=n*group.raw_bytes
                            counts['slot_wait_ms']+=wait_ms;counts['peak_slots']=max(counts['peak_slots'],peak)
            details={'sequence':sequence,'chunks':counts['chunks'],'raw_bytes':counts['raw_bytes'],
                     'capture_ms':(time.perf_counter()-submitted)*1000,
                     'slot_wait_ms':counts['slot_wait_ms'],'peak_slots':counts['peak_slots'],
                     'peak_slots_scope':'process_global',
                     'cpu_tasks_pending_at_capture':sum(not f.done() for f in pending),
                     'destination_indices':{k:sorted(v) for k,v in destinations.items()}}
            if not counts['chunks']:raise ValueError('Rev13 refuses empty merged backup capture')
            # A completed job may hold an exception even if its callback has not
            # yet acquired the staging lock; do not publish an already-failed
            # capture as a candidate for device-pin release.
            self.staging.mark_captured(capture,details,pending)
            trace_details={k:v for k,v in details.items() if k!='destination_indices'}
            trace_details['destination_counts']={k:len(v) for k,v in destinations.items()}
            v9.trace(event='rev13_capture_complete',mode='CG',**trace_details)
        except BaseException as exc:
            capture_error=exc
            self.staging.poison(exc)
            if not capture.done():capture.set_exception(exc)
        # Never complete final ACK on a failing capture until every already
        # submitted consumer has stopped touching its destination and slot.
        try:self.finalizer.submit(self._finish,pending,seal,capture_error,submitted,queue_ms,sequence)
        except BaseException as exc:
            self._finish(pending,seal,capture_error or exc,submitted,queue_ms,sequence)

    def _seal_job(self,pool,group,slots,stage,n,gather_ms,d2h_ms,sequence,activity,job_id):
        try:
            activity.phase(job_id,'setup',group.code)
            self._seal_chunk(pool,group,slots,stage,n,gather_ms,d2h_ms,sequence,activity,job_id)
        finally:activity.finish(job_id)

    def _seal_chunk(self,pool,group,slots,stage,n,gather_ms,d2h_ms,sequence,activity,job_id):
        started=time.perf_counter();codec_ms=crc_ms=0.0
        if self.test_seal_delay:
            activity.phase(job_id,'test_delay',group.code)
            time.sleep(self.test_seal_delay)
            activity.phase(job_id,'setup',group.code)
        if group.code:
            dests=[group.host[slot] for slot in slots]
            items=[(src.data_ptr(),dst.data_ptr(),group.raw_bytes,group.code)
                   for src,dst in zip(stage,dests)]
            activity.phase(job_id,'encode_many',group.code)
            try:stats=pool.codec.encode_many(items)
            finally:activity.phase(job_id,'setup',group.code)
            codec_ms=stats['kernel_s']*1000;crc_ms=stats['crc_s']*1000
        else:
            activity.phase(job_id,'raw_copy',group.code)
            for i,slot in enumerate(slots):group.host[slot].copy_(stage[i].reshape(group.host[slot].shape))
        activity.phase(job_id,'trace',group.code)
        self.v9.trace(event='rev9_backup_chunk',mode='CG',rev13=True,sequence=sequence,job_id=job_id,
                      count=n,dtype_code=group.code,raw_bytes=n*group.raw_bytes,d2h_bytes=n*group.raw_bytes,
                      gather_encode_ms=gather_ms,d2h_ms=d2h_ms,cpu_encode_ms=codec_ms,crc_ms=crc_ms,
                      host_encode_seal_ms=(time.perf_counter()-started)*1000)

    def _finish(self,pending,seal,capture_error,submitted,queue_ms,sequence):
        error=capture_error
        for f in pending:
            try:f.result()
            except BaseException as exc:
                if error is None:error=exc
        if error is not None:
            if not seal.done():seal.set_exception(error)
            try:self.v9.trace(event='rev13_seal_failed',mode='CG',sequence=sequence,error=repr(error))
            except Exception:pass
            return
        # Historical field name is submission-to-host-ready, NOT a Rev13 GPU
        # source-pin measurement once scheduler performs early release.
        elapsed=(time.perf_counter()-submitted)*1000
        try:
            self.v9.trace(event='rev9_host_ready',mode='CG',rev13=True,sequence=sequence,
                          queue_ms=queue_ms,source_held_ms=elapsed,
                          source_held_ms_semantics='submit_to_host_ready_not_gpu_pin')
            self.v9.trace(event='rev13_seal_finished',mode='CG',sequence=sequence,seal_ms=elapsed,chunks=len(pending))
        except BaseException as exc:
            if not seal.done():seal.set_exception(exc)
            return
        if not seal.done():seal.set_result(None)


def install():
    """Install before ``rev9_async_host.install``; no native ACK behavior changed."""
    global _V9
    import rev9_async_host as v9
    if v9.MODE!='CG':raise ValueError('Rev13 staged raw capture supports CG only')
    if getattr(v9,'_rev13_backup_installed',False):raise RuntimeError('Rev13 backup already installed')
    _V9=v9;v9.Backup=Rev13Backup;v9._rev13_backup_installed=True
