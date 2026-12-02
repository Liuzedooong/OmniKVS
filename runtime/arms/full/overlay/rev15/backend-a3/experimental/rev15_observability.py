"""Scheduler-thread HiCache observations, independent of any codec implementation.

No CUDA operations, blocking waits, or cache state mutations are performed here.
Missing state is recorded as unknown and cannot establish quiescence.
"""
import functools
import json
import os
import threading
import time

_TRACE_LOCK=threading.Lock()
_INSTALLED=False


def trace(event,**kwargs):
    path=os.environ.get('REV15_TRACE')
    if not path:return
    from tp2_storage import rank
    obj={'event':event,'time_unix':time.time(),'pid':os.getpid(),**rank(),**kwargs}
    data=(json.dumps(obj,separators=(',',':'),default=str,allow_nan=False)+'\n').encode()
    from round3_profile import stamp, record
    pid = os.getpid()
    before = stamp()
    try:
        fd = _TRACE_FILES.get((pid, path))
        if fd is None:
            with _TRACE_LOCK:
                fd = _TRACE_FILES.get((pid, path))
                if fd is None:
                    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC, 0o644)
                    _TRACE_FILES[pid, path] = fd
        if os.write(fd, data) != len(data):
            raise OSError("incomplete append to TP2 metric log")
    except OSError:
        pass  # The journal supplies evidence, never authority to ACK storage.
    finally:
        record("trace_append", before)


_TRACE_FILES = {}


def _len(obj,name):
    try:
        value=getattr(obj,name)
        if value is None:return None
        if hasattr(value,'qsize'):return value.qsize()
        return len(value)
    except (AttributeError,TypeError,NotImplementedError):return None


def _sum_known(obj,names):
    values=[_len(obj,n) for n in names]
    return sum(values) if all(type(v) is int and v>=0 for v in values) else None


def _extra_queues(cc):
    try:
        q=getattr(cc,'extra_host_mem_release_queues')
        if not isinstance(q,dict):return None
        return [value.qsize() for value in q.values()]
    except (AttributeError,TypeError,NotImplementedError):return None


def _component(v,applicable=True):
    if not applicable:return {'known':True,'applicable':False,'count':None}
    if type(v) is not int or v<0:return {'known':False,'applicable':True,'count':None}
    return {'known':True,'applicable':True,'count':v}


class PrefetchTracker:
    """Track query and DMA work independently of tree.ongoing_prefetch.

    Unknown, unmatched and queue replacement are permanently fail-closed for
    the process: absence of evidence is never treated as absence of I/O.
    """
    def __init__(self,cc):
        self.cc=cc;self.lock=threading.RLock();self.active={};self.poisoned=False;self.wrappers={}
        self.queues={name:getattr(cc,name,None) for name in ('prefetch_queue','prefetch_hit_queue','prefetch_buffer','ack_prefetch_queue')}
        if any(q is None for q in self.queues.values()):self.poisoned=True;return
        self._wrap_put('prefetch_queue',self._submit)
        self._wrap_put('prefetch_buffer',self._io_submit)
        self._wrap_put('ack_prefetch_queue',self._ack)
        self._wrap_get('prefetch_hit_queue',self._hit)

    def _wrap_put(self,name,update):
        queue=self.queues[name];original=queue.put
        def put(value,*args,**kwargs):
            with self.lock:
                try:
                    if name!='ack_prefetch_queue':update(value)
                    result=original(value,*args,**kwargs)
                    if name=='ack_prefetch_queue':update(value)
                    return result
                except BaseException:
                    self.poisoned=True;raise
        queue.put=put
        self.wrappers[(name,'put')]=put

    def _wrap_get(self,name,update):
        queue=self.queues[name];original=queue.get
        def get(*args,**kwargs):
            value=original(*args,**kwargs)
            with self.lock:update(value)
            return value
        queue.get=get
        self.wrappers[(name,'get')]=get

    def _submit(self,op):
        if op is None:return
        key=id(op)
        if key in self.active:self.poisoned=True;return
        self.active[key]={'op':op,'stage':'query'}

    def _hit(self,op):
        if op is None:return
        entry=self.active.get(id(op))
        if entry is None:self.poisoned=True;return
        entry['stage']='hit_consumed'

    def _io_submit(self,op):
        if op is None:return
        entry=self.active.get(id(op))
        if entry is None:self.poisoned=True;return
        entry['stage']='io_submitted'

    def _ack(self,ack):
        if ack is None or getattr(ack,'completed_req',None) is not True:return
        op=getattr(ack,'operation',None)
        if op is None or id(op) not in self.active:self.poisoned=True;return
        # ACK enqueued proves worker completion, but not scheduler consumption
        # or completion of a nested Host insertion/release handler.
        self.active[id(op)]['stage']='io_completed'

    def reconcile_no_io(self,tree):
        """Only the scheduler thread may conclude a consumed hit was not I/O-submitted."""
        with self.lock:
            current=getattr(tree,'ongoing_prefetch',None)
            if not isinstance(current,dict):self.poisoned=True;return
            live={id(x.operation) for x in current.values()}
            ackq=self.queues['ack_prefetch_queue']
            with ackq.mutex:
                queued={id(getattr(x,'operation',None)) for x in ackq.queue}
            for key,entry in list(self.active.items()):
                if entry['stage'] in ('hit_consumed','io_completed') and key not in live and key not in queued:
                    del self.active[key]

    def snapshot(self):
        with self.lock:
            same=(all(getattr(self.cc,name,None) is q for name,q in self.queues.items()) and
                  all(getattr(self.queues[name],method,None) is wrapper for (name,method),wrapper in self.wrappers.items()) and
                  getattr(self.cc,'pp_prefetch_command_group',None) is None)
            return {'known':same and not self.poisoned,'active':len(self.active),
                    'stages':{s:sum(e['stage']==s for e in self.active.values())
                              for s in ('query','hit_consumed','io_submitted','io_completed')},
                    'queues_unchanged':same,'poisoned':self.poisoned}

    def snapshot_live_operations(self):
        with self.lock:
            meta=self.snapshot()
            return {'known':meta['known'],
                    'operations':[{'operation':v['op'],'stage':v['stage']} for v in self.active.values()]}


class BackupTracker:
    """Keep storage-write operation identity from enqueue through ACK handling."""
    def __init__(self,cc):
        self.cc=cc;self.lock=threading.RLock();self.active={};self.poisoned=False;self.wrappers={}
        self.queues={name:getattr(cc,name,None) for name in ('backup_queue','ack_backup_queue')}
        if any(q is None for q in self.queues.values()):self.poisoned=True;return
        for name in self.queues:self._wrap_put(name)

    def _wrap_put(self,name):
        q=self.queues[name];original=q.put
        def put(op,*args,**kwargs):
            with self.lock:
                try:
                    if op is not None and name=='backup_queue':
                        if id(op) in self.active:self.poisoned=True
                        self.active[id(op)]={'operation':op,'stage':'submitted'}
                    result=original(op,*args,**kwargs)
                    if op is not None and name=='ack_backup_queue':
                        entry=self.active.get(id(op))
                        if entry is None:self.poisoned=True
                        else:entry['stage']='completed'
                    return result
                except BaseException:self.poisoned=True;raise
        q.put=put;self.wrappers[name]=put

    def reconcile(self,tree):
        with self.lock:
            ongoing=getattr(tree,'ongoing_backup',None)
            if not isinstance(ongoing,dict):self.poisoned=True;return
            q=self.queues['ack_backup_queue']
            with q.mutex:queued={id(x) for x in q.queue}
            for key,entry in list(self.active.items()):
                op=entry['operation']
                if entry['stage']=='completed' and getattr(op,'id',None) not in ongoing and key not in queued:
                    del self.active[key]

    def snapshot(self):
        with self.lock:
            same=(all(getattr(self.cc,name,None) is q for name,q in self.queues.items()) and
                  all(getattr(self.queues[name],'put',None) is wrapper for name,wrapper in self.wrappers.items()))
            return {'known':same and not self.poisoned,'active':len(self.active),
                    'queues_unchanged':same,'poisoned':self.poisoned}

    def snapshot_live_operations(self):
        with self.lock:return {'known':self.snapshot()['known'],'operations':list(self.active.values())}


def snapshot(tree,mode):
    """Must be invoked on scheduler thread after check_hicache_events."""
    cc=getattr(tree,'cache_controller',None)
    result={'event':'rev15_quiescence','time_unix':time.time(),'pid':os.getpid(),
            'mode':mode,'server_running':True,'components':{},'detail':{}}
    from tp2_storage import active, rank
    result.update(rank(cc))
    if result.get('tp_size') == 8:
        import torch
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        result['hbm'] = dict(free_bytes=free_bytes, total_bytes=total_bytes,
                             peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                             peak_reserved_bytes=torch.cuda.max_memory_reserved())
    c=result['components']; detail=result['detail']
    if result.get('tp_size') == 8:
        from rev18_ssd import cleaner_active
        owner = result['tp_rank'] == 0
        c['ssd_cleaner_active'] = _component(cleaner_active() if owner else None, applicable=owner)
    if active(tree) and mode == 'GG':
        pending = getattr(tree, '_osdi_serial_debt_pending', None)
        c['serial_publication_debt'] = _component(0 if pending is None else len(pending))
    ack_names=('write_queue','load_queue','ack_write_queue','ack_load_queue')
    ongoing_names=('ongoing_write_through','ongoing_load_back')
    for n in ack_names:detail[n]=_len(cc,n)
    for n in ongoing_names+('ongoing_backup','ongoing_prefetch'):detail[n]=_len(tree,n)
    c['native_ack_count']=_component(_sum_known(cc,ack_names))
    c['native_ongoing_write']=_component(_sum_known(tree,ongoing_names))
    storage_enabled=getattr(tree,'enable_storage',None) is True
    bq=('backup_queue','ack_backup_queue','host_mem_release_queue')
    pq=('prefetch_queue','prefetch_buffer','prefetch_sync_queue','prefetch_hit_queue','ack_prefetch_queue')
    for n in bq+pq:detail[n]=_len(cc,n)
    extra_counts=_extra_queues(cc)
    detail['extra_host_mem_release_queues']=extra_counts
    base_backups=_sum_known(cc,bq)
    extra_valid=extra_counts is not None and all(type(x) is int and x>=0 for x in extra_counts)
    c['ssd_backup_queued']=_component(base_backups+sum(extra_counts) if storage_enabled and base_backups is not None and extra_valid else None)
    c['ssd_prefetch_queued']=_component(_sum_known(cc,pq) if storage_enabled else None)
    # These dictionaries remain populated while workers own an item after dequeue.
    backup_tracker=getattr(cc,'rev15_backup_tracker',None)
    tracked_backup=backup_tracker.snapshot() if backup_tracker is not None else None
    detail['backup_tracker']=tracked_backup
    native_backup=_len(tree,'ongoing_backup') if storage_enabled else None
    c['ssd_backup_inflight']=_component(native_backup+tracked_backup['active'] if native_backup is not None and tracked_backup and tracked_backup['known'] else None)
    tracker=getattr(cc,'rev15_prefetch_tracker',None)
    tracked=tracker.snapshot() if tracker is not None else None
    detail['prefetch_tracker']=tracked
    native_prefetch=_len(tree,'ongoing_prefetch') if storage_enabled else None
    c['ssd_prefetch_inflight']=_component(native_prefetch+tracked['active'] if native_prefetch is not None and tracked and tracked['known'] else None)
    pipeline_fields=('gpu_captures_pending','cpu_jobs_pending','raw_leases_active','raw_reserved_bytes','raw_waiters')
    if mode in ('OFF','NATIVE_RAW'):
        c.update({k:_component(None,applicable=False) for k in pipeline_fields})
    else:
        try:
            backup=cc.l2_transfer_engine.rev9_backup
            state=backup.snapshot()
            detail['pipeline_snapshot']=state
            restore_memory=cc.l2_transfer_engine.rev9_restore.rev15_restore_memory()
            detail['restore_memory']=restore_memory
            cpu=state['cpu']
            if (getattr(backup,'_error',None) is not None or cpu['poisoned'] or state['raw']['poisoned']
                    or state['gpu_temp']['poisoned'] or state['transport']['failed']):
                raise RuntimeError('pipeline error or poisoned resource')
            vals=(state['capture_pending']+state['transport']['pending']+state['gpu_temp']['active_leases']+restore_memory['outstanding_restore_plans'],
                  cpu['outstanding_jobs']+state['seal_pending']+state['ready_waiting']+int(restore_memory['temporary_host_active_bytes']>0),
                  state['raw_pipeline_active_leases'],state['raw_pipeline_reserved_bytes'],state['raw_waiters'])
        except (AttributeError,KeyError,TypeError,RuntimeError):vals=(None,)*len(pipeline_fields)
        c.update({k:_component(v) for k,v in zip(pipeline_fields,vals)})
    return result


def emit_snapshot(tree,mode):
    path=os.environ.get('REV15_QUIESCENCE_PATH')
    if not path:return
    try:
        row=snapshot(tree,mode)
        data=(json.dumps(row,separators=(',',':'),default=str,allow_nan=False)+'\n').encode()
        fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o644)
        try:os.fchmod(fd,0o644);os.write(fd,data)
        finally:os.close(fd)
    except (OSError,ValueError,TypeError):
        pass


def _rid(obj):return getattr(obj,'rid',None)


def _cpu_set(text):
    result=set()
    for part in text.split(','):
        values=part.split('-')
        if len(values)==1:a=b=int(values[0])
        elif len(values)==2:a,b=map(int,values)
        else:raise ValueError('invalid CPU list')
        if a>b:raise ValueError('reversed CPU range')
        result.update(range(a,b+1))
    expected=os.environ.get('REV15_CPU_TOTAL_THREADS','8')
    from tp2_storage import SIZE, active, codec_partitions
    if active():
        if int(expected) <= 0 or (SIZE == 2 and expected != '12'):
            raise ValueError('invalid per-rank codec CPU budget')
        codec_partitions(result, int(expected))
    elif expected not in ('8','16','24') or len(result)!=int(expected):
        raise ValueError('TP1 codec CPU affinity differs from 8, 16 or 24 declared threads')
    return result


def _install_storage_affinity():
    from sglang.srt.managers.cache_controller import HiCacheController
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import HybridCacheController
    allowed=_cpu_set(os.environ['REV15_CODEC_CPUS'])
    old_init=HybridCacheController.__init__
    @functools.wraps(old_init)
    def tracked_init(self,*args,**kwargs):
        old_init(self,*args,**kwargs)
        self.rev15_prefetch_tracker=PrefetchTracker(self)
        self.rev15_backup_tracker=BackupTracker(self)
        trace('rev15_prefetch_tracker_installed',**self.rev15_prefetch_tracker.snapshot())
        trace('rev15_backup_tracker_installed',**self.rev15_backup_tracker.snapshot())
    HybridCacheController.__init__=tracked_init
    for cls in (HiCacheController,HybridCacheController):
        for name in ('prefetch_thread_func','prefetch_io_aux_func','prefetch_sync_thread_func','backup_thread_func'):
            original=cls.__dict__.get(name)
            if original is None:continue
            def make_wrapper(fn,entry):
                @functools.wraps(fn)
                def bound(self,*args,**kwargs):
                    try:
                        from tp2_storage import codec_cpus
                        local_allowed=set(codec_cpus(allowed, self))
                        os.sched_setaffinity(0,local_allowed)
                        actual=os.sched_getaffinity(0)
                        if actual!=local_allowed:raise RuntimeError('worker CPU affinity mismatch')
                        trace('rev15_storage_worker_affinity',entry=entry,tid=threading.get_native_id(),cpus=sorted(actual))
                    except Exception as exc:
                        trace('rev15_storage_worker_affinity_failed',entry=entry,error=repr(exc));raise
                    return fn(self,*args,**kwargs)
                return bound
            setattr(cls,name,make_wrapper(original,cls.__name__+'.'+name))


def install():
    """Install after native/codec hooks, before server starts handling traffic."""
    global _INSTALLED
    if _INSTALLED:return
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    C=UnifiedRadixCache;mode=os.environ.get('REV15_MODE')
    if mode not in ('OFF','NATIVE_RAW','GG','CG','CC'):raise ValueError('invalid REV15_MODE')
    _install_storage_affinity()
    old_check=C.check_hicache_events
    @functools.wraps(old_check)
    def checked(self,*args,**kwargs):
        before={name:set(getattr(self,name,{})) for name in ('ongoing_backup','ongoing_prefetch','ongoing_load_back')}
        result=old_check(self,*args,**kwargs)
        tracker=getattr(getattr(self,'cache_controller',None),'rev15_prefetch_tracker',None)
        if tracker is not None:tracker.reconcile_no_io(self)
        backup_tracker=getattr(getattr(self,'cache_controller',None),'rev15_backup_tracker',None)
        if backup_tracker is not None:backup_tracker.reconcile(self)
        for name,event in (('ongoing_backup','rev15_ssd_backup_ack'),
                           ('ongoing_prefetch','rev15_ssd_prefetch_removed'),
                           ('ongoing_load_back','rev15_native_load_ack')):
            for item in before[name]-set(getattr(self,name,{})):
                trace(event,identifier=str(item),rid=_rid(item))
        now=time.monotonic()
        if now-getattr(self,'_rev15_last_observation',0)>=.5:
            self._rev15_last_observation=now;emit_snapshot(self,mode)
        return result
    C.check_hicache_events=checked
    def wrap(name,event,details):
        original=getattr(C,name)
        @functools.wraps(original)
        def wrapped(self,*args,**kwargs):
            try:
                result=original(self,*args,**kwargs)
            except BaseException as exc:
                trace(event+'_failed',method=name,error=repr(exc));raise
            try:trace(event,**details(self,args,kwargs,result))
            except Exception:trace(event+'_observation_error',method=name)
            return result
        setattr(C,name,wrapped)
    wrap('_execute_and_commit_kv_backup','rev15_backup_admission',
         lambda t,a,k,r:{'requested_nodes':list(getattr(a[0] if a else k.get('action'),'node_ids',[])),
                          'write_back':k.get('write_back',a[1] if len(a)>1 else False),'returned_tokens':r})
    wrap('_execute_kv_backup','rev15_native_backup_submitted',
         lambda t,a,k,r:{'node':a[0] if a else k.get('node_id'),'submitted':r is not None,
                          'tokens':len(a[1]) if len(a)>1 else None})
    wrap('_finish_write_through_ack','rev15_native_write_ack',lambda t,a,k,r:{'ack_id':a[0] if a else k.get('ack_id')})
    wrap('write_backup_storage','rev15_ssd_backup_attempt',lambda t,a,k,r:{'node':a[0] if a else k.get('node_id'),
         'ongoing_backup':_len(t,'ongoing_backup')})
    wrap('prefetch_from_storage','rev15_ssd_prefetch_attempt',lambda t,a,k,r:{'rid':_rid(a[0] if a else k.get('request')),
         'result':r,'ongoing_prefetch':_len(t,'ongoing_prefetch')})
    wrap('_handle_prefetch_result','rev15_ssd_prefetch_result',lambda t,a,k,r:{
         'rid':_rid(getattr(a[0] if a else k.get('operation'),'handle',None)),
         'completed_tokens':getattr(a[0] if a else k.get('operation'),'completed_tokens',None),
         'ongoing_prefetch':_len(t,'ongoing_prefetch')})
    wrap('finish_storage_prefetch_admission','rev15_ssd_prefetch_admission',lambda t,a,k,r:{
         'rid':_rid(a[0] if a else k.get('request')),
         'fulfilled_tokens':a[1] if len(a)>1 else k.get('fulfilled_tokens'),
         'attempt_id':getattr(a[0] if a else k.get('request'),'attempt_id',None),
         'monotonic_ns':time.monotonic_ns(),
         'reason':a[2] if len(a)>2 else k.get('reason')})
    wrap('load_back','rev15_native_host_load',lambda t,a,k,r:{'node':a[0] if a else k.get('node_id'),
         'rid':_rid(k.get('req',a[2] if len(a)>2 else None)),'accepted':r is True})
    _INSTALLED=True
    trace('rev15_observability_installed',mode=mode,version=1)
