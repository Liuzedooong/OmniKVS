"""Bounded diagnostic for actual Host pool allocations; no policy changes.

Counts are logical KV tokens or Mamba slots, never frame/physical bytes. Pool
reads race asynchronous releases; they are sampled estimates, not atomic proof.
"""
import functools
import json
import os
import logging
import threading
import time

_LOCAL=threading.local()
_LOG=logging.getLogger(__name__)
_MAX_KEYS=512


def operation_call(operation, callback):
    try:
        h=getattr(operation,'handle',None)
        ident={'scope':'prefetch','rid':getattr(h,'rid',None),
               'attempt_id':getattr(h,'attempt_id',None),'operation_id':getattr(operation,'id',None)}
    except BaseException:ident={'scope':'unknown'}
    prior=getattr(_LOCAL,'identity',None);_LOCAL.identity=ident
    try:return callback(operation)
    finally:_LOCAL.identity=prior


def pool_state(pool):
    try:
        capacity=getattr(pool,'logical_size',None)
        if capacity is None:capacity=pool.size
        free=pool.available_size()
        if type(capacity) is not int or type(free) is not int or not 0<=free<=capacity:raise ValueError('racy or invalid pool snapshot')
        return {'known':True,'logical_capacity':capacity,'available':free,'used':capacity-free,
                'unit':'logical_tokens_or_slots','consistency':'non_atomic_sample'}
    except BaseException:
        return {'known':False,'logical_capacity':None,'available':None,'used':None,
                'unit':'logical_tokens_or_slots','consistency':'unknown'}


def group_state(group):
    try:
        result={str(getattr(e.name,'value',e.name)):pool_state(e.host_pool) for e in group.entries}
        if not {'kv','mamba'} <= set(result):result['_missing_required']={'known':False}
        return result
    except BaseException:return {'unknown':{'known':False}}


def install(tree_class=None, group_class=None, mamba_class=None, emit=None, clock=time.monotonic):
    if tree_class is None:
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as tree_class
        from sglang.srt.mem_cache.pool_host.group import HostPoolGroup as group_class
        from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost as mamba_class
        def emit(event, **fields):
            path=os.environ['REV15_TRACE']
            row={'event':event,'time_unix':time.time(),'pid':os.getpid(),**fields}
            payload=(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n').encode()
            fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o644)
            try:
                if os.write(fd,payload)!=len(payload):raise OSError('short pool trace write')
            finally:os.close(fd)
    if getattr(tree_class,'_host_pool_observer_installed',False):raise RuntimeError('duplicate pool observer')
    lock=threading.Lock(); buckets={}; overflow=0;last=[0.0]; cost={'snapshot_calls':0,'snapshot_ns':0}; diagnostics={'observer_errors':0,'unknown_snapshots':0,'unknown_identities':0,'overflow_events':0}
    def failed():
        with lock:diagnostics['observer_errors']+=1
    def safe(fn, default=None):
        try:return fn()
        except BaseException:
            failed()
            return default
    def sample(fn, obj):
        start=time.perf_counter_ns()
        try:
            value=fn(obj)
            values=value.values() if isinstance(value,dict) and 'known' not in value else [value]
            unknown=sum(isinstance(v,dict) and v.get('known') is False for v in values)
            with lock:diagnostics['unknown_snapshots']+=unknown
            return value
        finally:
            elapsed=time.perf_counter_ns()-start
            with lock:cost['snapshot_calls']+=1;cost['snapshot_ns']+=elapsed
    def observe(kind,identity,pool,need,ok,before,after,reason=None):
        nonlocal overflow
        try:
            identity=identity or {'scope':'unknown','rid':None,'attempt_id':None,'operation_id':None,'node':None}
            key=(kind,identity.get('scope'),identity.get('rid'),identity.get('attempt_id'),identity.get('operation_id'),identity.get('node'),pool,need,ok,reason)
            with lock:
                if identity.get('scope')=='unknown' or (identity.get('scope')=='prefetch' and (identity.get('rid') is None or identity.get('attempt_id') is None or identity.get('operation_id') is None)) or (identity.get('scope')=='backup' and identity.get('node') is None):
                    diagnostics['unknown_identities']+=1
                entry=buckets.get(key)
                if entry is None:
                    if len(buckets)>=_MAX_KEYS:
                        overflow+=1;diagnostics['overflow_events']+=1;return
                    entry={'kind':kind,'identity':dict(identity),'pool':pool,'requested':need,'success':ok,
                           'reason':reason,'first_before':before,'last_after':after,'attempts':0,
                           'first_monotonic_ns':time.monotonic_ns()};buckets[key]=entry
                entry['attempts']+=1;entry['last_after']=after;entry['last_monotonic_ns']=time.monotonic_ns()
        except BaseException:failed()
    def flush(tree):
        nonlocal overflow
        try:
            now=clock()
            if now-last[0]<1:return
            last[0]=now
            pools=sample(group_state,tree.cache_controller.mem_pool_host)
            with lock:
                data=list(buckets.values());buckets.clear();lost=overflow;overflow=0;measured=dict(cost);cost.update(snapshot_calls=0,snapshot_ns=0);diag=dict(diagnostics)
            emit('host_pool_observation',pools=pools,
                 buckets=data,overflow_events=lost,scope='scheduler_sample_non_atomic',interval_s=1,
                 overhead_lower_bound=measured,diagnostics_cumulative=diag,overhead_note='snapshot time only; excludes wrapper, lock, aggregation and trace I/O')
        except BaseException:failed()
    old_group=group_class.alloc;old_mamba=mamba_class.alloc;old_backup=tree_class._execute_kv_backup
    old_evict=tree_class.evict_host;old_check=tree_class.check_hicache_events
    @functools.wraps(old_group)
    def alloc(group,need_size,*args,**kwargs):
        def before_sample():
            entry=group.get_entry(kwargs.get('pool'));name=str(getattr(entry.name,'value',entry.name));pool=entry.host_pool
            return pool,name,sample(pool_state,pool)
        pool,name,before=safe(before_sample,(None,'unknown',{'known':False}))
        prior=getattr(_LOCAL,'group_alloc',False);_LOCAL.group_alloc=True
        try:result=old_group(group,need_size,*args,**kwargs)
        finally:_LOCAL.group_alloc=prior
        safe(lambda:observe('alloc_group_final',getattr(_LOCAL,'identity',None),name,need_size,result is not None,before,sample(pool_state,pool), 'alloc_returned_none' if result is None else None))
        return result
    @functools.wraps(old_mamba)
    def mamba_alloc(pool,need_size,*args,**kwargs):
        nested=getattr(_LOCAL,'group_alloc',False)
        before=safe(lambda:sample(pool_state,pool),{'known':False})
        result=old_mamba(pool,need_size,*args,**kwargs)
        safe(lambda:observe('alloc_pool_attempt',getattr(_LOCAL,'identity',None),'mamba',need_size,result is not None,before,sample(pool_state,pool),('nested_group_' if nested else 'direct_')+('returned_none' if result is None else 'returned_value')))
        return result
    @functools.wraps(old_backup)
    def backup(tree,*args,**kwargs):
        node=args[0] if args else kwargs.get('node_id')
        device_value=args[1] if len(args)>1 else kwargs.get('device_value')
        prior=getattr(_LOCAL,'identity',None)
        node_id=safe(lambda:int(node))
        ident={'scope':'backup','node':node_id,'rid':None,'attempt_id':None,'operation_id':None};_LOCAL.identity=ident
        try:
            group=safe(lambda:tree.cache_controller.mem_pool_host)
            before=safe(lambda:sample(group_state,group),{'unknown':{'known':False}})
            result=old_backup(tree,*args,**kwargs)
            safe(lambda:observe('backup',ident,'combined',len(device_value),result is not None,before,sample(group_state,group),'native_returned_none_unspecified' if result is None else None))
            return result
        finally:_LOCAL.identity=prior
    @functools.wraps(old_evict)
    def evict(tree,*args,**kwargs):
        need=args[0] if args else kwargs.get('num_tokens')
        group=safe(lambda:tree.cache_controller.mem_pool_host)
        before=safe(lambda:sample(group_state,group),{'unknown':{'known':False}})
        result=old_evict(tree,*args,**kwargs)
        def record():
            comp=args[1] if len(args)>1 else kwargs.get('component_type','default')
            observe('evict',getattr(_LOCAL,'identity',None),str(getattr(comp,'value',comp)),need,result>0,before,sample(group_state,group),'freed='+str(result))
        safe(record)
        return result
    @functools.wraps(old_check)
    def check(tree,*args,**kwargs):
        result=old_check(tree,*args,**kwargs);safe(lambda:flush(tree));return result
    group_class.alloc=alloc;mamba_class.alloc=mamba_alloc;tree_class._execute_kv_backup=backup;tree_class.evict_host=evict;tree_class.check_hicache_events=check;tree_class._host_pool_observer_installed=True
