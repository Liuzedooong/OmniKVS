"""Scheduler-thread snapshots of real pressure and warm-page device state.

No model input or cache policy is changed. The read-only full-device lookup is
performed on the scheduler thread. Missing evidence is never treated as a hit.
"""
from __future__ import annotations
import functools
import json
import os
from pathlib import Path
import threading
import time

_INSTALLED=False
_INTERVAL_NS=1_000_000_000
_STATE={'plan':None,'dispatch_offset':0,'seeds':{},'registrations':{},'hashes':{},
        'tree':None,'last_sample_mono':0,'ready':None,'reported':set(),'scheduler_thread':None}
_LOCK=threading.Lock()


def emit(event,**data):
    row={'event':event,'pid':os.getpid(),'wall_ns':time.time_ns(),'monotonic_ns':time.monotonic_ns(),**data}
    raw=(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n').encode()
    with _LOCK:
        fd=os.open(os.environ['REV19_SCHED_TRACE'],os.O_WRONLY|os.O_APPEND|os.O_CREAT,0o644)
        try:
            if os.write(fd,raw)!=len(raw):raise OSError('short scheduler observation write')
        finally:os.close(fd)


def error(where,exc):
    try:emit('rev19_observation_error',where=where,error=repr(exc))
    except Exception:pass


def assert_scheduler_thread():
    tid=threading.get_ident();known=_STATE['scheduler_thread']
    if known is None:_STATE['scheduler_thread']=tid
    elif known!=tid:raise RuntimeError('scheduler cache observed from multiple threads')


def refresh_plan():
    # Captured-wire short cases have no AgentX warm-page registration. Keep
    # scheduler idle/queue observations, and use Rev17 evidence for their cache
    # recovery; do not validate an unrelated sixteen-root target schema.
    if os.environ.get('OSDI_WORKLOAD_KIND') in ('short','placement'):return None
    if _STATE['plan'] is not None:return _STATE['plan']
    p=Path(os.environ['REV19_PLAN'])
    if not p.is_file():return None
    try:d=json.loads(p.read_text())
    except json.JSONDecodeError:return None
    pages=d.get('target_prefix_pages');roots=d.get('target_roots')
    if not isinstance(roots,list) or not roots or len(set(roots))!=len(roots) or not isinstance(pages,dict) or set(pages)!=set(roots):
        raise ValueError('invalid target plan')
    if any(type(x) is not int or x<1 for x in pages.values()):raise ValueError('invalid target prefix page cap')
    _STATE['plan']=d
    return d


def refresh_dispatch():
    plan=refresh_plan()
    if plan is None:return
    path=Path(os.environ['REV19_EVENTS'])
    if not path.is_file():return
    with path.open('rb') as f:
        f.seek(_STATE['dispatch_offset']);raw=f.read()
    end=raw.rfind(b'\n')
    if end<0:return
    _STATE['dispatch_offset']+=end+1
    for line in raw[:end+1].splitlines():
        row=json.loads(line)
        if row.get('event')!='request_dispatch' or row.get('group')!='target' or row.get('source_kind')!='weka_main' or row.get('turn_index')!=1:continue
        root=row.get('source_trace_id');rid=row.get('expected_rid')
        if root not in plan['target_prefix_pages'] or not isinstance(rid,str) or not rid.startswith('rev18-target-'):
            raise ValueError('invalid seed dispatch identity')
        old=_STATE['seeds'].get(rid)
        if old is not None and old!=root:raise ValueError('seed RID reused across roots')
        if any(v==root and k!=rid for k,v in _STATE['seeds'].items()):raise ValueError('multiple seed RIDs per root')
        _STATE['seeds'][rid]=root


def refresh_ready():
    if _STATE['ready'] is not None:return _STATE['ready']
    plan=refresh_plan();p=Path(os.environ['REV19_WARM_READY'])
    if plan is None or not p.is_file():return None
    try:d=json.loads(p.read_text())
    except json.JSONDecodeError:return None
    seeds={}
    for row in d.get('completions',[]):
        if row.get('turn_index')==1:
            root=row.get('root');rid=row.get('server_rid')
            if root in seeds:raise ValueError('duplicate seed in warm-ready')
            seeds[root]=rid
    if set(seeds)!=set(plan['target_roots']) or any(_STATE['seeds'].get(rid)!=root for root,rid in seeds.items()):
        raise ValueError('warm-ready seed mapping does not match live requests')
    _STATE['ready']=seeds
    return seeds


def victim(data):
    before=data.get('before') or {};after=data.get('after') or {}
    if before.get('full_device_evicted') is not False or after.get('full_device_evicted') is not True:return
    keys=set(before.get('own_hash_digests') or [])
    if not keys:return
    observed=time.time_ns()
    for reg in _STATE['registrations'].values():
        for page in keys.intersection(reg['page_ids']):
            reg['evicted'][page]={'wall_ns':observed,'method':data.get('method'),'node':before.get('node')}


def register(tree,rid,key):
    refresh_dispatch();root=_STATE['seeds'].get(rid);plan=refresh_plan()
    if root is None or plan is None:return
    hashes=_STATE['hashes'].get(rid)
    if not isinstance(hashes,list):return
    page_size=tree.page_size
    if page_size!=256:raise ValueError('unexpected actual cache page size')
    if (Path(os.environ['REV19_WARM_READY']).parent/'release-target.json').exists():return
    matched,_,_=tree.tree_core.match_full_device_prefix(key)
    n=min(plan['target_prefix_pages'][root],len(hashes),len(key)//page_size,int(matched)//page_size)
    if n<=0:return
    previous=_STATE['registrations'].get(rid)
    if previous is not None:
        prefix=min(n,len(previous['page_ids']))
        if hashes[:prefix]!=previous['page_ids'][:prefix]:raise ValueError('warm page identity changed for seed RID')
        if n<=len(previous['page_ids']):return
    copy_key=key[:n*page_size]
    old_count=0 if previous is None else len(previous['page_ids'])
    first_seen=([] if previous is None else previous['first_seen_ns'])+[time.time_ns()]*(n-old_count)
    _STATE['registrations'][rid]={'root':root,'key':copy_key,'page_ids':list(hashes[:n]),
                                  'evicted':{} if previous is None else previous['evicted'],
                                  'first_seen_ns':first_seen,'page_size':page_size}
    _STATE['tree']=tree


def target_snapshot():
    # Release ends the live gate; no further radix walks in measured window.
    if (Path(os.environ['REV19_WARM_READY']).parent/'release-target.json').exists():return {}
    ready=refresh_ready()
    if ready is None:return {}
    plan=refresh_plan();tree=_STATE['tree'];out={}
    for root,rid in ready.items():
        if (Path(os.environ['REV19_WARM_READY']).parent/'release-target.json').exists():return {}
        reg=_STATE['registrations'].get(rid)
        if reg is None:
            out[root]={'seed_rid':rid,'known_warm_pages':0,'device_prefix_pages':None,
                       'first_missing_page_index':None,'absent_evicted_page_ids':[]};continue
        if reg['root']!=root:raise ValueError('seed registration root mismatch')
        if rid not in _STATE['reported']:
            emit('rev19_warm_registered',root=root,seed_rid=rid,page_size=reg['page_size'],
                 source_prefix_page_cap=plan['target_prefix_pages'][root],page_ids=reg['page_ids'],
                 first_device_present_ns=reg['first_seen_ns'])
            _STATE['reported'].add(rid)
        matched,_,_=tree.tree_core.match_full_device_prefix(reg['key']);device_pages=int(matched)//reg['page_size']
        if device_pages>len(reg['page_ids']):raise ValueError('device match exceeds registered prefix')
        absent=[];proof=None
        if device_pages<len(reg['page_ids']):
            page_id=reg['page_ids'][device_pages]
            if page_id in reg['evicted']:
                absent=[page_id];proof={'first_device_present_ns':reg['first_seen_ns'][device_pages],**reg['evicted'][page_id]}
        out[root]={'seed_rid':rid,'known_warm_pages':len(reg['page_ids']),'device_prefix_pages':device_pages,
                   'first_missing_page_index':device_pages if device_pages<len(reg['page_ids']) else None,
                   'absent_evicted_page_ids':absent,'eviction_evidence':proof}
    return out


def rids(reqs):
    if reqs is None:raise ValueError('missing scheduler request collection')
    result=[]
    for r in reqs:
        rid=getattr(r,'rid',None)
        if not isinstance(rid,str) or not rid:raise ValueError('scheduler request missing RID')
        result.append(rid)
    return sorted(set(result))


def sample(scheduler,batch,kind,start_wall_ns=None,start_mono_ns=None,end_wall_ns=None):
    now=time.monotonic_ns()
    if now-_STATE['last_sample_mono']<_INTERVAL_NS:return
    assert_scheduler_thread()
    if not (Path(os.environ['REV19_WARM_READY']).parent/'release-target.json').exists():refresh_dispatch()
    waiting=rids(scheduler.waiting_queue);running=rids(scheduler.running_batch.reqs)
    chunk=getattr(scheduler,'chunked_req',None)
    if chunk is not None:running=sorted(set(running+rids([chunk])))
    executing=rids(batch.reqs) if batch is not None else []
    idle=bool(scheduler.is_fully_idle()) if batch is None else False
    fields={'snapshot_kind':kind,'batch_forward_mode':str(batch.forward_mode) if batch is not None else None,
            'batch_is_decode':bool(batch.forward_mode.is_decode()) if batch is not None else None,'pressure_waiting_rids':[x for x in waiting if x.startswith('rev18-pressure-')],
            'pressure_executing_rids':[x for x in executing if x.startswith('rev18-pressure-')],
            'foreground_waiting_rids':waiting,'foreground_executing_rids':executing,
            'foreground_running_rids':running,'foreground_idle':idle,'targets':target_snapshot(),
            'batch_start_wall_ns':start_wall_ns,'batch_start_monotonic_ns':start_mono_ns,'batch_end_wall_ns':end_wall_ns}
    emit('rev19_scheduler_snapshot',**fields);_STATE['last_sample_mono']=now


def install():
    global _INSTALLED
    if _INSTALLED:return
    if any(not Path(os.environ[k]).is_absolute() for k in ('REV19_SCHED_TRACE','REV19_PLAN','REV19_EVENTS','REV19_WARM_READY')):
        raise ValueError('Rev19 paths must be absolute')
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as Tree
    import rev17_metrics as v17
    if not v17._INSTALLED:raise RuntimeError('Rev18 Rev17 instrumentation was not installed')
    old_emit=v17._emit;old_insert=Tree.insert;old_run=Scheduler.run_batch;old_next=Scheduler.get_next_batch_to_run
    @functools.wraps(old_emit)
    def observed_emit(event,**data):
        try:
            if event=='rev17_req_insert' and str(data.get('rid','')).startswith('rev18-target-'):
                _STATE['hashes'][data['rid']]=data.get('logical_page_key_digests')
            elif event=='rev17_device_victim' and not (Path(os.environ['REV19_WARM_READY']).parent/'release-target.json').exists():victim(data)
        except Exception as exc:error('rev17_intercept',exc)
        return old_emit(event,**data)
    v17._emit=observed_emit
    @functools.wraps(old_insert)
    def insert(tree,params,*args,**kwargs):
        result=old_insert(tree,params,*args,**kwargs)
        rid=str(getattr(v17._LOCAL,'rid',''))
        if rid.startswith('rev18-target-') and not (Path(os.environ['REV19_WARM_READY']).parent/'release-target.json').exists():
            try:assert_scheduler_thread();register(tree,rid,params.key)
            except Exception as exc:error('register',exc)
        return result
    @functools.wraps(old_run)
    def run(scheduler,batch,*args,**kwargs):
        start_wall=time.time_ns();start_mono=time.monotonic_ns();result=old_run(scheduler,batch,*args,**kwargs);end_wall=time.time_ns()
        try:sample(scheduler,batch,'after_run',start_wall,start_mono,end_wall)
        except Exception as exc:error('run_snapshot',exc)
        return result
    @functools.wraps(old_next)
    def next_batch(scheduler,*args,**kwargs):
        result=old_next(scheduler,*args,**kwargs)
        if getattr(result,'batch_to_run',None) is None:
            try:sample(scheduler,None,'idle')
            except Exception as exc:error('idle_snapshot',exc)
        return result
    Tree.insert=insert;Scheduler.run_batch=run;Scheduler.get_next_batch_to_run=next_batch
    _INSTALLED=True;emit('rev19_observer_installed',version=1,read_only_full_device_lookup=True)
