#!/usr/bin/env python3
"""Fail-closed evidence checks for mode isolation and scheduler quiescence."""
import json
import math
from collections import Counter
from pathlib import Path

MODES=('OFF','NATIVE_RAW','GG','CG','CC')
# Every component is explicitly measured, or explicitly not applicable to that mode.
FIELDS=('native_ack_count','native_ongoing_write','gpu_captures_pending',
        'cpu_jobs_pending','raw_leases_active','raw_reserved_bytes','raw_waiters',
        'ssd_backup_queued','ssd_backup_inflight','ssd_prefetch_queued','ssd_prefetch_inflight')


def read_trace(path,live=False):
    path=Path(path)
    if not path.exists():return []
    raw=path.read_bytes()
    if raw and not raw.endswith(b'\n'):
        if not live:raise ValueError('incomplete final trace')
        raw=raw[:raw.rfind(b'\n')+1]
    return [json.loads(x) for x in raw.splitlines() if x.strip()]


def audit_mode(rows,mode,final=False,private_binding=None,host_total_cap_bytes=None):
    if mode not in MODES:raise ValueError('invalid mode')
    verified=[e for e in rows if e.get('event')=='rev15_runtime_verified']
    if len(verified)!=1 or verified[0].get('mode')!=mode or verified[0].get('pid') is None:
        return {'status':'INCONCLUSIVE','reason':'missing or inconsistent scheduler runtime verification','mode':mode}
    runtime=verified[0];pid=runtime['pid']
    if private_binding is not None:
        bindings=[e for e in rows if e.get('event')=='rev15_native_binding_loaded' and e.get('pid')==pid]
        if len(bindings)!=1:return {'status':'INCONCLUSIVE','reason':'private native binding event missing or duplicate','mode':mode}
        if bindings[0].get('path')!=private_binding['path'] or bindings[0].get('sha256')!=private_binding['sha256']:
            return {'status':'FAIL','reason':'loaded private native binding differs from frozen artifact','mode':mode}
    installed=[e for e in rows if e.get('event')=='rev15_mode_installed' and e.get('pid')==pid]
    if len(installed)!=1 or installed[0].get('mode')!=mode:
        return {'status':'INCONCLUSIVE','reason':'scheduler mode installation event missing','mode':mode}
    v=installed[0];count=Counter(e.get('event') for e in rows)
    compressed=(mode in ('GG','CG','CC'))
    expected_native=not compressed
    if type(v.get('native_pool')) is not bool or type(v.get('compressed_pool')) is not bool:
        return {'status':'INCONCLUSIVE','reason':'pool identity unknown','mode':mode}
    if v['native_pool']!=expected_native or v['compressed_pool']!=compressed:
        return {'status':'FAIL','reason':'pool identity mismatch','mode':mode}
    if (runtime.get('native_pool')!=expected_native or runtime.get('compressed_pool')!=compressed
            or not isinstance(runtime.get('pool_classes'),dict) or not runtime['pool_classes']):
        return {'status':'FAIL','reason':'actual runtime pool identity mismatch','mode':mode}
    budget=[e for e in rows if e.get('event')=='rev15_cache_budget_verified' and e.get('pid')==pid and e.get('mode')==mode]
    if len(budget)!=1:return {'status':'INCONCLUSIVE','reason':'physical cache budget event missing or duplicate','mode':mode}
    b=budget[0];cap=b.get('host_total_cap_bytes');used=b.get('cache_data_and_reservations_bytes')
    if type(cap) is not int or type(used) is not int or (host_total_cap_bytes is not None and cap!=host_total_cap_bytes) or used<0:
        return {'status':'INCONCLUSIVE','reason':'invalid physical cache budget accounting','mode':mode}
    if b.get('budget_pass') is not True or used>cap:
        return {'status':'FAIL','reason':'physical cache budget exceeded','mode':mode}
    if type(v.get('backup_off')) is not bool or v['backup_off']!=(mode=='OFF'):
        return {'status':'FAIL','reason':'OFF gate mismatch','mode':mode}
    if expected_native and (count['rev9_pipeline_installed'] or count['rev13_pipeline_installed']):
        return {'status':'FAIL','reason':'native arm installed compressed backup pipeline','mode':mode}
    if count['rev15_storage_worker_affinity_failed']:
        return {'status':'FAIL','reason':'storage worker affinity failed','mode':mode}
    scheduler_rows=[e for e in rows if e.get('pid')==pid]
    accepted=sum(e.get('event')=='rev15_native_backup_submitted' and e.get('submitted') is True for e in scheduler_rows)
    native_acks=sum(e.get('event')=='rev15_native_write_ack' for e in scheduler_rows)
    declines=Counter(str(e.get('reason','unspecified')) for e in scheduler_rows
                     if e.get('event') in ('rev15_admission_declined','rev15_admission_local_deferred','rev9_write_credit_declined'))
    if final and mode=='OFF' and not any(e.get('event')=='rev15_backup_off_declined' for e in scheduler_rows):
        return {'status':'INCONCLUSIVE','reason':'no observed backup decision','mode':mode,'counts':dict(count)}
    if final and mode!='OFF' and (not accepted or not native_acks):
        return {'status':'INCONCLUSIVE','reason':'native backup submission or ACK not observed','mode':mode,'counts':dict(count)}
    if final:
        affinity=[e for e in rows if e.get('event')=='rev15_storage_worker_affinity' and e.get('pid')==pid]
        required={'prefetch_thread_func','prefetch_io_aux_func','prefetch_sync_thread_func','backup_thread_func'}
        entries={str(e.get('entry','')).rsplit('.',1)[-1] for e in affinity}
        tids={e.get('tid') for e in affinity if type(e.get('tid')) is int}
        expected_cpus=v.get('codec_requested_cpus')
        if not required<=entries or len(tids)<4 or not isinstance(expected_cpus,list) or not expected_cpus:
            return {'status':'INCONCLUSIVE','reason':'four native storage worker affinities not observed','mode':mode,'counts':dict(count)}
        if any(e.get('cpus')!=expected_cpus for e in affinity):
            return {'status':'FAIL','reason':'storage worker CPU affinity mismatch','mode':mode}
    return {'status':'PASS','mode':mode,'pid':v['pid'],'pool_native':v['native_pool'],
            'pool_compressed':v['compressed_pool'],'backup_off':v['backup_off'],'counts':dict(count),
            'accepted_native_submissions':accepted,'native_write_acks':native_acks,
            'admission_declines_by_reason':dict(declines),
            'cache_budget':b,'budget_scope_note':'Host cache allocations and reserved caps only; OS/process RSS and unmeasured metadata remain separate fairness evidence.'}


def audit_quiescence(rows,mode,now_unix=None,minimum_observation_s=1.0,max_age_s=4.0,require_ready_hold=False):
    if mode not in MODES:raise ValueError('invalid mode')
    samples=[e for e in rows if e.get('event')=='rev15_quiescence' and e.get('mode')==mode]
    if not samples:return {'status':'INCONCLUSIVE','reason':'no scheduler quiescence samples'}
    def valid(e):
        if not isinstance(e.get('time_unix'),(int,float)) or not math.isfinite(e['time_unix']) or type(e.get('pid')) is not int:return False
        components=e.get('components')
        if not isinstance(components,dict):return False
        for k in FIELDS + (('ready_holds_active',) if require_ready_hold else ()):
            v=components.get(k)
            if not isinstance(v,dict) or v.get('known') is not True:return False
            pipeline={'gpu_captures_pending','cpu_jobs_pending','raw_leases_active','raw_reserved_bytes','raw_waiters'}
            applicable_required=k not in pipeline or mode in ('GG','CG','CC')
            if v.get('applicable') is False and v.get('count') is None and not applicable_required:continue
            if v.get('applicable') is not True or type(v.get('count')) is not int or v['count']!=0:return False
        return e.get('server_running') is True
    if now_unix is not None and not 0<=now_unix-samples[-1].get('time_unix',0)<=max_age_s:
        return {'status':'INCONCLUSIVE','reason':'stale or future scheduler sample'}
    # Use the consecutive tail: a missing or nonzero intervening sample resets the interval.
    tail=[]
    for e in reversed(samples):
        if not valid(e):break
        if tail and (e['pid']!=tail[-1]['pid'] or e['time_unix']>=tail[-1]['time_unix']):break
        tail.append(e)
    if len(tail)<2 or tail[0]['time_unix']-tail[-1]['time_unix']<minimum_observation_s:
        return {'status':'INCONCLUSIVE','reason':'missing, nonzero, unknown or insufficient-duration component samples',
                'last_sample':samples[-1]}
    return {'status':'PASS','sample_count':len(tail),'observed_seconds':tail[0]['time_unix']-tail[-1]['time_unix'],
            'latest_time_unix':tail[0]['time_unix'],'last_sample':tail[0]}
