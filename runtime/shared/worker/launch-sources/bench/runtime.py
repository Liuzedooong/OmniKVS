#!/usr/bin/env python3
"""Unified bounded arm runtime: frozen a3 plus selected reviewed restore overlay."""
import argparse, fcntl, hashlib, json, os, re, shutil, signal, socket, subprocess, sys, threading, time
from pathlib import Path
from types import SimpleNamespace
import urllib.request
from protocol import ROOT, BENCH, read, verify_deployment, bundle_files, validate_restore_scope, HQ_SERVING_PROFILES
from cpu_policy import validate_cpu_options, validate_plan_cpu, lock_cpu_resources
from natural_pressure import entry as hq_entry
from cpu_affinity.entry import validate as validate_cpu_affinity, mounts as cpu_affinity_mounts, audit as audit_cpu_affinity
from encode_placement.entry import validate as validate_encode_placement, mounts as encode_placement_mounts, audit as audit_encode_placement, validate_scope as validate_encode_scope
from placement_policy.entry import validate as validate_placement_policy, mounts as placement_policy_mounts, audit as audit_placement_policy
from runtime_audit import audit_mode, audit_quiescence, read_trace
from server import build_launch
SITE=read(BENCH/'site.json')
IMAGE, MODEL, SSD_ROOT=SITE['image'],SITE['model'],SITE['ssd_root']
NATIVE_CACHE_REL=Path('env/sglang/lib/python3.12/site-packages/sglang/srt/mem_cache/unified_radix_cache.py')
CHECKPOINT_OVERLAY_REL=Path('bench/checkpoint/unified_radix_cache.py')
CHECKPOINT_PATCH_REL=Path('bench/checkpoint/unified_radix_cache.patch')
NATIVE_CACHE_SHA='c6f1764166c371cf050f05c966daed8ded366365163a69f066569cc74e2575c3'
RESTORE_A3_SHA='99a296cfcacd74e639e77ab415b1004efd9af87a09d23a1fcdc3897c2154d49a'
RESTORE_OVERLAY_REL=Path('bench/restore_repair/rev15_restore.py')
RESTORE_PATCH_REL=Path('bench/restore_repair/rev15_restore.patch')


POOL_OBSERVER_BASE_SHA='8969b36f0e56fc6604551f98c5bcfbb4aac16ac301b008cee8774155dcd3945c'
POOL_OBSERVER_REL=Path('bench/checkpoint_pool/unified_radix_cache.py')
POOL_OBSERVER_PATCH=Path('bench/checkpoint_pool/unified_radix_cache.patch')
POOL_OBSERVER_HELPER=Path('bench/checkpoint_pool/pool_observe.py')

HOLD_SPEC = {'cache': {'base': 'bench/checkpoint_pool/unified_radix_cache.py', 'target': '/work/env/sglang/lib/python3.12/site-packages/sglang/srt/mem_cache/unified_radix_cache.py', 'patch': 'bench/ready_hold/hold-unified-cache.patch', 'overlay': 'bench/ready_hold/cache.py', 'base_sha256': 'ff6fb43aad8b4f5c064eb0461291d6eeea3eee42b6187e791c20e8c34695e3c4', 'effective_sha256': 'e48e644f7ebfc49c5d7f3609b3b6f79d4db5a1741a8e9dbe31a8400ff1b9b525'}, 'scheduler': {'base': 'env/sglang/lib/python3.12/site-packages/sglang/srt/managers/scheduler.py', 'target': '/work/env/sglang/lib/python3.12/site-packages/sglang/srt/managers/scheduler.py', 'patch': 'bench/ready_hold/hold-scheduler.patch', 'overlay': 'bench/ready_hold/scheduler.py', 'base_sha256': 'b61df5b750adc748a99ceb381b8494c199fb3f704d793da5a0217bd6bbb606c4', 'effective_sha256': 'f86d98b2d05a3d790a64d79a6dd14ac884c51d8415fdc499e703e0119e90d623'}, 'schedule_policy': {'base': 'env/sglang/lib/python3.12/site-packages/sglang/srt/managers/schedule_policy.py', 'target': '/work/env/sglang/lib/python3.12/site-packages/sglang/srt/managers/schedule_policy.py', 'patch': 'bench/ready_hold/hold-schedule-policy.patch', 'overlay': 'bench/ready_hold/schedule_policy.py', 'base_sha256': 'e8ca7d624ec4c869e0e70359b1384dd0521b48d8565405bdce841b1199a79733', 'effective_sha256': '33adb92144421a73544fa7fac7032c17ddf88e41e3bc03dcaedfdb0a4d7e97a3'}, 'storage_attachment': {'base': 'env/sglang/lib/python3.12/site-packages/sglang/srt/mem_cache/unified_cache/storage_attachment.py', 'target': '/work/env/sglang/lib/python3.12/site-packages/sglang/srt/mem_cache/unified_cache/storage_attachment.py', 'patch': 'bench/ready_hold/hold-storage-attachment.patch', 'overlay': 'bench/ready_hold/storage_attachment.py', 'base_sha256': 'c3ac67d5e7aa5fa10007e47f0181cfb7e45e171e21101138aed322304213c889', 'effective_sha256': 'f87f8f20ba82454d1759165dd7217ca33f54348d252e21a0773234fe6593b54b'}}

def selected_placement(a):
    policy=getattr(a,'placement_policy','off')
    if policy!='off':
        return validate_placement_policy(ROOT,a.backend_snapshot,policy,a.mode,getattr(a,'encode_placement','default'))
    return validate_encode_placement(ROOT,a.backend_snapshot,getattr(a,'encode_placement','default'))


def validate_ready_hold(hold_policy, pool_observer, checkpoint_policy):
    if hold_policy not in ('off','on'):raise ValueError('invalid hold policy')
    if pool_observer != 'on':
        if hold_policy != 'off':raise ValueError('hold on requires pool observer on')
        return {'policy':'off','active_overlay':False}
    if checkpoint_policy != 'strong_legal':raise ValueError('hold candidate requires strong_legal')
    modules={}
    for name,spec in HOLD_SPEC.items():
        base=ROOT/spec['base']; overlay=ROOT/spec['overlay']; patch=ROOT/spec['patch']
        if sha(base)!=spec['base_sha256'] or sha(overlay)!=spec['effective_sha256']:
            raise ValueError('hold source mismatch: '+name)
        applied=subprocess.run(['patch','-s','-o','-',str(base),'-i',str(patch)],capture_output=True,check=True,timeout=10).stdout
        if hashlib.sha256(applied).hexdigest()!=spec['effective_sha256']:
            raise ValueError('hold patch mismatch: '+name)
        modules[name]={**spec,'patch_sha256':sha(patch),'bind_read_only':True}
    helper=ROOT/'bench/ready_hold/ready_hold.py'
    modules['helper']={'source':'bench/ready_hold/ready_hold.py','sha256':sha(helper)}
    return {'policy':hold_policy,'active_overlay':True,'modules':modules,
            'ttl':'scheduler tick soft 60 seconds','max_holds':4,'protected_bytes':'UNKNOWN'}

def validate_prefetch_timing(policy, profile, checkpoint, pool, hold):
    if policy == 'legacy':
        return {'policy':'legacy','active_overlay':False}
    if policy not in ('early','late','late_lookahead') or (profile not in ('M-S-T2','M-S-T2-NEXT','M-MIX8-T2','M-MIX16-T2','M-CPU-DECODE-T2', 'M-CPU-DECODE-T2-P90','M-PLACEMENT-T2', *HQ_SERVING_PROFILES) or (profile in ('M-S-T2-NEXT','M-MIX8-T2','M-MIX16-T2','M-CPU-DECODE-T2', 'M-CPU-DECODE-T2-P90','M-PLACEMENT-T2', *HQ_SERVING_PROFILES) and policy!='late')) or checkpoint != 'strong_legal' or pool != 'on' or hold != 'off':
        raise ValueError('timing requires M-S-T2, strong_legal, pool on, hold off')
    base=ROOT/'bench/ready_hold/scheduler.py'
    overlay=ROOT/'bench/prefetch_timing/scheduler.py'
    patch=ROOT/'bench/prefetch_timing/scheduler.patch'
    helper=ROOT/'bench/prefetch_timing/prefetch_timing.py'
    expected_base=HOLD_SPEC['scheduler']['effective_sha256']
    expected_overlay='ffa49cc1ca47613ee09f116b3b0e1426069f3be262a0cf62f29db7b3d379c431'
    expected_helper='eb36e9b733aeabf5a246c9d002a2890974556e3c3dd16fb8838b52198aa9b702'
    if sha(base)!=expected_base or sha(overlay)!=expected_overlay or sha(helper)!=expected_helper:
        raise ValueError('timing source SHA mismatch')
    applied=subprocess.run(['patch','-s','-o','-',str(base),'-i',str(patch)],capture_output=True,check=True,timeout=10).stdout
    if hashlib.sha256(applied).hexdigest()!=expected_overlay:
        raise ValueError('timing patch mismatch')
    return {'policy':policy,'active_overlay':True,'base_source':str(base.relative_to(ROOT)),
            'base_sha256':expected_base,'patch_sha256':sha(patch),
            'effective_source':str(overlay.relative_to(ROOT)),'effective_sha256':expected_overlay,
            'helper_source':str(helper.relative_to(ROOT)),'helper_sha256':expected_helper,
            'target':HOLD_SPEC['scheduler']['target'],'window':2,'lookahead_per_batch':1 if policy=='late_lookahead' else 0,'bind_read_only':True}

def validate_gg_scratch(policy, profile, mode, timing, checkpoint, restore, hold, backend_snapshot):
    if policy is None:
        return {'active_overlay': False}
    if policy not in ('observe', 'ordered') or mode != 'GG' or (profile, timing) not in (('S-S', 'legacy'), ('M-S-T2', 'late')) or checkpoint != 'strong_legal' or restore != 'encoded_credit' or hold != 'off':
        raise ValueError('unsupported GG scratch configuration')
    backend = Path(backend_snapshot).resolve()
    backend.relative_to(ROOT)
    doc = read(BENCH/'codec_scratch/manifest.json')
    if doc.get('schema') != 'osdi_gg_pack_scratch_v1' or set(doc.get('modules', {})) != {'rev15_pipeline', 'rev15_admission'}:
        raise ValueError('invalid GG scratch source manifest')
    locked = read(BENCH/'runtime-lock.json')['source_sha256']
    result = {}
    for name, declared in doc['modules'].items():
        base = backend/(name+'.py'); overlay = BENCH/'codec_scratch'/(name+'.py'); patch = BENCH/'codec_scratch'/(name+'.patch')
        base_rel = str(base.relative_to(ROOT)); expected = declared.get('base_sha256')
        if (declared.get('base_source') != base_rel or declared.get('overlay') != str(overlay.relative_to(ROOT))
                or declared.get('patch') != str(patch.relative_to(ROOT)) or declared.get('target') != '/work/'+base_rel):
            raise ValueError('GG scratch declared paths mismatch: '+name)
        if locked.get(base_rel) != expected or sha(base) != expected or sha(overlay) != declared.get('effective_sha256') or sha(patch) != declared.get('patch_sha256'):
            raise ValueError('GG scratch source mismatch: '+name)
        output = subprocess.run(['patch','-s','-o','-',str(base),'-i',str(patch)], capture_output=True,check=True,timeout=10).stdout
        if hashlib.sha256(output).hexdigest() != declared['effective_sha256']:
            raise ValueError('GG scratch patch mismatch: '+name)
        result[name] = {'base_source':base_rel, 'base_sha256':expected,
                        'effective_source':str(overlay.relative_to(ROOT)), 'effective_sha256':declared['effective_sha256'],
                        'patch_source':str(patch.relative_to(ROOT)), 'patch_sha256':declared['patch_sha256'],
                        'target':'/work/'+base_rel, 'bind_read_only':True}
    return {'active_overlay':True, 'policy':policy, 'runtime_policy':'baseline' if policy=='observe' else 'ordered',
            'source_manifest_sha256':sha(BENCH/'codec_scratch/manifest.json'), 'modules':result}

def audit_gg_scratch(rows, scheduler_pid, scratch):
    if not scratch['active_overlay']:
        return {'status':'NOT_APPLICABLE'}
    checks=[r for r in rows if r.get('event')=='osdi_gg_scratch_verified' and r.get('pid')==scheduler_pid]
    if len(checks)!=1 or checks[0].get('scratch')!=scratch:
        raise RuntimeError('GG scratch imported modules not verified against manifest')
    starts=[r for r in rows if r.get('event')=='rev15_gpu_scratch_config' and r.get('pid')==scheduler_pid]
    if len(starts)!=1 or starts[0].get('policy')!=scratch['runtime_policy'] or starts[0].get('total_backing_bytes')!=512*1024**2:
        raise RuntimeError('GG scratch runtime config not verified')
    return {'status':'PASS','policy':scratch['policy'],'runtime_policy':scratch['runtime_policy']}

def validate_provenance_observer(policy, profile, mode, timing, checkpoint, restore, pool, hold, scratch):
    if policy == 'off':return {'active_overlay':False}
    if policy != 'on' or profile != 'M-S-T2-NEXT' or mode != 'GG' or timing != 'late' or checkpoint != 'strong_legal' or restore != 'encoded_credit' or pool != 'on' or hold != 'off' or scratch is not None:
        raise ValueError('unsupported provenance observer scope')
    helper=BENCH/'provenance/diagnostic.py'; manifest=BENCH/'provenance/manifest.json';doc=read(manifest)
    if doc.get('schema')!='osdi_provenance_observer_v1' or doc.get('helper_source')!='bench/provenance/diagnostic.py' or sha(helper)!=doc.get('helper_sha256'):
        raise ValueError('provenance observer source mismatch')
    return {'active_overlay':True,'policy':'on','helper_source':'bench/provenance/diagnostic.py',
            'helper_sha256':doc['helper_sha256'],'source_manifest_sha256':sha(manifest),'bind_read_only':True}


def audit_provenance_observer(host_rows, provenance_rows, scheduler_pid, provenance):
    if not provenance['active_overlay']:return {'status':'NOT_APPLICABLE'}
    checks=[r for r in host_rows if r.get('event')=='osdi_provenance_verified' and r.get('pid')==scheduler_pid]
    if len(checks)!=1 or checks[0].get('provenance')!=provenance:
        raise RuntimeError('provenance helper import not verified against manifest')
    starts=[r for r in provenance_rows if r.get('event')=='provenance_installed' and r.get('pid')==scheduler_pid]
    if len(starts)!=1 or starts[0].get('version')!=1 or starts[0].get('scope')!='GG TP1 cache' or starts[0].get('snapshot_action_limit')!={'raw_pool_capacity':256,'conflict':64,'other':32} or starts[0].get('node_limit')!=32:
        raise RuntimeError('provenance observer startup not verified')
    return {'status':'PASS','helper_sha256':provenance['helper_sha256'],'scheduler_pid':scheduler_pid}


def validate_pool_observer(checkpoint_policy):
    if checkpoint_policy!='strong_legal':raise ValueError('pool observer candidate requires strong_legal')
    base=ROOT/CHECKPOINT_OVERLAY_REL; overlay=ROOT/POOL_OBSERVER_REL; patch=ROOT/POOL_OBSERVER_PATCH; helper=ROOT/POOL_OBSERVER_HELPER
    if sha(base)!=POOL_OBSERVER_BASE_SHA:raise ValueError('pool observer base mismatch')
    patched=subprocess.run(['patch','-s','-o','-',str(base),'-i',str(patch)],capture_output=True,check=True,timeout=10).stdout
    if hashlib.sha256(patched).hexdigest()!=sha(overlay):raise ValueError('pool observer patch mismatch')
    return {'base_sha256':sha(base),'patch_sha256':sha(patch),'effective_source':str(POOL_OBSERVER_REL),
            'effective_sha256':sha(overlay),'helper_source':str(POOL_OBSERVER_HELPER),'helper_sha256':sha(helper),
            'container_target':'/work/'+str(NATIVE_CACHE_REL),'bind_read_only':True}

def selected_checkpoint_manifest(strong, pool_observer):
    if pool_observer['policy']=='off':return strong
    base={'source':strong['effective_source'],'sha256':strong['effective_sha256'],
          'native_base_sha256':strong['base_sha256'],'patch_sha256':strong['patch_sha256']}
    return {**strong,'base_derivation':base,
            'effective_source':pool_observer['effective_source'],
            'effective_sha256':pool_observer['effective_sha256'],
            'container_target':pool_observer['container_target']}

def audit_pool_observer(rows, scheduler_pid, client_end_ns=None, now_unix=None):
    samples=[r for r in rows if r.get('event')=='host_pool_observation' and r.get('pid')==scheduler_pid]
    if len(samples)<2:return {'status':'INCONCLUSIVE','reason':'insufficient scheduler pool samples'}
    if client_end_ns is not None and (type(samples[-1].get('time_unix')) not in (int,float) or samples[-1]['time_unix']*1e9<client_end_ns):
        return {'status':'INCONCLUSIVE','reason':'no pool sample after client completion'}
    if now_unix is not None and not 0<=now_unix-samples[-1].get('time_unix',0)<=4:
        return {'status':'INCONCLUSIVE','reason':'stale pool sample'}
    keys=('observer_errors','unknown_snapshots','unknown_identities','overflow_events')
    if any(not isinstance(r.get('diagnostics_cumulative'),dict) or
           any(type(r['diagnostics_cumulative'].get(k)) is not int or r['diagnostics_cumulative'][k]<0 for k in keys) for r in samples):
        return {'status':'INCONCLUSIVE','reason':'missing pool diagnostics'}
    end=samples[-1]['diagnostics_cumulative']
    if any(any(a['diagnostics_cumulative'][k]>b['diagnostics_cumulative'][k] for k in keys) for a,b in zip(samples,samples[1:])):
        return {'status':'INCONCLUSIVE','reason':'pool diagnostics counter decreased'}
    return {'status':'COMPLETE' if not any(end.values()) else 'PARTIAL',
            'sample_count':len(samples),'bucket_count':sum(len(r.get('buckets',[])) for r in samples),
            'diagnostics_cumulative':end,
            'limitations':'non-atomic snapshots; unknown identities may include unattributed global operations'}

def validate_cpu_codec(policy, backend_snapshot):
    if policy == 'baseline':
        return {'policy':policy,'active_overlay':False}
    if policy != 'optimized':
        raise ValueError('invalid CPU codec policy')
    spec_path=ROOT/'bench/cpu_codec/manifest.json'
    spec=read(spec_path)
    required={'schema':'osdi_cpu_codec_v1','policy':'optimized','abi':'rev3_int4_v1',
              'source':'bench/cpu_codec/rev3_int4_simd.cpp',
              'library_source':'bench/cpu_codec/libcpu_int4.so'}
    if any(type(spec.get(k)) is not type(v) or spec.get(k)!=v for k,v in required.items()):
        raise ValueError('CPU codec manifest scope or ABI differs')
    for key,hash_key in (('source','source_sha256'),('library_source','library_sha256')):
        if sha(ROOT/spec[key])!=spec.get(hash_key):
            raise ValueError('CPU codec source/library differs: '+key)
    wrapper=Path(backend_snapshot).resolve()/'rev3_int4_cpu.py'
    wrapper.relative_to(ROOT)
    return {**spec,'active_overlay':True,'manifest_source':str(spec_path.relative_to(ROOT)),
            'manifest_sha256':sha(spec_path),'wrapper_source':str(wrapper.relative_to(ROOT)),
            'wrapper_sha256':sha(wrapper),'wrapper_target':'/work/'+str(wrapper.relative_to(ROOT)),
            'bind_read_only':True,'runtime_env':'REV3_INT4_CODEC_LIB','runtime_isa':'auto'}


def validate_cpu_restore(backend_snapshot):
    # Validate the full a3 -> encoded credit -> GPU1792 lineage first.
    parent=validate_restore_overlay('encoded_credit_gpu1792',backend_snapshot)
    spec_path=ROOT/'bench/cpu_restore/manifest.json'; spec=read(spec_path)
    required={'schema':'osdi_cpu_restore_v1','policy':'cpu_optimized',
              'base_source':parent['effective_source'],'base_sha256':parent['effective_sha256'],
              'effective_source':'bench/cpu_restore/rev15_restore.py',
              'patch_source':'bench/cpu_restore/rev15_restore.patch',
              'host_restore_reservation_bytes':1408*1024**2,
              'gpu_credit_cap_bytes':1792*1024**2,
              'crc_class_limit_bytes':1792*1024**2,
              'crc_class_limit_policy':'existing_worker_class_limit_unchanged',
              'original_upload_scatter':True}
    if any(type(spec.get(k)) is not type(v) or spec.get(k)!=v for k,v in required.items()):
        raise ValueError('CPU restore manifest scope, parent or physical budgets differ')
    worker=spec.get('worker_overlay',{})
    backend=Path(backend_snapshot).resolve(); backend.relative_to(ROOT)
    worker_required={'base_source':str((backend/'rev15_cpu_workers.py').relative_to(ROOT)),
                     'effective_source':'bench/cpu_restore/rev15_cpu_workers.py',
                     'patch_source':'bench/cpu_restore/rev15_cpu_workers.patch'}
    if any(worker.get(k)!=v for k,v in worker_required.items()):
        raise ValueError('CPU restore worker overlay scope differs')
    for item in (spec,worker):
        for key,hash_key in (('base_source','base_sha256'),('effective_source','effective_sha256'),('patch_source','patch_sha256')):
            path=(ROOT/item[key]).resolve(); path.relative_to(ROOT)
            if sha(path)!=item.get(hash_key):
                raise ValueError('CPU restore overlay SHA differs: '+key)
        applied=subprocess.run(['patch','-s','-o','-',str(ROOT/item['base_source']),'-i',str(ROOT/item['patch_source'])],
                               capture_output=True,check=True,timeout=10).stdout
        if hashlib.sha256(applied).hexdigest()!=item['effective_sha256']:
            raise ValueError('CPU restore source does not match reviewed patch')
    return {**spec,'manifest_source':str(spec_path.relative_to(ROOT)),
            'manifest_sha256':sha(spec_path),'base_derivation':parent,
            'container_target':parent['container_target'],'bind_read_only':True,
            'loaded_by_modes':['GG','CG','CC'],'raw_module_not_applicable':True,
            'worker_overlay':{**worker,'container_target':'/work/'+worker['base_source'],'bind_read_only':True}}


def audit_cpu_codec(rows, mode, codec, threads_per_worker, worker_count, codec_cpus):
    from cpu_policy import cpu_set
    event='osdi_cpu_codec_not_applicable' if mode=='NATIVE_RAW' else 'osdi_cpu_codec_verified'
    selected=[row for row in rows if row.get('event')==event]
    if not selected:
        raise RuntimeError('missing actual CPU codec library evidence')
    for row in selected:
        if row.get('library_sha256')!=codec['library_sha256'] or row.get('library_path')!=codec['library_target']:
            raise RuntimeError('actual CPU codec library identity differs')
        if mode!='NATIVE_RAW' and row.get('actual_isa') not in (0,2,5):
            raise RuntimeError('actual CPU codec ISA differs')
    worker_rows=[]
    if mode!='NATIVE_RAW':
        pids={row.get('pid') for row in rows if row.get('event')=='rev15_runtime_verified'}
        if len(pids)!=1:
            raise RuntimeError('CPU codec scheduler identity is ambiguous')
        pid=next(iter(pids))
        worker_rows=[row for row in selected if row.get('pid')==pid and
                     str(row.get('thread_name','')).startswith('rev15-codec-')]
        expected_names={'rev15-codec-'+str(i) for i in range(worker_count)}
        if len(worker_rows)!=worker_count or {row['thread_name'] for row in worker_rows}!=expected_names:
            raise RuntimeError('missing or duplicate actual codec worker initialization')
        if any(row.get('threads')!=threads_per_worker or row.get('affinity')!=sorted(cpu_set(codec_cpus)) for row in worker_rows):
            raise RuntimeError('actual codec worker native-thread/affinity budget differs')
    return {'status':'PASS','mode':mode,'policy':'optimized','event':event,
            'verified_events':len(selected),'library_sha256':codec['library_sha256'],
            'observed_isa':sorted({row['actual_isa'] for row in selected if 'actual_isa' in row}),
            'threads_per_worker':threads_per_worker,'verified_worker_count':len(worker_rows),
            'auxiliary_pool_codec_constructors':len(selected)-len(worker_rows)}

def validate_restore_overlay(policy, backend_snapshot):
    if policy == 'cpu_optimized':
        return validate_cpu_restore(backend_snapshot)
    if policy not in ('a3','encoded_credit','encoded_credit_gpu1792'):
        raise ValueError('invalid restore policy')
    base=Path(backend_snapshot).resolve()/'rev15_restore.py'
    base.relative_to(ROOT)
    overlay=ROOT/RESTORE_OVERLAY_REL
    if sha(base)!=RESTORE_A3_SHA:
        raise ValueError('a3 restore source differs from reviewed frozen source')
    applied=subprocess.run(['patch','-s','-o','-',str(base),'-i',str(ROOT/RESTORE_PATCH_REL)],
                           capture_output=True,check=True,timeout=10).stdout
    if hashlib.sha256(applied).hexdigest()!=sha(overlay):
        raise ValueError('restore overlay does not match patch applied to a3 source')
    if policy == 'encoded_credit_gpu1792':
        spec_path=ROOT/'bench/restore_gpu_credit/manifest.json'
        spec=read(spec_path)
        required={'schema':'osdi_restore_gpu_credit_v1','policy':'encoded_credit_gpu1792',
                  'base_source':str(RESTORE_OVERLAY_REL),
                  'base_sha256':'0a460f366bae76e46612fe8bd9493983d950d5da9a18916daad070ea6a00843a',
                  'effective_source':'bench/restore_gpu_credit/rev15_restore.py',
                  'patch_source':'bench/restore_gpu_credit/rev15_restore.patch',
                  'host_restore_reservation_bytes':1408*1024**2,
                  'gpu_credit_cap_bytes':1792*1024**2,
                  'crc_class_limit_policy':'existing_worker_class_limit_unchanged',
                  'crc_class_limit_bytes':1792*1024**2,'original_upload_scatter':True,
                  'runtime_env':'REV15_RESTORE_GPU_CREDIT_MB','runtime_value':'1792'}
        if any(type(spec.get(k)) is not type(v) or spec.get(k)!=v for k,v in required.items()):
            raise ValueError('GPU-credit restore manifest scope, budgets or base differ')
        candidate=ROOT/spec['effective_source']; candidate_patch=ROOT/spec['patch_source']
        if sha(overlay)!=spec['base_sha256'] or sha(candidate_patch)!=spec.get('patch_sha256'):
            raise ValueError('GPU-credit restore base or patch SHA differs')
        applied_control=subprocess.run(['patch','-s','-o','-',str(overlay),'-i',str(candidate_patch)],
                                       capture_output=True,check=True,timeout=10).stdout
        if hashlib.sha256(applied_control).hexdigest()!=spec.get('effective_sha256') or sha(candidate)!=spec.get('effective_sha256'):
            raise ValueError('GPU-credit restore overlay differs from reviewed patch')
        return {'policy':policy,'base_source':str(RESTORE_OVERLAY_REL),
                'base_sha256':spec['base_sha256'],'patch_sha256':spec['patch_sha256'],
                'base_derivation':{'policy':'encoded_credit','base_source':str(base.relative_to(ROOT)),
                                   'base_sha256':RESTORE_A3_SHA,'patch_sha256':sha(ROOT/RESTORE_PATCH_REL),
                                   'effective_source':str(RESTORE_OVERLAY_REL),'effective_sha256':sha(overlay)},
                'manifest_source':str(spec_path.relative_to(ROOT)),'manifest_sha256':sha(spec_path),
                'effective_source':spec['effective_source'],'effective_sha256':spec['effective_sha256'],
                **{k:spec[k] for k in ('host_restore_reservation_bytes','gpu_credit_cap_bytes',
                   'crc_class_limit_policy','crc_class_limit_bytes','original_upload_scatter','runtime_env','runtime_value')},
                'container_target':'/work/'+str(base.relative_to(ROOT)),'bind_read_only':True,
                'loaded_by_modes':['GG'],'raw_module_not_applicable':False}
    effective=RESTORE_OVERLAY_REL if policy=='encoded_credit' else base.relative_to(ROOT)
    return {'policy':policy,'base_source':str(base.relative_to(ROOT)),
            'base_sha256':RESTORE_A3_SHA,'patch_sha256':sha(ROOT/RESTORE_PATCH_REL),
            'effective_source':str(effective),'effective_sha256':sha(ROOT/effective),
            'container_target':'/work/'+str(base.relative_to(ROOT)),'bind_read_only':True,
            'loaded_by_modes':['GG','CG','CC'],'raw_module_not_applicable':True}


def audit_restore_module(rows, mode, restore):
    expected_event = 'osdi_restore_module_not_applicable' if mode == 'NATIVE_RAW' else 'osdi_restore_module_verified'
    relevant = [row for row in rows if row.get('event') in
                ('osdi_restore_module_verified','osdi_restore_module_not_applicable')]
    selected = [row for row in relevant if row.get('event') == expected_event]
    if not selected or len(selected) != len(relevant):
        raise RuntimeError('missing or inconsistent runtime restore module evidence')
    for row in selected:
        if row.get('policy') != restore['policy']:
            raise RuntimeError('runtime restore policy does not match plan')
        key = 'expected_sha256' if mode == 'NATIVE_RAW' else 'sha256'
        if row.get(key) != restore['effective_sha256']:
            raise RuntimeError('runtime restore module SHA does not match manifest')
        if mode != 'NATIVE_RAW' and row.get('module_path') != restore['container_target']:
            raise RuntimeError('runtime restore module path does not match mount target')
    extra={}
    if restore['policy']=='encoded_credit_gpu1792':
        policies=[row for row in rows if row.get('event')=='rev15_restore_gpu_credit_policy']
        expected={'enabled':True,'mode':'GG',
                  'host_restore_reservation_bytes':restore['host_restore_reservation_bytes'],
                  'gpu_credit_cap_bytes':restore['gpu_credit_cap_bytes']}
        if not policies or any(any(type(row.get(k)) is not type(v) or row.get(k)!=v for k,v in expected.items()) for row in policies):
            raise RuntimeError('actual GPU-credit control configuration differs from manifest')
        extra['gpu_credit_policy_verified_events']=len(policies)
    if restore['policy']=='cpu_optimized' and mode!='NATIVE_RAW':
        workers=[row for row in rows if row.get('event')=='osdi_cpu_restore_worker_verified']
        spec=restore['worker_overlay']
        if not workers or any(row.get('module_path')!=spec['container_target'] or row.get('sha256')!=spec['effective_sha256'] for row in workers):
            raise RuntimeError('actual CPU restore worker module differs')
        if mode in ('GG','CG'):
            policies=[row for row in rows if row.get('event')=='rev15_restore_gpu_credit_policy']
            expected={'enabled':True,'mode':mode,
                      'host_restore_reservation_bytes':restore['host_restore_reservation_bytes'],
                      'gpu_credit_cap_bytes':restore['gpu_credit_cap_bytes']}
            if not policies or any(any(type(row.get(k)) is not type(v) or row.get(k)!=v for k,v in expected.items()) for row in policies):
                raise RuntimeError('actual CPU optimized GG/CG GPU credit differs')
            extra['gpu_credit_policy_verified_events']=len(policies)
        parallel=[row for row in rows if row.get('event')=='rev15_cpu_restore_parallel_policy']
        expected={'mode':mode,'enabled':mode=='CC','total_codec_threads':restore['cpu_total_threads']}
        if not parallel or any(any(type(row.get(k)) is not type(v) or row.get(k)!=v for k,v in expected.items()) for row in parallel):
            raise RuntimeError('actual CPU restore parallel policy differs')
        if any(row.get('max_shards')!=(restore['cpu_workers'] if mode=='CC' else 1) for row in parallel):
            raise RuntimeError('actual CC restore shard bound differs')
        extra['cpu_restore_worker_verified_events']=len(workers)
        extra['cpu_restore_parallel_verified_events']=len(parallel)
    return {'status':'PASS','mode':mode,'policy':restore['policy'],
            'event':expected_event,'verified_events':len(selected),
            'effective_sha256':restore['effective_sha256'],**extra}


def validate_checkpoint_overlay(policy):
    if policy not in ('guard','strong_legal'):
        raise ValueError('invalid checkpoint policy')
    base=ROOT/NATIVE_CACHE_REL; overlay=ROOT/CHECKPOINT_OVERLAY_REL
    if sha(base)!=NATIVE_CACHE_SHA:
        raise ValueError('unified cache runtime differs from the reviewed frozen source')
    # Verify the bundled patch really transforms the locked base into the
    # bundled overlay. No writes to the base or shared runtime are performed.
    applied=subprocess.run(['patch','-s','-o','-',str(base),'-i',str(ROOT/CHECKPOINT_PATCH_REL)],
                           capture_output=True,check=True,timeout=10).stdout
    actual=hashlib.sha256(applied).hexdigest()
    if actual!=sha(overlay):raise ValueError('checkpoint overlay does not match patch applied to locked source')
    effective=CHECKPOINT_OVERLAY_REL if policy=='strong_legal' else NATIVE_CACHE_REL
    return {'policy':policy,'effective_source':str(effective),
            'effective_sha256':sha(ROOT/effective),'base_sha256':NATIVE_CACHE_SHA,
            'patch_sha256':sha(ROOT/CHECKPOINT_PATCH_REL),
            'container_target':'/work/'+str(NATIVE_CACHE_REL),
            'bind_read_only':True,'observer':'checkpoint_observe for both policies'}



def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def validate_backend(path,development_smoke=False):
    backend=Path(path).resolve(); rel=backend.relative_to(ROOT)
    if rel==Path('rev15/experimental'):
        if not development_smoke:raise ValueError('development backend requires --development-smoke')
        return {'frozen':False,'reason':'mutable development snapshot'}
    if len(rel.parts)!=3 or rel.parts[0]!='rev15' or not re.fullmatch(r'backend-[a-zA-Z0-9_-]+',rel.parts[1]) or rel.parts[2]!='experimental':
        raise ValueError('backend must be rev15/backend-<tag>/experimental')
    manifest=backend.parent/'backend-manifest.json'
    doc=json.loads(manifest.read_text());expected=doc.get('source_sha256')
    if not isinstance(expected,dict) or not expected:raise ValueError('backend manifest missing source_sha256')
    resolved={}
    for relpath,digest in expected.items():
        if not relpath.startswith('experimental/') or Path(relpath).is_absolute():raise ValueError('backend manifest entry outside experimental/')
        p=(backend.parent/relpath).resolve()
        try:p.relative_to(backend.parent)
        except ValueError:raise ValueError('backend manifest path escapes snapshot')
        if not p.is_file() or sha(p)!=digest:raise ValueError('backend source missing or hash mismatch: '+relpath)
        resolved[p]=digest
    files=[p for p in backend.rglob('*') if p.is_file() and '__pycache__' not in p.parts and not p.name.startswith('._')]
    if any(p.is_symlink() for p in files):raise ValueError('backend snapshot may not use symlinked files')
    actual={p.resolve() for p in files}
    if not actual<=set(resolved):raise ValueError('backend manifest misses files: '+repr(sorted(str(p) for p in actual-set(resolved))))
    return {'frozen':True,'manifest':str(manifest),'manifest_sha256':sha(manifest),'verified_files':len(resolved)}


def call(url,path,timeout=3):
    with urllib.request.urlopen(url+path,timeout=timeout) as r:return r.read()


def ensure_container_running(cid):
    state=subprocess.check_output(['docker','inspect','-f','{{.State.Running}}',cid],text=True,timeout=3,stderr=subprocess.PIPE).strip()
    if state!='true':raise RuntimeError('server exited during workload')


def cleanup_owned_ssd(ssd,run_id):
    if not valid_id(run_id) or ssd.name!=run_id or ssd.parent.resolve()!=Path(SSD_ROOT).resolve():
        raise ValueError('refusing to clean outside the owned run SSD directory')
    cleaner=run_id+'-cleaner'
    try:
        subprocess.run(['docker','run','--rm','--name',cleaner,'--label','osdi.run='+run_id,
            '--network','none','-e','NVIDIA_VISIBLE_DEVICES=none','-e','CUDA_VISIBLE_DEVICES=',
            '-v',f'{ssd}:/ssd','--entrypoint','/bin/sh',IMAGE,'-c','find /ssd -mindepth 1 -delete'],
            check=True,timeout=8,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        ssd.rmdir()  # proves the run-owned shard directory is empty
    except BaseException:
        try:subprocess.run(['docker','rm','-f',cleaner],timeout=3,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        except Exception:pass
        raise


def numa_resident_bytes(text):
    """Approximate resident bytes by node using each mapping's kernel page size."""
    result={}
    for line in text.splitlines():
        pagesize=re.search(r'(?:^|\s)kernelpagesize_kB=(\d+)',line)
        if not pagesize:continue
        size=int(pagesize.group(1))*1024
        for node,pages in re.findall(r'(?:^|\s)N(\d+)=(\d+)',line):
            result[node]=result.get(node,0)+int(pages)*size
    return result


def sample_process(pid,include_numa):
    base=Path('/proc')/str(pid);result={'pid':pid,'threads':[]}
    try:
        status=(base/'status').read_text()
        for key in ('Name','Threads','VmRSS','Cpus_allowed_list','Mems_allowed_list'):
            m=re.search(r'^'+key+r':\s*(.*)$',status,re.MULTILINE)
            if m:result[key]=m.group(1)
        if include_numa:result['numa_resident_bytes']=numa_resident_bytes((base/'numa_maps').read_text())
        try:result['io_counters']=(base/'io').read_text()
        except OSError as exc:result['io_error']=repr(exc)
        for task in (base/'task').iterdir():
            try:
                stat=(task/'stat').read_text();end=stat.rfind(')');parts=stat[end+2:].split()
                st=(task/'status').read_text();m=re.search(r'^Cpus_allowed_list:\s*(.*)$',st,re.MULTILINE)
                result['threads'].append({'tid':int(task.name),'comm':stat[stat.find('(')+1:end],
                                          'cpu_ticks':int(parts[11])+int(parts[12]),
                                          'cpus_allowed':m.group(1) if m else None})
            except (OSError,ValueError,IndexError):pass
    except OSError as exc:result['error']=repr(exc)
    return result


def base_sampler(out,cid,gpu_index,stop):
    """Read-only service sampler; counters are observational and not SM contention."""
    step=0
    while not stop.is_set():
        row={'time_unix':time.time(),'cpu_clock_ticks_per_second':os.sysconf('SC_CLK_TCK')}
        try:
            row['gpu']=subprocess.check_output(['nvidia-smi','-i',str(gpu_index),
                '--query-gpu=index,uuid,utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu',
                '--format=csv,noheader,nounits'],text=True,timeout=3,stderr=subprocess.PIPE).strip()
        except Exception as exc:row['gpu_error']=repr(exc)
        try:
            top=subprocess.check_output(['docker','top',cid,'-eo','pid,ppid,comm'],text=True,timeout=3,stderr=subprocess.PIPE)
            row['docker_top']=top
            pids=[int(line.split()[0]) for line in top.splitlines()[1:] if line.split() and line.split()[0].isdigit()]
            row['processes']=[sample_process(pid,step%5==0) for pid in pids]
        except Exception as exc:row['process_error']=repr(exc)
        try:row['ssd_free_bytes']=shutil.disk_usage('/var').free
        except OSError as exc:row['disk_error']=repr(exc)
        try:row['host_diskstats']=Path('/proc/diskstats').read_text()
        except OSError as exc:row['diskstats_error']=repr(exc)
        with (out/'runtime-metrics.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        step+=1;stop.wait(3)


def summarize_traffic(rows):
    """Keep separate event counters and byte fields; never infer completion."""
    from collections import Counter,defaultdict
    counts=Counter(r.get('event','unknown') for r in rows)
    fields=('raw_bytes','d2h_bytes','encoded_bytes','compressed_bytes','bytes','state_bytes')
    byte_sums=defaultdict(Counter)
    for row in rows:
        name=row.get('event','unknown')
        for field in fields:
            value=row.get(field)
            if type(value) is int and value>=0:byte_sums[name][field]+=value
    return {'counts':dict(counts),'reported_bytes_by_event':{k:dict(v) for k,v in byte_sums.items()},
            'limitations':'Each event type is accounted independently; missing byte fields are unknown, not zero, and must not be summed across event types.'}


def valid_id(value):
    return bool(re.fullmatch(r'osdi-[A-Za-z0-9][A-Za-z0-9_-]{0,110}', value))


def ssd_guard(out, expected_cap_gib):
    rows=read_trace(out/'rev18-ssd.jsonl', live=True)
    if any(r.get('event') in ('rev18_ssd_breach','rev18_ssd_measurement_error') for r in rows):
        raise RuntimeError('SSD occupancy ceiling breached or measurement failed')
    values=[r for r in rows if r.get('event')=='rev18_ssd_measure']
    if not values:
        raise RuntimeError('SSD occupancy measurement absent')
    last=values[-1]
    if (type(last.get('allocated_bytes')) is not int or last['allocated_bytes']<0
            or last.get('ceiling_bytes')!=expected_cap_gib*1024**3 or last.get('path')!='/ssd/cache'
            or last['allocated_bytes']>=last['ceiling_bytes']):
        raise RuntimeError('invalid or exceeded SSD occupancy budget')


def mamba_mirror_source(a):
    location = getattr(a, 'mamba_mirror_source', None)
    ring = getattr(a, 'restore_state_ring', 0)
    observe_victim = getattr(a, 'observe_mamba_victim', False)
    prefer_mirror = getattr(a, 'prefer_mamba_mirror', False)
    observe_backup = getattr(a, 'observe_mamba_backup_victim', False)
    fallback_mirror = getattr(a, 'fallback_mamba_mirror', False)
    if location is None:
        if ring or observe_victim or prefer_mirror or observe_backup or fallback_mirror:
            raise ValueError('Mamba experiment requires the guarded private binding')
        return None
    path = (ROOT/location).resolve(strict=True)
    path.relative_to(ROOT/'analysis'/'osdi-layer-checkpoint-20261121')
    variants = {'M-LAYER-BRANCH-LONG-GAP-MIRROR': (0, False, False, False, False),
                'M-RESTORE-PRESSURE-MIRROR': (0, False, False, False, False),
                'M-RESTORE-PRESSURE-FIXED-RING': (2, False, False, False, False),
                'M-RESTORE-PRESSURE-VICTIM-TRACE': (0, True, False, False, False),
                'M-RESTORE-PRESSURE-MIRROR-FIRST': (0, True, True, False, False),
                'M-RESTORE-HELDOUT-REFERENCE': (0, True, False, True, False),
                'M-RESTORE-HELDOUT-FIXED-RING': (2, True, False, True, False),
                'M-RESTORE-HELDOUT-ADMISSION-COMMIT': (2, True, False, True, False),
                'M-RESTORE-HELDOUT-FIXED-WIRE': (2, True, False, True, False),
                'M-RESTORE-HELDOUT-WINDOW-WIRE': (2, True, False, True, False),
                'M-RESTORE-HELDOUT-MIRROR': (0, True, False, True, True)}
    controls = (ring, observe_victim, prefer_mirror, observe_backup, fallback_mirror)
    if (a.mode != 'GG' or a.prefetch_timing != 'late' or a.restore_policy != 'cpu_optimized'
            or a.pool_observer != 'on'
            or variants.get(a.profile) != controls
            or getattr(a, 'restore_state_credit', 0)):
        raise ValueError('guarded Mamba controls require their matching strong GG profile')
    if sha(path) != a.mamba_mirror_sha256:
        raise ValueError('guarded mirror binding SHA mismatch')
    return path


def sources(a):
    validate_checkpoint_overlay(a.checkpoint_policy)
    if a.pool_observer=='on':validate_pool_observer(a.checkpoint_policy)
    elif a.pool_observer!='off':raise ValueError('invalid pool observer mode')
    validate_ready_hold(a.hold_policy,a.pool_observer,a.checkpoint_policy)
    validate_prefetch_timing(a.prefetch_timing,a.profile,a.checkpoint_policy,a.pool_observer,a.hold_policy)
    validate_restore_overlay(a.restore_policy,a.backend_snapshot)
    validate_cpu_codec(getattr(a,'cpu_codec_policy','baseline'),a.backend_snapshot)
    validate_cpu_affinity(ROOT,a.backend_snapshot,getattr(a,'cpu_preset','baseline8'))
    validate_encode_scope(getattr(a,'encode_placement','default'),[a.mode],a.restore_policy,getattr(a,'cpu_codec_policy','baseline'),getattr(a,'gg_pack_scratch',None))
    selected_placement(a)
    validate_gg_scratch(getattr(a,'gg_pack_scratch',None),a.profile,a.mode,a.prefetch_timing,a.checkpoint_policy,a.restore_policy,a.hold_policy,a.backend_snapshot)
    validate_provenance_observer(getattr(a,'provenance_observer','off'),a.profile,a.mode,a.prefetch_timing,a.checkpoint_policy,a.restore_policy,a.pool_observer,a.hold_policy,getattr(a,'gg_pack_scratch',None))
    backend=Path(a.backend_snapshot).resolve()
    paths=[p for p in backend.rglob('*') if p.is_file() and '__pycache__' not in p.parts and not p.name.startswith('._')]
    paths += [backend.parent/'backend-manifest.json', *bundle_files()]
    mirror = mamba_mirror_source(a)
    if mirror is not None:
        paths.append(mirror)
    runtime=ROOT/'env/sglang/lib/python3.12/site-packages/sglang/srt'
    native=[runtime/x for x in ('mem_cache/unified_radix_cache.py','mem_cache/l2_transfer.py',
        'managers/cache_controller.py','mem_cache/hybrid_cache/hybrid_cache_controller.py',
        'mem_cache/hybrid_cache/hybrid_pool_assembler.py','mem_cache/memory_pool_host.py','mem_cache/memory_pool.py',
        'mem_cache/kv_cache_configurator.py','environ.py',
        'observability/req_time_stats.py','managers/scheduler.py','managers/scheduler_components/batch_result_processor.py',
        'mem_cache/base_prefix_cache.py','mem_cache/utils.py','mem_cache/radix_cache.py',
        'mem_cache/cpp_utils/native_hash.py','mem_cache/cpp_utils/hash_binding.cpp',
        'mem_cache/storage/nixl/hicache_nixl.py','mem_cache/storage/nixl/nixl_cleaner.py',
        'managers/schedule_batch.py','managers/schedule_policy.py','managers/scheduler_components/output_streamer.py',
        # Always locked, so S-S/M-S/L dependency discovery captures TF owners too.
        'entrypoints/openai/serving_chat.py','entrypoints/openai/protocol.py','entrypoints/openai/utils.py',
        'entrypoints/http_server.py','managers/tokenizer_manager.py','managers/io_struct.py',
        'managers/scheduler_components/logprob_result_processor.py',
        'layers/logits_processor.py','layers/logprob_processor.py',
        'mem_cache/storage/nixl/nixl_utils.py','mem_cache/buffer_mode/storage_existence_cache.py')]
    native += list((runtime/'mem_cache/rust_tree_core').glob('*.py')) + list((runtime/'mem_cache/rust_tree_core').glob('*.so'))
    native += list((runtime/'mem_cache/unified_cache').rglob('*.py')) + list((runtime/'mem_cache/pool_host').rglob('*.py'))
    paths += native
    if getattr(a,'service_codec',None)==hq_entry.FORMAT:
        hq_entry.validate(ROOT)
        paths += hq_entry.dependency_sources(ROOT)
    # All modes freeze the same library, even if the native arm does not load it.
    paths.append(ROOT/'rev9/build/librev9_int4_range.so')
    from replay import source_files
    paths += source_files(Path(a.probe_config))
    if not all(p.is_file() for p in paths):
        raise RuntimeError('missing runtime source: '+repr([str(p) for p in paths if not p.is_file()]))
    return list(dict.fromkeys(paths))



def sampler(out, cid, gpu_index, stop):
    # Per-run allocated SSD bytes and filesystem free are sampled, not exact peaks.
    def disk_sampler():
        path = Path(SSD_ROOT) / out.name
        while not stop.is_set():
            row = {'time_unix': time.time(), 'scope': str(path)}
            try:
                row['allocated_bytes'] = int(subprocess.check_output(
                    ['du', '-s', '-B1', '-x', str(path)], text=True, timeout=4).split()[0])
                row['filesystem_free_bytes'] = __import__('shutil').disk_usage(path).free
            except Exception as exc:
                row['error'] = repr(exc)
            with (out / 'rev16-ssd-samples.jsonl').open('a') as f:
                f.write(json.dumps(row, allow_nan=False) + '\n')
            stop.wait(10)
    def metrics_sampler():
        port = json.loads((out / 'manifest.json').read_text())['config']['port']
        while not stop.is_set():
            row = {'start_unix': time.time()}
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/metrics', timeout=2) as resp:
                    raw = resp.read().decode('utf-8')
                names = ('sglang:num_queue_reqs', 'sglang:num_running_reqs',
                         'sglang:realtime_tokens_total', 'sglang:generation_tokens_total')
                row['lines'] = [line for line in raw.splitlines() if any(
                    line.startswith(name + ' ') or line.startswith(name + '{') for name in names)]
            except Exception as exc:
                row['error'] = repr(exc)
            row['end_unix'] = time.time()
            with (out / 'rev16-periodic-metrics.jsonl').open('a') as f:
                f.write(json.dumps(row, allow_nan=False) + '\n')
            stop.wait(2)
    threads = [threading.Thread(target=fn, daemon=True) for fn in (disk_sampler, metrics_sampler)]
    for thread in threads:
        thread.start()
    try:
        base_sampler(out, cid, gpu_index, stop)
    finally:
        for thread in threads:
            thread.join(timeout=5)


def foreground_idle(path, client_end_ns, now_ns):
    try:
        rows = read_trace(path, live=True)
    except (OSError, ValueError) as exc:
        return {'status':'INCONCLUSIVE', 'reason':f'scheduler trace unavailable: {exc!r}'}
    if any(row.get('event') == 'rev19_observation_error' for row in rows):
        return {'status':'INCONCLUSIVE', 'reason':'scheduler observation error'}
    rows = [r for r in rows if r.get('event')=='rev19_scheduler_snapshot'
            and type(r.get('wall_ns')) is int and r['wall_ns'] >= client_end_ns]
    fields = ('pressure_waiting_rids','pressure_executing_rids','foreground_waiting_rids',
              'foreground_executing_rids','foreground_running_rids')
    def valid(r):
        return (r.get('snapshot_kind') in ('idle','after_run') and r.get('foreground_idle') is True
                and type(r.get('pid')) is int and type(r.get('monotonic_ns')) is int
                and all(isinstance(r.get(k),list) and len(r[k])==0 for k in fields))
    tail=[]
    for row in reversed(rows):
        if not valid(row): break
        if tail and (row['pid'] != tail[-1]['pid'] or row['monotonic_ns'] >= tail[-1]['monotonic_ns']
                     or row['wall_ns'] >= tail[-1]['wall_ns']
                     or tail[-1]['monotonic_ns']-row['monotonic_ns'] > 4_000_000_000): break
        tail.append(row)
    if len(tail)<2 or tail[0]['monotonic_ns']-tail[-1]['monotonic_ns'] < 1_000_000_000:
        return {'status':'INCONCLUSIVE','reason':'foreground idle not continuously observed for one second'}
    if not 0 <= now_ns-tail[0]['wall_ns'] <= 4_000_000_000:
        return {'status':'INCONCLUSIVE','reason':'foreground sample stale or future'}
    return {'status':'PASS','sample_count':len(tail),
            'observed_seconds':(tail[0]['monotonic_ns']-tail[-1]['monotonic_ns'])/1e9,
            'earliest_wall_ns':tail[-1]['wall_ns'], 'latest_wall_ns':tail[0]['wall_ns'], 'pid':tail[0]['pid']}


def combined_drain(qpath, scheduler_path, mode, client_end_ns, require_ready_hold=False):
    now=time.time()
    try:
        rows=[r for r in read_trace(qpath,live=True)
              if type(r.get('time_unix')) in (int,float) and r['time_unix']*1e9 >= client_end_ns]
        background=audit_quiescence(rows,mode,now_unix=now,require_ready_hold=require_ready_hold)
    except (OSError,ValueError,TypeError) as exc:
        background={'status':'INCONCLUSIVE','reason':f'background trace unavailable: {exc!r}'}
    foreground=foreground_idle(scheduler_path,client_end_ns,time.time_ns())
    if background.get('status') == foreground.get('status') == 'PASS':
        samples = [r for r in rows if r.get('event') == 'rev15_quiescence' and r.get('mode') == mode]
        tail = samples[-background['sample_count']:]
        times = [r['time_unix'] for r in tail]
        contiguous = len(times) >= 2 and all(0 < b-a <= 4 for a,b in zip(times,times[1:]))
        overlap = min(round(times[-1]*1e9),foreground['latest_wall_ns']) - max(round(times[0]*1e9),foreground['earliest_wall_ns'])
        same_scheduler = foreground.get('pid') == (background.get('last_sample') or {}).get('pid')
        if contiguous and same_scheduler and overlap >= 1_000_000_000:
            return {**background,'foreground':foreground,'client_end_ns':client_end_ns,'joint_idle_seconds':overlap/1e9}
        return {'status':'INCONCLUSIVE','reason':'foreground/background zero samples lack one second of overlapping coverage',
                'background':background,'foreground':foreground,'client_end_ns':client_end_ns}
    return {'status':'INCONCLUSIVE','reason':'foreground or background idle unverified',
            'background':background,'foreground':foreground,'client_end_ns':client_end_ns}


def resolved_capacity_audit(a, scheduler_check, mode_check):
    """Reconcile automatic/explicit state sizing with actual Host backing.

    The immutable plan records the requested policy.  This separate artifact
    records the resolved pool sizes; automatic sizing never inherits the old
    128-slot geometry.  Native budget events remain the physical authority.
    """
    from capacity import estimate
    slots = scheduler_check.get('resolved_device_state_slots')
    budget = mode_check.get('cache_budget')
    errors = []
    derived = None
    if scheduler_check.get('status') != 'PASS' or type(slots) is not int or slots < 1:
        errors.append('resolved device-state allocation is unverified')
    else:
        derived = estimate(a.hbm_tokens, slots, a.host_gb, a.mode,
                           a.raw_pool_mb, a.restore_mb,
                           host_kv_percent=getattr(a, 'host_kv_percent', None))
    if mode_check.get('status') != 'PASS' or not isinstance(budget, dict):
        errors.append('actual physical Host budget is unverified')
    elif derived is not None:
        for field in ('pool_backing_bytes', 'raw_host_backing_bytes',
                      'restore_capacity_reserved_bytes', 'metadata_allowance_bytes',
                      'cache_data_and_reservations_bytes'):
            if budget.get(field) != derived[field]:
                errors.append('resolved geometry differs from actual Host allocation: ' + field)
        if (budget.get('host_total_cap_bytes') != a.host_total_mb * 1024**2
                or budget.get('budget_pass') is not True
                or derived['required_total_bytes'] > a.host_total_mb * 1024**2):
            errors.append('resolved Host allocation exceeds or changes the physical budget')
    return {'schema': 'osdi_resolved_cache_capacity_v1',
            'status': 'FAIL' if errors else 'PASS',
            'state_allocation_policy': 'sglang_auto' if a.mamba_cache is None else 'explicit',
            'requested_device_state_slots': a.mamba_cache,
            'resolved_device_state_slots': slots,
            'observed_effective_max_running_per_dp': scheduler_check.get('observed_effective_max_running_per_dp'),
            'geometry_from_resolved_device_pools': derived,
            'observed_physical_host_budget': budget,
            'errors': errors,
            'note': 'Physical allocation verification only; workload pressure, adopted recovery and performance remain separate qualifications.'}


def run(a):
    if not valid_id(a.run_id):raise ValueError('invalid run id')
    if a.mode not in ('NATIVE_RAW','GG','CG','CC'):raise ValueError('invalid mode')
    validate_cpu_options(a)
    validate_encode_scope(getattr(a,'encode_placement','default'),[a.mode],a.restore_policy,getattr(a,'cpu_codec_policy','baseline'),getattr(a,'gg_pack_scratch',None))
    if not 64<=a.raw_pool_mb<=65536:
        raise ValueError('unsupported preregistered staging budget')
    if not 120<=a.hard_seconds<=14400:raise ValueError('invalid configured hard wall bound')
    verify_deployment()
    started=time.monotonic(); hard_end=min(started+a.hard_seconds,a.deadline_monotonic or float('inf'))
    if hard_end-started<50:raise TimeoutError('no time for startup and cleanup')
    deadline=hard_end-35
    def alarm(signum,frame):raise TimeoutError('bounded run work deadline reached; starting cleanup')
    signal.signal(signal.SIGALRM,alarm);signal.signal(signal.SIGTERM,alarm);signal.signal(signal.SIGINT,alarm)
    signal.setitimer(signal.ITIMER_REAL,max(.01,deadline-time.monotonic()))
    out=ROOT/'analysis'/a.run_id;out.mkdir();ssd=Path(SSD_ROOT)/a.run_id
    status=1;cid=None;child=None;lock=None;cpu_locks=[];backend_check={'frozen':False};sampler_thread=None;sampler_stop=threading.Event();cleanup=[];mode_check={'status':'INCONCLUSIVE'};drain={'status':'INCONCLUSIVE'}
    try:
        backend_check=validate_backend(a.backend_snapshot,a.development_smoke)
        (out/'backend-check.json').write_text(json.dumps(backend_check,indent=2)+'\n')
        if (Path(a.backend_snapshot)/'host_override_v15/sitecustomize.py').is_file() is False:raise RuntimeError('missing Rev15 entrypoint')
        private_binding=None
        if backend_check['frozen']:
            private=Path(a.backend_snapshot).resolve()/'build/librev15_mem_cache.so'
            if not private.is_file():raise RuntimeError('frozen backend lacks private native binding')
            private_binding={'path':'/work/'+str(private.relative_to(ROOT)),'sha256':sha(private)}
        mirror = mamba_mirror_source(a)
        if mirror is not None:
            if private_binding is None:
                raise RuntimeError('mirror arm requires the audited private binding entry point')
            private_binding = {**private_binding, 'sha256': a.mamba_mirror_sha256}
        cfg=json.loads(Path(a.probe_config).read_text())
        if float(cfg['total_s'])+35>=a.hard_seconds:raise ValueError('probe leaves no room for startup/cleanup')
        lock=open(ROOT/f'rev12/gpu{a.gpu_index}.lock','a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cpu_locks=lock_cpu_resources(a,ROOT)
        busy=subprocess.check_output(['nvidia-smi','-i',str(a.gpu_index),'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=5).strip()
        if busy:raise RuntimeError('GPU busy: '+busy)
        gpu_uuid=subprocess.check_output(['nvidia-smi','-i',str(a.gpu_index),'--query-gpu=uuid','--format=csv,noheader'],text=True,timeout=5).strip()
        if shutil.disk_usage('/var').free<110*2**30:raise RuntimeError('SSD reserve')
        with socket.socket() as s:s.bind(('127.0.0.1',a.port))
        restore=validate_restore_overlay(a.restore_policy,a.backend_snapshot)
        if a.restore_policy=='cpu_optimized':
            restore['cpu_workers']=a.cpu_workers
            restore['cpu_total_threads']=a.cpu_total_threads
        a.restore_effective_sha=restore['effective_sha256']
        if restore.get('worker_overlay'):
            a.cpu_restore_worker_manifest=json.dumps(restore['worker_overlay'],sort_keys=True)
        affinity=validate_cpu_affinity(ROOT,a.backend_snapshot,getattr(a,'cpu_preset','baseline8'))
        if affinity['active_overlay']:a.cpu_affinity_manifest=json.dumps(affinity,sort_keys=True)
        placement=selected_placement(a)
        placement_research=getattr(a,'placement_policy','off')!='off'
        if placement['active_overlay']:
            if placement_research:
                placement['helper_targets']={name:f"/work/analysis/{a.run_id}/launch-sources/{item['source']}"
                                             for name,item in placement['helpers'].items()}
                a.placement_policy_manifest=json.dumps(placement,sort_keys=True)
            else:
                placement['helper_target']=f"/work/analysis/{a.run_id}/launch-sources/{placement['helper']['source']}"
                a.encode_placement_manifest=json.dumps(placement,sort_keys=True)
        cpu_codec=validate_cpu_codec(getattr(a,'cpu_codec_policy','baseline'),a.backend_snapshot)
        if cpu_codec['active_overlay']:
            cpu_codec['library_target']=f"/work/analysis/{a.run_id}/launch-sources/{cpu_codec['library_source']}"
            a.cpu_codec_manifest=json.dumps(cpu_codec,sort_keys=True)
        hq_spec=None
        if getattr(a,'service_codec',None)==hq_entry.FORMAT:
            hq_spec=hq_entry.validate(ROOT)
            hq_spec['target']=f'/work/analysis/{a.run_id}/launch-sources/bench/natural_pressure'
            a.hq_service_manifest=json.dumps(hq_spec,sort_keys=True)
        scratch=validate_gg_scratch(getattr(a,'gg_pack_scratch',None),a.profile,a.mode,a.prefetch_timing,a.checkpoint_policy,a.restore_policy,a.hold_policy,a.backend_snapshot)
        if scratch['active_overlay']:a.gg_scratch_manifest=json.dumps(scratch,sort_keys=True)
        provenance=validate_provenance_observer(getattr(a,'provenance_observer','off'),a.profile,a.mode,a.prefetch_timing,a.checkpoint_policy,a.restore_policy,a.pool_observer,a.hold_policy,getattr(a,'gg_pack_scratch',None))
        if provenance['active_overlay']:
            provenance['helper_target']=f"/work/analysis/{a.run_id}/launch-sources/{provenance['helper_source']}"
            a.provenance_manifest=json.dumps(provenance,sort_keys=True)
        hold=validate_ready_hold(a.hold_policy,a.pool_observer,a.checkpoint_policy)
        timing=validate_prefetch_timing(a.prefetch_timing,a.profile,a.checkpoint_policy,a.pool_observer,a.hold_policy)
        if timing['active_overlay']:
            timing['helper_target']=f'/work/analysis/{a.run_id}/launch-sources/{timing["helper_source"]}'
            prior=hold['modules']['scheduler']
            hold['modules']['scheduler']={**prior,
                'base_derivation':{'source':prior['overlay'],'sha256':prior['effective_sha256'],
                                   'original_base':prior['base'],'original_base_sha256':prior['base_sha256'],
                                   'original_patch':prior['patch'],'original_patch_sha256':prior['patch_sha256']},
                'base':timing['base_source'],'base_sha256':timing['base_sha256'],
                'patch':'bench/prefetch_timing/scheduler.patch','patch_sha256':timing['patch_sha256'],
                'overlay':timing['effective_source'],'effective_sha256':timing['effective_sha256']}
        a.prefetch_timing_manifest=json.dumps(timing,sort_keys=True) if timing['active_overlay'] else ''
        if hold['active_overlay']:
            hold['modules']['helper']['target']=f'/work/analysis/{a.run_id}/launch-sources/bench/ready_hold/ready_hold.py'
        a.hold_manifest=json.dumps(hold,sort_keys=True) if hold['active_overlay'] else ''
        pool_observer={'policy':'off'}
        if a.pool_observer=='on':
            pool_observer={'policy':'on',**validate_pool_observer(a.checkpoint_policy),
                           'helper_target':f'/work/analysis/{a.run_id}/launch-sources/{POOL_OBSERVER_HELPER}'}
        if hold['active_overlay']:
            prior_pool=pool_observer
            cache_hold=hold['modules']['cache']
            pool_observer={**prior_pool,'base_derivation':{'source':prior_pool['effective_source'],'sha256':prior_pool['effective_sha256'],'patch_sha256':prior_pool['patch_sha256']},
                           'effective_source':cache_hold['overlay'],'effective_sha256':cache_hold['effective_sha256']}
        a.pool_observer_manifest=json.dumps(pool_observer,sort_keys=True) if a.pool_observer=='on' else ''
        ssd.mkdir();launch=build_launch(a);(out/'server.sh').write_text(launch)
        inputs=sources(a)
        checkpoint=validate_checkpoint_overlay(a.checkpoint_policy)
        checkpoint=selected_checkpoint_manifest(checkpoint,pool_observer)
        manifest={'config':vars(a),'gpu_uuid':gpu_uuid,'image':IMAGE,'model':MODEL,'bundle':verify_deployment(),'checkpoint':checkpoint,'restore':restore,'pool_observer':pool_observer,'ready_hold':hold,'prefetch_timing':timing,'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in inputs}}
        if affinity['active_overlay']:manifest['cpu_affinity']=affinity
        if placement['active_overlay']:manifest['placement_policy' if placement_research else 'encode_placement']=placement
        if cpu_codec['active_overlay']:manifest['cpu_codec']=cpu_codec
        if hq_spec:manifest['hq_service']=hq_spec
        if restore.get('worker_overlay'):manifest['cpu_restore_worker']=restore['worker_overlay']
        if scratch['active_overlay']:manifest['gg_scratch']=scratch
        if provenance['active_overlay']:manifest['provenance_observer']=provenance
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        for p in inputs:
            dest=out/'launch-sources'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
        effective_copy=out/'launch-sources'/checkpoint['effective_source']
        if sha(effective_copy)!=checkpoint['effective_sha256']:
            raise RuntimeError('frozen checkpoint source differs from effective source')
        restore_copy=out/'launch-sources'/restore['effective_source']
        if sha(restore_copy)!=restore['effective_sha256']:
            raise RuntimeError('frozen restore module differs from effective source')
        if a.pool_observer=='on':
            helper_copy=out/'launch-sources'/pool_observer['helper_source']
            if sha(helper_copy)!=pool_observer['helper_sha256']:
                raise RuntimeError('pool observer frozen helper differs')
        cpu_mounts=(placement_policy_mounts(placement,out) if placement_research else encode_placement_mounts(placement,out))+cpu_affinity_mounts(affinity,out)
        if restore.get('worker_overlay'):
            worker=restore['worker_overlay']; frozen=out/'launch-sources'/worker['effective_source']
            if sha(frozen)!=worker['effective_sha256']:raise RuntimeError('frozen CPU worker overlay differs')
            cpu_mounts.extend(['-v',f"{frozen}:{worker['container_target']}:ro"])
        if cpu_codec['active_overlay']:
            frozen=out/'launch-sources'/cpu_codec['library_source']
            if sha(frozen)!=cpu_codec['library_sha256']:raise RuntimeError('frozen CPU codec library differs')
            cpu_mounts.extend(['-v',f"{frozen}:{cpu_codec['library_target']}:ro"])
        if hq_spec:
            for filename in ('hq_service.py','service_trace.py','libservice_hq.so'):
                frozen=out/'launch-sources'/hq_entry.FILES[filename]
                if sha(frozen)!=hq_spec['sha256'][filename]:
                    raise RuntimeError('frozen HQ file differs: '+filename)
                cpu_mounts.extend(['-v',f"{frozen}:{hq_spec['target']}/{filename}:ro"])
        hold_mounts=[]
        if hold['active_overlay']:
            for key,spec in hold['modules'].items():
                if key in ('cache','helper'):continue
                frozen=out/'launch-sources'/spec['overlay']
                if sha(frozen)!=spec['effective_sha256']:raise RuntimeError('frozen hold module differs: '+key)
                hold_mounts.extend(['-v',f"{frozen}:{spec['target']}:ro"])
            helper=out/'launch-sources'/hold['modules']['helper']['source']
            if sha(helper)!=hold['modules']['helper']['sha256']:raise RuntimeError('frozen hold helper differs')
        if timing['active_overlay']:
            timing_helper=out/'launch-sources'/timing['helper_source']
            if sha(timing_helper)!=timing['helper_sha256']:
                raise RuntimeError('timing frozen helper mismatch')
        scratch_mounts=[]
        if scratch['active_overlay']:
            for name,spec in scratch['modules'].items():
                frozen=out/'launch-sources'/spec['effective_source']
                if sha(frozen)!=spec['effective_sha256']:raise RuntimeError('frozen scratch source differs: '+name)
                scratch_mounts.extend(['-v',f"{frozen}:{spec['target']}:ro"])
        provenance_mounts=[]
        if provenance['active_overlay']:
            frozen=out/'launch-sources'/provenance['helper_source']
            if sha(frozen)!=provenance['helper_sha256']:raise RuntimeError('frozen provenance helper differs')
            provenance_mounts.extend(['-v',f"{frozen}:{provenance['helper_target']}:ro"])
        mirror_mounts = []
        if mirror is not None:
            frozen = out/'launch-sources'/mirror.relative_to(ROOT)
            if sha(frozen) != private_binding['sha256']:
                raise RuntimeError('frozen guarded mirror binary differs')
            mirror_mounts = ['-v', f"{frozen}:{private_binding['path']}:ro"]
        name=a.run_id+'-server';url=f'http://127.0.0.1:{a.port}'  
        cid=subprocess.check_output(['docker','run','-d','--name',name,'--network','host','--ipc=host','--label','osdi.run='+a.run_id,
            '--gpus','device='+str(a.gpu_index),'--ulimit','memlock=-1:-1','--cpuset-cpus',a.server_cpus,'--cpuset-mems',str(a.numa_node),
            '-v',f'{ROOT}:/work','-v',f'{effective_copy}:{checkpoint["container_target"]}:ro',
            '-v',f'{restore_copy}:{restore["container_target"]}:ro',*hold_mounts,*scratch_mounts,*provenance_mounts,*cpu_mounts,*mirror_mounts,
            '-v',MODEL+':/model:ro','-v',f'{ssd}:/ssd','--entrypoint','/bin/bash',IMAGE,
            f'/work/analysis/{a.run_id}/server.sh'],text=True,timeout=20).strip()
        (out/'container-id').write_text(cid+'\n')
        sampler_thread=threading.Thread(target=sampler,args=(out,cid,a.gpu_index,sampler_stop),daemon=True);sampler_thread.start()
        startup_end=min(time.monotonic()+a.startup_timeout,deadline-float(cfg['total_s'])-a.quiescence_timeout-5)
        while time.monotonic()<startup_end:
            if subprocess.check_output(['docker','inspect','-f','{{.State.Running}}',cid],text=True,timeout=5).strip()!='true':raise RuntimeError('server exited during startup')
            try:call(url,'/health');break
            except OSError:time.sleep(1)
        else:raise TimeoutError('startup exhausted remaining budget')
        server_info = call(url,'/get_server_info')
        (out/'server-info.json').write_bytes(server_info)
        from capacity import audit_scheduler_capacity
        scheduler_capacity_check = audit_scheduler_capacity(
            json.loads(server_info), (out/'server.log').read_text(errors='replace'),
            a.hbm_tokens, a.mamba_cache, a.max_running)
        (out/'scheduler-capacity.json').write_text(json.dumps(scheduler_capacity_check,indent=2)+'\n')
        if scheduler_capacity_check['status'] != 'PASS':
            raise RuntimeError('resolved scheduler/state capacity verification failed: '+repr(scheduler_capacity_check['errors']))
        visible=subprocess.check_output(['docker','exec',cid,'nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True,timeout=5).splitlines()
        if visible!=[gpu_uuid]:raise RuntimeError('unexpected GPU visibility')
        trace=out/'host-compression.jsonl';trace_rows=read_trace(trace,live=True)
        if affinity['active_overlay']:
            affinity_check=audit_cpu_affinity(trace_rows,affinity)
            (out/'cpu-affinity-check.json').write_text(json.dumps(affinity_check,indent=2)+'\n')
        if placement['active_overlay']:
            if placement_research:
                placement_check=audit_placement_policy(trace_rows+read_trace(out/'placement-policy.jsonl',live=True),placement)
                (out/'placement-policy-check.json').write_text(json.dumps(placement_check,indent=2)+'\n')
            else:
                placement_check=audit_encode_placement(trace_rows,placement)
                (out/'encode-placement-check.json').write_text(json.dumps(placement_check,indent=2)+'\n')
        restore_check=audit_restore_module(trace_rows,a.mode,restore)
        (out/'restore-check.json').write_text(json.dumps(restore_check,indent=2)+'\n')
        if cpu_codec['active_overlay']:
            cpu_check=audit_cpu_codec(trace_rows,a.mode,cpu_codec,a.cpu_total_threads//a.cpu_workers,a.cpu_workers,a.codec_cpus)
            (out/'cpu-codec-check.json').write_text(json.dumps(cpu_check,indent=2)+'\n')
        mode_check=audit_mode(trace_rows,a.mode,private_binding=private_binding,host_total_cap_bytes=a.host_total_mb*1024**2)
        (out/'mode-startup.json').write_text(json.dumps(mode_check,indent=2)+'\n')
        if mode_check['status']!='PASS':raise RuntimeError('mode verification failed: '+repr(mode_check))
        if getattr(a, 'disable_consecutive_prefill_overlap', False):
            pid = mode_check['pid']
            reads = [r for r in trace_rows if r.get('pid') == pid and r.get('event') == 'osdi_prefill_order_read']
            order_check = {'scheduler_pid': pid, 'variable': 'SGLANG_DISABLE_CONSECUTIVE_PREFILL_OVERLAP',
                           'set_to_one': len(reads)==1 and reads[0]['raw']=='1' and reads[0]['native_flag'] is True,
                           'native_reads': reads}
            (out/'prefill-order-check.json').write_text(json.dumps(order_check, indent=2)+'\n')
            if not order_check['set_to_one']:
                raise RuntimeError('active scheduler did not read the native consecutive prefill control')
        if placement_research and placement_check.get('scheduler_pid')!=mode_check.get('pid'):
            raise RuntimeError('placement verification is not from the active scheduler')
        if getattr(a, "publish_order", None):
            installed = [x for x in trace_rows if x.get("event") == "osdi_publication_installed"
                         and x.get("pid") == mode_check["pid"] and x.get("mode") == a.publish_order]
            if len(installed) != 1:
                raise RuntimeError("publication order not verified by the active scheduler")
        if getattr(a, "publish_frontier", None):
            installed = [x for x in trace_rows if x.get("event") == "osdi_frontier_installed"
                         and x.get("pid") == mode_check["pid"] and x.get("mode") == a.publish_frontier]
            if len(installed) != 1:
                raise RuntimeError("insert publication not verified by the active scheduler")
        ring = getattr(a, 'restore_state_ring', 0)
        if ring:
            receipts = [row for row in trace_rows if row.get('pid') == mode_check['pid']
                        and row.get('event') == 'osdi_state_ring_ready']
            if (len(receipts) != 1 or receipts[0].get('capacity') != 138
                    or receipts[0].get('available') != 138-ring or receipts[0].get('credits') != ring
                    or len(set(receipts[0].get('slots', []))) != ring):
                raise RuntimeError('fixed restore ring not verified by the active scheduler')
            (out/'state-ring-check.json').write_text(json.dumps(receipts[0], indent=2)+'\n')
        if getattr(a, 'restore_admission_commit', False):
            receipts = [row for row in trace_rows if row.get('pid') == mode_check['pid']
                        and row.get('event') == 'osdi_restore_admission_commit_ready']
            if len(receipts) != 1 or receipts[0].get('pending_limit') != 1:
                raise RuntimeError('restore admission commit not verified by the active scheduler')
            (out/'restore-admission-commit-check.json').write_text(json.dumps(receipts[0], indent=2)+'\n')
        if getattr(a, 'restore_oversize_waves', False):
            receipts = [row for row in trace_rows if row.get('pid') == mode_check['pid']
                        and row.get('event') == 'osdi_restore_waves_ready']
            if (len(receipts) != 1 or receipts[0].get('gpu_credit_cap_bytes') != 1792*1024**2
                    or receipts[0].get('window_bytes') != 256*1024**2
                    or receipts[0].get('exclusive_gpu_credit') is not True):
                raise RuntimeError('bounded restore staging not verified by the active scheduler')
            (out/'restore-waves-check.json').write_text(json.dumps(receipts[0], indent=2)+'\n')
        if getattr(a, 'observe_mamba_victim', False):
            receipts = [row for row in trace_rows if row.get('pid') == mode_check['pid']
                        and row.get('event') == 'osdi_native_mamba_victim_observer_ready']
            if (len(receipts) != 1 or receipts[0].get('page_size') != 256
                    or receipts[0].get('host_mode') != 'cache'
                    or receipts[0].get('observes_backup', False) != getattr(a, 'observe_mamba_backup_victim', False)
                    or receipts[0].get('write_policy') not in ('write_through', 'write_through_selective')):
                raise RuntimeError('native victim observer not verified by the active scheduler')
            (out/'mamba-victim-check.json').write_text(json.dumps(receipts[0], indent=2)+'\n')
        if (mirror is not None and not ring and
                (getattr(a, 'prefer_mamba_mirror', False) or getattr(a, 'fallback_mamba_mirror', False)
                 or not getattr(a, 'observe_mamba_victim', False))):
            receipts = [row for row in trace_rows if row.get('pid') == mode_check['pid']
                        and row.get('event') == 'osdi_mamba_mirror_ready']
            expected = ('verified_disk_mirror_before_native' if getattr(a, 'prefer_mamba_mirror', False)
                        else 'verified_disk_mirror')
            if (len(receipts) != 1 or receipts[0].get('logical_capacity') != 138
                    or receipts[0].get('available') != 138
                    or receipts[0].get('policy') != expected):
                raise RuntimeError('mirror reclaim not verified by the active scheduler')
            (out/'mamba-mirror-check.json').write_text(json.dumps(receipts[0], indent=2)+'\n')
        if getattr(a, "restore_state_credit", 0):
            credits = a.restore_state_credit
            receipts = [row for row in trace_rows if row.get('pid') == mode_check['pid']
                        and row.get('event') == 'osdi_state_credit_ready'
                        and row.get('reason') == 'startup']
            proof = {'expected_slots': credits, 'scheduler_pid': mode_check['pid'],
                     'receipt': receipts[0] if len(receipts) == 1 else None}
            (out/'state-credit-check.json').write_text(json.dumps(proof, indent=2)+'\n')
            row = proof['receipt']
            if (row is None or row.get('credits') != credits or row.get('held') != credits
                    or row.get('logical_capacity') != 138 or len(set(row.get('slots', []))) != credits
                    or row.get('free_before') != 138 or row.get('free_after') != 138-credits):
                raise RuntimeError('Host restore credit is unverified by the active scheduler')
        if getattr(a, "read_endpoint", None):
            installed = [x for x in trace_rows if x.get("event") == "osdi_read_endpoint_installed"
                         and x.get("pid") == mode_check["pid"] and x.get("mode") == a.read_endpoint]
            if len(installed) != 1:
                raise RuntimeError("read endpoint not verified by the active scheduler")
            if a.read_endpoint == "ssd_gap1024" and sum(
                    x.get("event") == "osdi_ssd_read_choice_installed" and x.get("pid") == mode_check["pid"]
                    for x in trace_rows) != 1:
                raise RuntimeError("pre-I/O SSD decision not verified by the active scheduler")
        if getattr(a, "endpoint_handoff", None):
            installed = [x for x in trace_rows if x.get("event") == "osdi_endpoint_handoff_installed"
                         and x.get("pid") == mode_check["pid"] and x.get("mode") == a.endpoint_handoff]
            if len(installed) != 1:
                raise RuntimeError("endpoint handoff not verified by the active scheduler")
        if getattr(a, "finish_checkpoint_backup", False):
            installed = [x for x in trace_rows if x.get("event") == "osdi_finish_checkpoint_backup_installed"
                         and x.get("pid") == mode_check["pid"]]
            if len(installed) != 1:
                raise RuntimeError("finish checkpoint backup not verified by the active scheduler")
        if getattr(a, 'host_kv_percent', None) is not None:
            splits = [x for x in trace_rows if x.get('event') == 'osdi_host_split_applied'
                      and x.get('pid') == mode_check['pid']]
            expected_split = dict(kv_percent=a.host_kv_percent, host_gb=a.host_gb,
                                  assembler_sha256=hq_entry.ASSEMBLER_SHA)
            if len(splits) != 1 or any(splits[0].get(k) != v for k, v in expected_split.items()):
                raise RuntimeError('static Host split not verified by the scheduler')
            (out/'host-split-check.json').write_text(json.dumps(splits[0], indent=2)+'\n')
        if hq_spec and a.mode == 'NATIVE_RAW':
            clocks = [x for x in trace_rows if x.get('event') == 'hq_cuda_clock'
                      and x.get('pid') == mode_check['pid']]
            if len(clocks) != 1:
                raise RuntimeError('native Raw prefill timing clock not verified')
        if hq_spec and a.mode != 'NATIVE_RAW':
            hq_checks=[x for x in trace_rows if x.get('event')=='osdi_hq_service_verified'
                       and x.get('pid')==mode_check.get('pid')]
            if (len(hq_checks)!=1 or hq_checks[0].get('format')!=hq_entry.FORMAT or
                    hq_checks[0].get('cpu_threads')!=a.cpu_total_threads//a.cpu_workers or
                    hq_checks[0].get('gpu_scratch_bytes')!=512*1024**2 or
                    hq_checks[0].get('restore')!='gpu_inverse' or
                    hq_checks[0].get('no_encode_h2d') is not True or
                    set(hq_checks[0].get('humming_cubins',{}))!=(
                        {'torch.bfloat16','torch.float32'} if a.mode=='GG' else set()) or
                    hq_checks[0].get('encode_device')!=('gpu' if a.mode=='GG' else 'cpu') or
                    hq_checks[0].get('cpu_library_sha256')!=hq_spec['sha256']['libservice_hq.so']):
                raise RuntimeError('HQ codec startup evidence did not match the planned service')
            (out/'hq-service-check.json').write_text(json.dumps(hq_checks[0],indent=2)+'\n')
        if provenance['active_overlay']:
            provenance_check=audit_provenance_observer(trace_rows,read_trace(out/'provenance.jsonl',live=True),mode_check['pid'],provenance)
            (out/'provenance-check.json').write_text(json.dumps(provenance_check,indent=2)+'\n')
        if scratch['active_overlay']:
            scratch_check=audit_gg_scratch(trace_rows,mode_check['pid'],scratch)
            (out/'gg-scratch-check.json').write_text(json.dumps(scratch_check,indent=2)+'\n')
        if a.pool_observer=='on':
            matches=[r for r in trace_rows if r.get('event')=='osdi_pool_observer_verified' and r.get('pid')==mode_check['pid']]
            if len(matches)!=1 or matches[0].get('observer')!=pool_observer:
                raise RuntimeError('scheduler pool observer import not verified against manifest')
            holds=[r for r in trace_rows if r.get('event')=='osdi_ready_hold_verified' and r.get('pid')==mode_check['pid']]
            if len(holds)!=1 or holds[0].get('hold')!=hold:
                raise RuntimeError('scheduler ready hold import not verified against manifest')
        if timing['active_overlay']:
            checks=[r for r in trace_rows if r.get('event')=='osdi_prefetch_timing_verified' and r.get('pid')==mode_check['pid']]
            if len(checks)!=1 or checks[0].get('timing')!=timing:
                raise RuntimeError('timing helper import not verified against scheduler manifest')
            timing_rows=read_trace(out/'prefetch-timing.jsonl',live=True)
            starts=[r for r in timing_rows if r.get('event')=='timing_startup' and r.get('pid')==mode_check['pid']]
            if len(starts)!=1 or starts[0].get('policy')!=a.prefetch_timing:
                raise RuntimeError('timing scheduler startup not verified')
        resolved_capacity = resolved_capacity_audit(a, scheduler_capacity_check, mode_check)
        (out/'capacity-resolved.json').write_text(json.dumps(resolved_capacity,indent=2)+'\n')
        if resolved_capacity['status'] != 'PASS':
            raise RuntimeError('resolved Host/device capacity verification failed: '+repr(resolved_capacity['errors']))
        (out/'ready.json').write_text(json.dumps({'time_unix':time.time(),'visible_uuid':gpu_uuid})+'\n')
        if a.barrier:
            while not Path(a.barrier).is_file():
                if time.monotonic()+float(cfg['total_s'])+a.quiescence_timeout+5>=deadline:raise TimeoutError('pair barrier exhausted probe budget')
                time.sleep(.2)
        (out/'metrics-before.prom').write_bytes(call(url,'/metrics'))
        argv=['taskset','-c',a.client_cpus,sys.executable,str(Path(a.probe_script).resolve()),'--url',url,'--out',str(out),'--config',str(Path(a.probe_config).resolve()),'--workload',a.workload]
        # Inherit this runner's process group so the pair watchdog can kill the
        # whole arm even if the runner itself stops making progress.
        child=subprocess.Popen(argv)
        next_server_check=time.monotonic()
        probe_timed_out=False
        while child.poll() is None:
            if time.monotonic()>=deadline-a.quiescence_timeout-5:
                probe_timed_out=True
                child.terminate()
                try:child.wait(timeout=1)
                except subprocess.TimeoutExpired:child.kill();child.wait(timeout=1)
                subprocess.run(['docker','rm','-f',a.run_id+'-client'],capture_output=True,timeout=3,check=False)
                break
            if shutil.disk_usage('/var').free<95*2**30:raise RuntimeError('SSD reserve')
            if time.monotonic()>=next_server_check:
                ensure_container_running(cid)
                ssd_guard(out,a.ssd_cap_gib)
                next_server_check=time.monotonic()+3
            time.sleep(.5)
        probe_rc=child.poll();client_end_ns=time.time_ns()
        (out/'client-end.json').write_text(json.dumps({'wall_ns':client_end_ns,'monotonic_ns':time.monotonic_ns(),'probe_returncode':probe_rc,'probe_timed_out':probe_timed_out})+'\n')
        qpath=out/'quiescence.jsonl';quiescence_end=min(time.monotonic()+a.quiescence_timeout,deadline-2)
        while time.monotonic()<quiescence_end:
            ensure_container_running(cid)
            ssd_guard(out,a.ssd_cap_gib)
            if shutil.disk_usage('/var').free<SITE['disk_emergency_reserve_gib']*1024**3:raise RuntimeError('SSD reserve during drain')
            drain=combined_drain(qpath,out/'rev19-scheduler.jsonl',a.mode,client_end_ns,require_ready_hold=a.pool_observer=='on')
            if drain['status']=='PASS':break
            time.sleep(.3)
        (out/'background-drain.json').write_text(json.dumps(drain,indent=2)+'\n')
        (out/'metrics-final.prom').write_bytes(call(url,'/metrics'))
        mode_check=audit_mode(read_trace(trace,live=True),a.mode,final=True,private_binding=private_binding,host_total_cap_bytes=a.host_total_mb*1024**2)
        (out/'mode-before-stop.json').write_text(json.dumps(mode_check,indent=2)+'\n')
        final_trace=read_trace(trace,live=True)
        if getattr(a, 'disable_consecutive_prefill_overlap', False):
            applied = [r for r in final_trace if r.get('pid') == order_check['scheduler_pid']
                       and r.get('event') == 'osdi_prefill_order_applied']
            order_check['first_native_branch'] = applied
            (out/'prefill-order-check.json').write_text(json.dumps(order_check, indent=2)+'\n')
            if len(applied) != 1 or applied[0]['native_return'] is not True or applied[0]['native_flag'] is not True:
                raise RuntimeError('consecutive prefill branch was not exercised on the active scheduler')
        (out/'traffic-summary.json').write_text(json.dumps(summarize_traffic(final_trace),indent=2)+'\n')
        if a.pool_observer=='on':
            pool_audit=audit_pool_observer(final_trace, mode_check.get('pid'),client_end_ns=client_end_ns,now_unix=time.time())
            (out/'pool-observer-audit.json').write_text(json.dumps(pool_audit,indent=2)+'\n')
        if mode_check['status']!='PASS':raise RuntimeError('mode or traffic unverified')
        if probe_timed_out or probe_rc:raise RuntimeError('probe failed or timed out: '+str(probe_rc))
        # Unknown/unfinished background state is retained as INCONCLUSIVE, never success.
        if drain['status']!='PASS':raise RuntimeError('background drain unverified')
        status=0
    except BaseException as exc:
        (out/'failure.txt').write_text(repr(exc)+'\n')
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGTERM,signal.SIG_IGN);signal.signal(signal.SIGINT,signal.SIG_IGN)
        sampler_stop.set()
        if sampler_thread:sampler_thread.join(timeout=1)
        if child and child.poll() is None:
            try:child.terminate();child.wait(timeout=2)
            except Exception:
                try:child.kill();child.wait(timeout=2)
                except Exception as exc:cleanup.append('client:'+repr(exc))
        # Only the unique label owned by this run is touched; force remove bounds cleanup latency.
        try:
            ids=subprocess.check_output(['docker','ps','-aq','--filter','label=osdi.run='+a.run_id],text=True,timeout=3).split()
            for owned in ids:
                try:
                    docker_log=subprocess.run(['docker','logs','--timestamps',owned],capture_output=True,timeout=2)
                    (out/'docker-logs.txt').write_bytes(docker_log.stdout+docker_log.stderr)
                except Exception as exc:
                    (out/'docker-log-error.txt').write_text(repr(exc)+'\n')
            for owned in ids:subprocess.run(['docker','rm','-f',owned],check=True,timeout=8,stdout=subprocess.DEVNULL)
            remaining=subprocess.check_output(['docker','ps','-aq','--filter','label=osdi.run='+a.run_id],text=True,timeout=3).split()
            if remaining:cleanup.append('owned containers remain: '+repr(remaining))
        except Exception as exc:cleanup.append('owned container cleanup:'+repr(exc))
        if not cleanup and ssd.exists():
            try:
                cleanup_owned_ssd(ssd,a.run_id)
            except Exception as exc:cleanup.append('owned SSD retained:'+repr(exc))
            try:
                remaining=subprocess.check_output(['docker','ps','-aq','--filter','label=osdi.run='+a.run_id],text=True,timeout=3).split()
                if remaining:cleanup.append('owned cleanup container remains: '+repr(remaining))
            except Exception as exc:cleanup.append('cleanup-container verification failed:'+repr(exc))
        if time.monotonic()>hard_end:cleanup.append('hard deadline exceeded')
        if cleanup:status=1;(out/'cleanup-failure.json').write_text(json.dumps(cleanup,indent=2)+'\n')
        validity={'status':'INCONCLUSIVE' if not backend_check.get('frozen') or status else 'PENDING_INDEPENDENT_AUDIT',
                  'reason':'notfrozen development smoke' if not backend_check.get('frozen') else
                           ('failed or censored run' if status else 'complete; requires independent workload and physical-budget audit')}
        (out/'benchmark-validity.json').write_text(json.dumps(validity,indent=2)+'\n')
        (out/'exit').write_text(str(status)+'\n')
        (out/'elapsed.json').write_text(json.dumps({'wall_seconds':time.monotonic()-started,'hard_seconds':a.hard_seconds,
            'deadline_met':time.monotonic()<=hard_end,'quiescence':drain.get('status'),'mode_status':mode_check.get('status')},indent=2)+'\n')
        for cpu_lock in cpu_locks:cpu_lock.close()
        if lock:lock.close()
    return status


def arm_options(plan_path, index, deadline_monotonic=None):
    plan=read(plan_path);common=plan['common'];arm=plan['arms'][index]
    validate_plan_cpu(plan)
    validate_restore_scope(plan.get('restore_policy','a3'),plan['workload']['profile'],
                           [x['mode'] for x in plan['arms']],plan.get('prefetch_timing','legacy'),
                           plan.get('checkpoint_policy','guard'),plan.get('pool_observer','off'),
                           plan.get('hold_policy','off'),plan.get('gg_pack_scratch'),
                           plan.get('provenance_observer','off'),common)
    pair_dir=Path(plan_path).resolve().parent
    value={**common,**arm,'root':str(ROOT),'pair_id':plan['pair_id'],
        'backend_snapshot':str(ROOT/plan['site']['backend_snapshot']),
        'probe_script':str(BENCH/'replay.py'),'probe_config':str(pair_dir/'workload.json'),
        'barrier':str(pair_dir/'start.json'),'deadline_monotonic':deadline_monotonic,
        'checkpoint_policy':plan.get('checkpoint_policy','guard'),
        'pool_observer':plan.get('pool_observer','off'),
        'hold_policy':plan.get('hold_policy','off'),
        'prefetch_timing':plan.get('prefetch_timing','legacy'),
        **({'gg_pack_scratch':plan['gg_pack_scratch']} if 'gg_pack_scratch' in plan else {}),
        **({'provenance_observer':'on'} if plan.get('provenance_observer')=='on' else {}),
        'profile':plan['workload']['profile'],
        'restore_policy':plan.get('restore_policy','a3'),
        **({'encode_placement':plan['encode_placement']} if 'encode_placement' in plan else {}),
        **({'placement_policy':plan['placement_policy']} if 'placement_policy' in plan else {}),
        **({'cpu_preset':plan['cpu_preset']} if 'cpu_preset' in plan else {}),
        **({'cpu_codec_policy':plan['cpu_codec_policy']} if 'cpu_codec_policy' in plan else {}),
        'development_smoke':False,'workload':'retention','workload_kind':plan['workload']['kind'],
        'qa_mode':plan['workload'].get('qa') is True}
    return SimpleNamespace(**value)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--arm',type=int,required=True)
    p.add_argument('--deadline',type=float)
    a=p.parse_args()
    return run(arm_options(a.plan,a.arm,a.deadline))

if __name__=='__main__':raise SystemExit(main())
