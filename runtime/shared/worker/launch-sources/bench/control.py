"""Preflight and bounded supervisor shared by one-arm and two-arm protocols."""
from __future__ import annotations
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import shutil
from types import SimpleNamespace
from protocol import ROOT, BENCH, read, verify_deployment, sha
from cpu_policy import cpu_topology, validate_plan_cpu


def command(args, timeout=15):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT, timeout=timeout).strip()


def cpu_set(value):
    result=set()
    for item in value.split(','):
        vals=[int(x) for x in item.split('-')]
        if len(vals)>2 or vals[-1]<vals[0]:
            raise ValueError('invalid CPU set')
        for i in range(vals[0],vals[-1]+1):
            if i in result:raise ValueError('duplicate CPU')
            result.add(i)
    return result


def preflight(plan, config_path, check_fresh=True):
    from runtime import validate_backend, sources, arm_options
    checks={}
    def check(name, fn):
        try:
            detail=fn()
            checks[name]={'status':'PASS','detail':detail}
        except Exception as exc:
            checks[name]={'status':'FAIL','reason':f'{type(exc).__name__}: {exc}'}
    def require(ok,msg):
        if not ok:raise ValueError(msg)
    check('deployed_bundle',verify_deployment)
    if plan.get('gg_pack_scratch') is not None:
        def scratch_scope():
            require(len(plan['arms'])==1 and plan['arms'][0]['mode']=='GG','GG scratch requires exactly one GG arm')
            return {'policy':plan['gg_pack_scratch']}
        check('gg_scratch_scope',scratch_scope)
    def backend():
        result=validate_backend(ROOT/plan['site']['backend_snapshot'])
        require(result['manifest_sha256']==plan['site']['expected_backend_manifest_sha256'],
                'server a3 manifest differs from the canonical development snapshot')
        return result
    check('backend',backend)
    def runtime_lock():
        lock=read(BENCH/'runtime-lock.json')
        entries=lock.get('source_sha256')
        require(isinstance(entries,dict) and bool(entries),'runtime dependency lock is empty')
        for name,expected in entries.items():
            path=(ROOT/name).resolve();path.relative_to(ROOT)
            require(path.is_file() and sha(path)==expected,'locked runtime/input changed: '+name)
        return {'verified_files':len(entries),'lock_sha256':sha(BENCH/'runtime-lock.json')}
    check('runtime_dependency_lock',runtime_lock)
    check('image',lambda:command(['docker','image','inspect',plan['site']['image'],'--format','{{.Id}}']))
    def model():
        p=Path(plan['site']['model'])/'config.json'
        require(p.is_file(),'model config missing')
        return {'path':str(p),'config_sha256':sha(p)}
    check('model',model)
    def space():
        caps=len(plan['arms'])*plan['common']['ssd_cap_gib']
        needed=(caps+plan['site']['disk_start_reserve_gib'])*1024**3
        path=Path(plan['site']['ssd_root'])
        require(path.is_dir(),'owned SSD root missing')
        free=shutil.disk_usage(path).free
        require(free>=needed,f'SSD free {free/1024**3:.2f} GiB < namespaces {caps} + reserve {plan["site"]["disk_start_reserve_gib"]} GiB')
        return {'free_bytes':free,'required_bytes':needed,'namespace_budget_gib':caps,'quota_kind':'monitored occupancy; no filesystem hard quota'}
    check('disk_capacity',space)
    def affinity():
        cpus=set()
        for arm in plan['arms']:
            cpus |= cpu_set(arm['server_cpus']) | cpu_set(arm['client_cpus'])
        return validate_plan_cpu(plan,topology=cpu_topology(cpus),allowed=set(os.sched_getaffinity(0)))
    check('cpu_affinity',affinity)
    for index,arm in enumerate(plan['arms']):
        def gpu(arm=arm):
            info=command(['nvidia-smi','-i',str(arm['gpu_index']),'--query-gpu=name,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'])
            require('H200' in info,'unexpected GPU model')
            busy=command(['nvidia-smi','-i',str(arm['gpu_index']),'--query-compute-apps=pid','--format=csv,noheader,nounits'])
            require(not busy,'GPU busy; no existing process will be stopped')
            return info
        check('gpu_'+str(arm['gpu_index']),gpu)
        def port(arm=arm):
            with socket.socket() as s:s.bind(('127.0.0.1',arm['port']))
            return arm['port']
        check('port_'+str(arm['port']),port)
        def fresh(arm=arm):
            for base in [ROOT/'analysis',ROOT/'results',Path(plan['site']['ssd_root'])]:
                require(not (base/arm['run_id']).exists(),'run ID already used: '+str(base/arm['run_id']))
            require(not command(['docker','ps','-aq','--filter','label=osdi.run='+arm['run_id']]),'owned container already exists')
            return arm['run_id']
        if check_fresh:check('fresh_'+arm['run_id'],fresh)
        def inputs(index=index):
            paths=sources(arm_options(config_path,index))
            return {'count':len(paths),'sha256':{str(p.relative_to(ROOT)):sha(p) for p in paths}}
        check('runtime_and_input_sources_'+str(index),inputs)
    return {'status':'PASS' if checks and all(v['status']=='PASS' for v in checks.values()) else 'FAIL_CLOSED',
            'checks':checks,'note':'Read-only availability check, not a GPU or SSD reservation; arm locks recheck on actual start.'}


def supervise(plan_path):
    plan_path=Path(plan_path).resolve();plan=read(plan_path);pair=plan_path.parent
    budget=plan['common']['hard_seconds'];started=time.monotonic();hard_end=started+budget;work_end=hard_end-35
    procs=[];logs=[];status=1;failure=None;cleanup_errors=[]
    deploy_lock=(BENCH/'active.lock').open('a+')
    fcntl.flock(deploy_lock,fcntl.LOCK_SH)
    io_lock=(BENCH/'io.lock').open('a+')
    def interrupt(*args):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
    try:
        fcntl.flock(io_lock,(fcntl.LOCK_EX if plan['common']['max_parallel_arms']==1 else fcntl.LOCK_SH)|fcntl.LOCK_NB)
        if verify_deployment()['bundle_sha256']!=plan['bundle']['bundle_sha256']:
            raise RuntimeError('plan and deployed bundle differ')
        check=preflight(plan,plan_path)
        (pair/'preflight.json').write_text(json.dumps(check,indent=2)+'\n')
        if check['status']!='PASS':raise RuntimeError('preflight failed; see preflight.json')
        for index,arm in enumerate(plan['arms']):
            log=(pair/(arm['run_id']+'.log')).open('x');logs.append(log)
            argv=[sys.executable,'-u',str(BENCH/'runtime.py'),'--plan',str(plan_path),'--arm',str(index),'--deadline',str(hard_end)]
            env={**os.environ,'OSDI_ROOT':str(ROOT),'REV15_ROOT':str(ROOT),'PYTHONDONTWRITEBYTECODE':'1'}
            procs.append(subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=env))
        while not all((ROOT/'analysis'/arm['run_id']/'ready.json').is_file() for arm in plan['arms']):
            if any(p.poll() is not None for p in procs):raise RuntimeError('an arm failed before readiness')
            if time.monotonic()>=work_end:raise TimeoutError('startup budget expired')
            time.sleep(.25)
        ready=[read(ROOT/'analysis'/a['run_id']/'ready.json') for a in plan['arms']]
        if len({x['visible_uuid'] for x in ready})!=len(ready):raise RuntimeError('GPU assignments overlap')
        (pair/'start.json').write_text(json.dumps({'time_unix':time.time(),'all_services_ready':True,'members':[a['run_id'] for a in plan['arms']]})+'\n')
        while any(p.poll() is None for p in procs):
            if any(p.poll() not in (None,0) for p in procs):raise RuntimeError('an arm failed')
            if time.monotonic()>=work_end:raise TimeoutError('job bound reached; owned cleanup begins')
            time.sleep(.5)
        if any(p.returncode!=0 for p in procs):raise RuntimeError('an arm failed')
        status=0
    except BaseException as exc:
        failure=repr(exc)
        (pair/'failure.txt').write_text(failure+'\n')
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN);signal.signal(signal.SIGINT,signal.SIG_IGN)
        for p in procs:
            if p.poll() is None:
                try:os.killpg(p.pid,signal.SIGTERM)
                except ProcessLookupError:pass
        for p in procs:
            try:p.wait(timeout=max(0,min(20,hard_end-time.monotonic()-8)))
            except subprocess.TimeoutExpired:
                try:os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:pass
        for arm in plan['arms']:
            try:
                ids=command(['docker','ps','-aq','--filter','label=osdi.run='+arm['run_id']],timeout=3).split()
                for cid in ids:
                    subprocess.run(['docker','rm','-f',cid],check=True,timeout=4,stdout=subprocess.DEVNULL)
                if ids:cleanup_errors.append('emergency cleanup required for '+arm['run_id'])
            except Exception as exc:cleanup_errors.append(repr(exc))
        for f in logs:f.close()
        elapsed=time.monotonic()-started
        if cleanup_errors or elapsed>budget:status=1
        (pair/'elapsed.json').write_text(json.dumps({'seconds':elapsed,'hard_seconds':budget,'deadline_met':elapsed<=budget,
            'returncodes':[p.poll() for p in procs],'cleanup_errors':cleanup_errors,'failure':failure},indent=2)+'\n')
        (pair/'exit').write_text(str(status)+'\n')
        deploy_lock.close()
        io_lock.close()
    # Offline auditing never promotes an execution failure into success.
    from metrics import audit_run
    audits={}
    for arm in plan['arms']:
        run=ROOT/'analysis'/arm['run_id']
        if run.is_dir():
            try:
                summary=audit_run(run,expected_host_cap_bytes=plan['common']['host_total_mb']*1024**2)
                (run/'unified-audit.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
                dynamic=summary.get('dynamic_qualification',{})
                audits[arm['mode']]={'run_id':arm['run_id'],'audit':'unified-audit.json','execution_validity':summary.get('execution_validity'),'coverage':summary.get('coverage'),
                    'dynamic_qualification':{'status':dynamic.get('status'),'parts':{key:dynamic.get(key,{}).get('status') for key in ('protocol','admission','server_pressure','reuse')}}}
            except Exception as exc:audits[arm['mode']]={'error':repr(exc)}
    (pair/'summary.json').write_text(json.dumps({'exit':status,'arms':audits},indent=2,allow_nan=False)+'\n')
    return status
