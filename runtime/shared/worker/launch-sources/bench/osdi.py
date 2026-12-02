#!/usr/bin/env python3
"""Single local/remote entry: plan, sync, doctor, launch, status and audit."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from protocol import ROOT, BENCH, read, make_plan, bundle_manifest, bundle_files, verify_deployment


def site():
    return read(BENCH/'site.json')


def on_server():
    return ROOT == Path(site()['remote_root']).resolve()


def ssh(command, **kwargs):
    wrapper=ROOT/'scripts/h200-ssh.sh'
    if not wrapper.is_file():raise RuntimeError('existing authorized SSH wrapper missing')
    try:
        return subprocess.run(['bash',str(wrapper),command],check=True,**kwargs)
    except subprocess.CalledProcessError as exc:
        if exc.stderr:
            print(exc.stderr.decode(errors='replace') if isinstance(exc.stderr,bytes) else exc.stderr,file=sys.stderr)
        raise


def sync():
    if on_server():raise ValueError('sync from the local development checkout, not the server')
    manifest=bundle_manifest();payload=io.BytesIO()
    with tarfile.open(fileobj=payload,mode='w:gz') as tf:
        for p in bundle_files():
            tf.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
        raw=(json.dumps(manifest,sort_keys=True,indent=2)+'\n').encode()
        info=tarfile.TarInfo('bench/deployment.json');info.size=len(raw);tf.addfile(info,io.BytesIO(raw))
    remote=r'''
import fcntl,hashlib,io,json,os,pathlib,sys,tarfile,time
root=pathlib.Path(sys.argv[1]);bench=root/'bench';bench.mkdir(exist_ok=True)
with (bench/'active.lock').open('a+') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 raw=sys.stdin.buffer.read();files={}
 with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
  for m in tf.getmembers():
   p=pathlib.PurePosixPath(m.name)
   if not m.isfile() or p.is_absolute() or '..' in p.parts or p.parts[0]!='bench':raise ValueError('invalid deployment member')
   files[m.name]=tf.extractfile(m).read()
 manifest=json.loads(files['bench/deployment.json'])
 if set(files)-{'bench/deployment.json'}!=set(manifest['files']):raise ValueError('deployment member mismatch')
 for name,data in files.items():
  if name!='bench/deployment.json' and hashlib.sha256(data).hexdigest()!=manifest['files'][name]:raise ValueError('bad deployment hash')
 old=json.loads((bench/'deployment.json').read_text()) if (bench/'deployment.json').exists() else {'files':{}}
 retired=set(old.get('files',{}))-set(manifest['files'])
 for name in retired:
  path=root/name
  if path.is_file():
   dest=root/'bench_history'/old['bundle_sha256']/path.relative_to(bench);dest.parent.mkdir(parents=True,exist_ok=True)
   os.replace(path,dest)
 for name,data in files.items():
  path=root/name;path.parent.mkdir(parents=True,exist_ok=True)
  # Unchanged installed dependencies can be read-only. Verify identical bytes
  # and retain them; a changed read-only dependency must still fail normally.
  if path.is_file() and path.read_bytes()==data:continue
  tmp=path.with_name(path.name+'.incoming-'+str(os.getpid()));tmp.write_bytes(data);os.replace(tmp,path)
 print(json.dumps({'status':'SYNCED','root':str(root),'bundle_sha256':manifest['bundle_sha256'],'files':len(manifest['files'])}))
'''
    result=ssh('python3 -c '+shlex.quote(remote)+' '+shlex.quote(site()['remote_root']),input=payload.getvalue(),capture_output=True)
    if result.stderr:sys.stderr.buffer.write(result.stderr)
    print(result.stdout.decode().strip())
    # The same manifest on the development machine makes alignment inspectable.
    (BENCH/'deployment.json').write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n')


def forward(args):
    argv=['python3',site()['remote_root']+'/bench/osdi.py',*args]
    return ssh(shlex.join(argv)).returncode


def doctor():
    if not on_server():return forward(['doctor'])
    from control import command
    import shutil
    doc={'root':str(ROOT),'bundle':verify_deployment(),
         'gpu':command(['nvidia-smi','--query-gpu=index,name,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits']),
         'compute_processes':command(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader,nounits']),
         'ssd_free_bytes':shutil.disk_usage(site()['ssd_root']).free,
         'containers':command(['docker','ps','--format','{{.Names}} {{.Status}}'])}
    print(json.dumps(doc,indent=2));return 0


def dependency_manifest():
    if not on_server():raise ValueError('dependency capture runs on the configured server')
    from runtime import arm_options,sources
    from protocol import sha
    entries={}
    # Union covers the short transport and every selected real trace/runtime.
    for name in ('S-S','M-S','L','QA-H-P','M-CPU-DECODE-T2', 'M-CPU-DECODE-T2-P90', 'M-PLACEMENT-T2', 'M-NATURAL-PREFILL-32K-T2'):
        modes=['GG','NATIVE_RAW'] if name=='QA-H-P' else ['GG']
        plan=make_plan(name,modes,'dependency-inspection',
            **({'checkpoint_policy':'strong_legal','restore_policy':'cpu_optimized',
                'pool_observer':'on','hold_policy':'off','prefetch_timing':'late',
                'cpu_codec_policy':'optimized','cpu_preset':'local24','placement_policy':'observe'}
               if name in ('M-PLACEMENT-T2','M-NATURAL-PREFILL-32K-T2') else {}))
        with tempfile.TemporaryDirectory(prefix='osdi-source-inspect-',dir=ROOT/'analysis') as td:
            out=Path(td);(out/'plan.json').write_text(json.dumps(plan));(out/'workload.json').write_text(json.dumps(plan['workload']))
            for path in sources(arm_options(out/'plan.json',0)):
                if path.is_relative_to(BENCH) or path.is_relative_to(out):continue
                entries[str(path.relative_to(ROOT))]=sha(path)
    return {'schema':'osdi_runtime_lock_v1','source_sha256':dict(sorted(entries.items())),
            'note':'Captured explicitly from the configured H200 runtime. Launch checks this lock; sync never silently refreshes it.'}


def verify_existing_runtime_lock(old, new):
    before=old.get('source_sha256'); after=new.get('source_sha256')
    if not isinstance(before,dict) or not before or not isinstance(after,dict):
        raise ValueError('runtime lock source map missing')
    drift=[name for name,digest in before.items() if after.get(name)!=digest]
    if drift:raise ValueError('existing runtime lock missing or changed: '+repr(sorted(drift)))
    return {'existing':len(before),'added':len(set(after)-set(before))}


def freeze_runtime(preserve_existing=False):
    if on_server():raise ValueError('capture the dependency lock from the canonical development checkout')
    result=ssh(shlex.join(['python3',site()['remote_root']+'/bench/osdi.py','_dependencies']),capture_output=True,text=True)
    doc=json.loads(result.stdout)
    if preserve_existing:
        print(json.dumps({'preserved':verify_existing_runtime_lock(read(BENCH/'runtime-lock.json'),doc)}))
    (BENCH/'runtime-lock.json').write_text(json.dumps(doc,indent=2)+'\n')
    print(json.dumps({'status':'RUNTIME_LOCK_CAPTURED','files':len(doc['source_sha256'])}))
    sync()


def create_plan(a):
    plan=make_plan(a.profile,a.modes.split(','),a.tag,a.gpu,checkpoint_policy=a.checkpoint_policy,restore_policy=a.restore_policy,pool_observer=a.pool_observer,hold_policy=a.hold_policy,prefetch_timing=a.prefetch_timing,gg_pack_scratch=a.gg_pack_scratch,provenance_observer=a.provenance_observer,cpu_codec_policy=a.cpu_codec_policy,cpu_preset=a.cpu_preset,encode_placement=a.encode_placement,placement_policy=a.placement_policy)
    verify_deployment()
    pair=ROOT/'analysis'/plan['pair_id'];pair.mkdir()
    (pair/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    (pair/'workload.json').write_text(json.dumps(plan['workload'],indent=2)+'\n')
    return pair,plan


def launch(a, background):
    if not on_server():
        sync()
        argv=['launch' if background else 'run','--profile',a.profile,'--modes',a.modes,'--gpu',str(a.gpu), '--checkpoint-policy',a.checkpoint_policy,'--restore-policy',a.restore_policy,'--pool-observer',a.pool_observer,'--hold-policy',a.hold_policy,'--prefetch-timing',a.prefetch_timing]
        if a.cpu_codec_policy!='baseline':argv+=['--cpu-codec-policy',a.cpu_codec_policy]
        if a.cpu_preset!='baseline8':argv+=['--cpu-preset',a.cpu_preset]
        if a.encode_placement!='default':argv+=['--encode-placement',a.encode_placement]
        if a.placement_policy!='off':argv+=['--placement-policy',a.placement_policy]
        if a.gg_pack_scratch is not None:argv+=['--gg-pack-scratch',a.gg_pack_scratch]
        if a.provenance_observer=='on':argv+=['--provenance-observer','on']
        if a.tag:argv+=['--tag',a.tag]
        return forward(argv)
    pair,plan=create_plan(a)
    if not background:
        from control import supervise
        return supervise(pair/'plan.json')
    log=(pair/'supervisor.log').open('x')
    env={**os.environ,'OSDI_ROOT':str(ROOT),'REV15_ROOT':str(ROOT),'PYTHONDONTWRITEBYTECODE':'1'}
    proc=subprocess.Popen([sys.executable,'-u',str(BENCH/'osdi.py'),'_supervise',str(pair/'plan.json')],
                          stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=env)
    log.close();(pair/'supervisor-pid').write_text(str(proc.pid)+'\n')
    print(json.dumps({'status':'LAUNCHED_PREFLIGHT_PENDING','pair_id':plan['pair_id'],'pid':proc.pid,
                      'hard_seconds':plan['common']['hard_seconds'],'path':str(pair),'bundle_sha256':plan['bundle']['bundle_sha256']},indent=2))
    return 0


def status(pair_id=None):
    if not on_server():return forward(['status']+([pair_id] if pair_id else []))
    if pair_id and (Path(pair_id).name!=pair_id or not pair_id.startswith('osdi-pair-')):
        raise ValueError('expected owned pair ID')
    paths=[ROOT/'analysis'/pair_id] if pair_id else sorted((ROOT/'analysis').glob('osdi-pair-*'),key=lambda p:p.stat().st_mtime)[-10:]
    items=[]
    for path in paths:
        d={'pair_id':path.name,'path':str(path)}
        for name in ('exit','failure.txt','supervisor-pid'):
            if (path/name).is_file():d[name]=(path/name).read_text().strip()
        for name in ('elapsed.json','summary.json'):
            if (path/name).is_file():d[name]=read(path/name)
        if 'exit' not in d and (path/'plan.json').is_file():
            d['arms']=[]
            for arm in read(path/'plan.json')['arms']:
                run=ROOT/'analysis'/arm['run_id'];row={'run_id':arm['run_id'],'ready':(run/'ready.json').is_file()}
                for name in ('failure.txt','exit'):
                    if (run/name).is_file():row[name]=(run/name).read_text().strip()
                if (run/'workload-control.json').is_file():row['phase']=read(run/'workload-control.json')
                d['arms'].append(row)
        items.append(d)
    print(json.dumps(items,indent=2));return 0


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    for name in ('plan','launch','run','preflight'):
        q=sub.add_parser(name);q.add_argument('--profile',required=True);q.add_argument('--modes',default='GG,NATIVE_RAW')
        q.add_argument('--tag');q.add_argument('--gpu',type=int,choices=[0,1],default=0)
        q.add_argument('--checkpoint-policy',choices=['guard','strong_legal'],default='strong_legal')
        q.add_argument('--restore-policy',choices=['a3','encoded_credit','encoded_credit_gpu1792','cpu_optimized'],default='encoded_credit')
        q.add_argument('--pool-observer',choices=['off','on'],default='off')
        q.add_argument('--hold-policy',choices=['off','on'],default='off')
        q.add_argument('--prefetch-timing',choices=['legacy','early','late','late_lookahead'],default='legacy')
        q.add_argument('--gg-pack-scratch',choices=['observe','ordered'],default=None)
        q.add_argument('--provenance-observer',choices=['off','on'],default='off')
        q.add_argument('--cpu-codec-policy',choices=['baseline','optimized'],default='baseline')
        q.add_argument('--cpu-preset',choices=['baseline8','local16','local24'],default='baseline8')
        q.add_argument('--encode-placement',choices=['default','cpu_temporal','cpu_kv'],default='default')
        q.add_argument('--placement-policy',choices=['off','observe','resource_temporal','opportunistic_temporal'],default='off')
    sub.add_parser('sync');sub.add_parser('doctor')
    q=sub.add_parser('freeze-runtime');q.add_argument('--preserve-existing',action='store_true')
    sub.add_parser('_dependencies')
    q=sub.add_parser('status');q.add_argument('pair_id',nargs='?')
    q=sub.add_parser('_supervise');q.add_argument('plan',type=Path)
    q=sub.add_parser('audit');q.add_argument('run');q.add_argument('--reference')
    q=sub.add_parser('quality-audit');q.add_argument('pair_id')
    q=sub.add_parser('teacher-audit');q.add_argument('pair_id')
    q=sub.add_parser('qa-audit');q.add_argument('pair_id')
    a=p.parse_args()
    if a.cmd=='plan':print(json.dumps(make_plan(a.profile,a.modes.split(','),a.tag,a.gpu,checkpoint_policy=a.checkpoint_policy,restore_policy=a.restore_policy,pool_observer=a.pool_observer,hold_policy=a.hold_policy,prefetch_timing=a.prefetch_timing,gg_pack_scratch=a.gg_pack_scratch,provenance_observer=a.provenance_observer,cpu_codec_policy=a.cpu_codec_policy,cpu_preset=a.cpu_preset,encode_placement=a.encode_placement,placement_policy=a.placement_policy),indent=2));return 0
    if a.cmd=='sync':sync();return 0
    if a.cmd=='freeze-runtime':freeze_runtime(preserve_existing=a.preserve_existing);return 0
    if a.cmd=='_dependencies':print(json.dumps(dependency_manifest()));return 0
    if a.cmd=='doctor':return doctor()
    if a.cmd in ('run','launch'):return launch(a,a.cmd=='launch')
    if a.cmd=='status':return status(a.pair_id)
    if a.cmd=='_supervise':
        from control import supervise
        return supervise(a.plan)
    if a.cmd=='preflight':
        if not on_server():
            sync();args=['preflight','--profile',a.profile,'--modes',a.modes,'--gpu',str(a.gpu),'--checkpoint-policy',a.checkpoint_policy,'--restore-policy',a.restore_policy,'--pool-observer',a.pool_observer,'--hold-policy',a.hold_policy,'--prefetch-timing',a.prefetch_timing]
            if a.cpu_codec_policy!='baseline':args+=['--cpu-codec-policy',a.cpu_codec_policy]
            if a.cpu_preset!='baseline8':args+=['--cpu-preset',a.cpu_preset]
            if a.encode_placement!='default':args+=['--encode-placement',a.encode_placement]
            if a.placement_policy!='off':args+=['--placement-policy',a.placement_policy]
            if a.gg_pack_scratch is not None:args+=['--gg-pack-scratch',a.gg_pack_scratch]
            if a.provenance_observer=='on':args+=['--provenance-observer','on']
            if a.tag:args+=['--tag',a.tag]
            return forward(args)
        from control import preflight
        # A preflight has its own immutable record, not a hidden run launch.
        pair,plan=create_plan(a);doc=preflight(plan,pair/'plan.json')
        (pair/'preflight.json').write_text(json.dumps(doc,indent=2)+'\n')
        print(json.dumps({'pair_id':plan['pair_id'],'status':doc['status'],'checks':{k:{kk:vv for kk,vv in v.items() if kk!='detail'} for k,v in doc['checks'].items()}},indent=2))
        return 0 if doc['status']=='PASS' else 2
    if a.cmd=='audit':
        if not on_server():return forward(['audit',a.run]+(['--reference',a.reference] if a.reference else []))
        from metrics import audit_run,compare_runs
        path=ROOT/'analysis'/a.run
        path.resolve().relative_to(ROOT/'analysis')
        doc=audit_run(path)
        if a.reference:
            reference=audit_run(ROOT/'analysis'/a.reference)
            doc={'candidate':doc,'reference':reference,'comparison':compare_runs(doc,reference)}
        (path/'unified-audit.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
        print(json.dumps(doc,indent=2,allow_nan=False));return 0
    if a.cmd=='qa-audit':
        if not on_server():return forward(['qa-audit',a.pair_id])
        if Path(a.pair_id).name!=a.pair_id or not a.pair_id.startswith('osdi-pair-'):
            raise ValueError('expected owned pair ID')
        pair=(ROOT/'analysis'/a.pair_id).resolve();pair.relative_to(ROOT/'analysis')
        plan=read(pair/'plan.json');workload=plan.get('workload',{})
        if plan.get('pair_id')!=a.pair_id or workload.get('qa') is not True or Path(workload.get('qa_root','')).resolve()!=ROOT:
            raise ValueError('not an owned QA pair')
        arms=plan['arms']
        if len(arms)!=2 or {x['mode'] for x in arms}!={'GG','NATIVE_RAW'}:raise ValueError('QA audit requires GG and Raw')
        runs={}
        for arm in arms:
            rid=arm['run_id']
            if Path(rid).name!=rid or not rid.startswith('osdi-'):raise ValueError('invalid arm run ID')
            path=(ROOT/'analysis'/rid).resolve();path.relative_to(ROOT/'analysis');runs[arm['mode']]=path
        inputs=[]
        for key in ('qa_inputs','qa_manifest','qa_protocol','qa_metrics'):
            path=(ROOT/workload[key]).resolve(strict=True);path.relative_to(ROOT);inputs.append(path)
        from qa_audit import audit
        doc=audit(runs['NATIVE_RAW'],runs['GG'],*inputs,pilot=workload['qa_pilot'])
        output=pair/('qa-audit-'+str(time.time_ns())+'.json')
        with output.open('x') as f:
            json.dump(doc,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
        print(json.dumps({'audit_path':str(output),**doc},indent=2,ensure_ascii=False,allow_nan=False))
        return 0 if doc['status'] in ('PILOT_QUALIFIED','COVERAGE_QUALIFIED') else 2
    if a.cmd=='teacher-audit':
        if not on_server():return forward(['teacher-audit',a.pair_id])
        if Path(a.pair_id).name!=a.pair_id or not a.pair_id.startswith('osdi-pair-'):
            raise ValueError('expected owned pair ID')
        pair=(ROOT/'analysis'/a.pair_id).resolve();pair.relative_to(ROOT/'analysis')
        plan=read(pair/'plan.json')
        if plan.get('pair_id')!=a.pair_id or plan.get('workload',{}).get('teacher_forced') is not True:
            raise ValueError('not a teacher-forced pair')
        arms=plan['arms']
        if len(arms)!=2 or {x['mode'] for x in arms}!={'GG','NATIVE_RAW'}:
            raise ValueError('teacher audit requires exactly one GG and one Raw arm')
        runs={}
        for arm in arms:
            rid=arm['run_id']
            if Path(rid).name!=rid or not rid.startswith('osdi-'):raise ValueError('invalid arm run ID')
            path=(ROOT/'analysis'/rid).resolve();path.relative_to(ROOT/'analysis');runs[arm['mode']]=path
        from teacher_audit import audit
        doc=audit(runs['NATIVE_RAW'],runs['GG'])
        output=pair/('teacher-audit-'+str(time.time_ns())+'.json')
        with output.open('x') as f:
            json.dump(doc,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
        print(json.dumps({'audit_path':str(output),**doc},indent=2,ensure_ascii=False,allow_nan=False))
        return 0 if doc['status']=='MEASURED' else 2
    if a.cmd=='quality-audit':
        if not on_server():return forward(['quality-audit',a.pair_id])
        if Path(a.pair_id).name!=a.pair_id or not a.pair_id.startswith('osdi-pair-'):
            raise ValueError('expected owned pair ID')
        pair=(ROOT/'analysis'/a.pair_id).resolve()
        pair.relative_to(ROOT/'analysis')
        plan=read(pair/'plan.json')
        if plan.get('pair_id')!=a.pair_id or plan.get('workload',{}).get('quality') is not True:
            raise ValueError('not a quality pair')
        arms=plan['arms']
        if len(arms)!=2 or {x['mode'] for x in arms}!={'GG','NATIVE_RAW'}:
            raise ValueError('quality audit requires exactly one GG and one Raw arm')
        runs={}
        for arm in arms:
            rid=arm['run_id']
            if Path(rid).name!=rid or not rid.startswith('osdi-'):
                raise ValueError('invalid arm run ID')
            path=(ROOT/'analysis'/rid).resolve();path.relative_to(ROOT/'analysis')
            runs[arm['mode']]=path
        from quality_audit import audit
        doc=audit(runs['NATIVE_RAW'],runs['GG'])
        output=pair/('quality-audit-'+str(time.time_ns())+'.json')
        with output.open('x') as f:
            json.dump(doc,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
        print(json.dumps({'audit_path':str(output),**doc},indent=2,ensure_ascii=False,allow_nan=False))
        return 0 if doc['status']=='PASS' else 2


if __name__=='__main__':
    raise SystemExit(main())
