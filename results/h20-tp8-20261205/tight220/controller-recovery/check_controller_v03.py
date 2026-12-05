from pathlib import Path
import ast,hashlib,importlib.util,json,sys,tempfile,types
sys.dont_write_bytecode=True
S=Path('work/omnikvs-h20-20261204/full-v5-tight220').resolve();checks=[]
def check(n,v):
 assert v,n;checks.append(n)
def load(n,p):
 spec=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(spec);sys.modules[n]=m;spec.loader.exec_module(m);return m
def put(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
prep=load('cpu_prepare_arm',S/'prepare_arm.py')
# The remote collector function is tested locally with synthetic /proc; no
# remote connector or process-control function is imported or called.
a=ast.parse((S/'versioned224.py').read_text());n=next(n for n in a.body if isinstance(n,ast.FunctionDef) and n.name=='rank_exit_observation');scope={};exec(compile(ast.Module(body=[n],type_ignores=[]),str(S/'versioned224.py'),'exec'),scope);observe=scope['rank_exit_observation']
with tempfile.TemporaryDirectory(prefix='tight220-controller-cpu-') as td:
 T=Path(td);proc=T/'proc';proc.mkdir()
 r=observe(T/'failed-no-worker','failed',proc)
 check('failed before any READY archives eight unknowns without invented exits',r['unknown_ranks']==[str(i) for i in range(8)] and not r['all_rank_exit_observed'] and all(v['pid'] is None and v['live'] is None and not v['exit_observed'] for v in r['ranks'].values()))
 check('missing lane created only for failure evidence',(T/'failed-no-worker/rank-process-exit.json').is_file())
 check('existing failure evidence resumes without rereading nonexistent ready',observe(T/'failed-no-worker','failed',proc)==r)
 try:observe(T/'success-without-ready','complete',proc)
 except RuntimeError:check('success cannot fabricate absent rank ready/PID',True)
 else:raise AssertionError('accepted missing successful readiness')
 lane=T/'successful'
 for i in range(8):put(lane/f'rank-{i}-ready.json',{'pid':100+i})
 r=observe(lane,'complete',proc)
 check('successful stage keeps all eight real PID exits',r['all_rank_exit_observed'] and not r['unknown_ranks'] and all(v['pid']==100+int(k) and v['live'] is False for k,v in r['ranks'].items()))
 live=T/'live'
 for i in range(8):put(live/f'rank-{i}-ready.json',{'pid':200+i})
 (proc/'200').mkdir();(proc/'200/stat').write_text('200 (real test process) S '+' '.join(['0']*18+['700']))
 try:observe(live,'complete',proc)
 except RuntimeError:check('live successful rank blocks exit receipt',True)
 else:raise AssertionError('accepted live successful rank')
 r=observe(live,'failed',proc)
 check('failed stage reports a real live PID honestly',r['ranks']['0']['live'] is True and not r['ranks']['0']['exit_observed'])
 invalid=T/'invalid-pid';put(invalid/'rank-0-ready.json',{'pid':None})
 check('failed ready record without PID remains unknown',observe(invalid,'failed',proc)['ranks']['0']['reason']=='ready_pid_missing_or_invalid')
 # Prepare four actual controller variants against isolated local fixtures.
 R=T/'root';H=R/'tight';H.mkdir(parents=True);prep.HERE=H;prep.ROOT=R
 w=R/'inputs-v10-tight220-20261205/wire.json';put(w,{'fixture_only':True});wire=sha(w)
 release={k:True for k in ['local_Full_CPU_pass','remote_Full_CPU_pass','local_tight_CPU_pass','remote_tight_CPU_pass','source_and_CPU_published_before_GPU']};release['wire_sha256']=wire;put(H/'CPU_RELEASE_READY.json',release)
 put(R/'inputs-v10-tight220-20261205/FREEZE_RECEIPT.json',{'workload':str(w),'wire_sha256':wire});put(R/'inputs-v10-tight220-20261205/profile.json',{'ssd_gib':56})
 for tag,m in [('v09-full-v4','SOURCE_V09_FULL_V4_MANIFEST.json'),('v10-full-v5','SOURCE_V10_FULL_V5_MANIFEST.json')]:
  src=R/('source-h20-'+tag);src.mkdir();(src/'worker.py').write_text('immutable fixture');put(R/m,{'files':{'worker.py':sha(src/'worker.py')},'archive_sha256':'fixture-'+tag})
 argv=['/python','/old/harness.py','replay']
 for k in ['--source','--out','--preflight','--profile','--workload','--arm','--lane','--triton-cache-seed','--triton-cache-policy']:argv += [k,'old']
 put(R/'full-v4-formal/bound-v01/full-job.json',{'replay_argv':argv});put(R/'full-v4-formal/OWNERSHIP_HANDOFF.json',{'logical_event_reader':{'fixture':True}})
 for n in ['node224_driver.py','formal_arm224.py','dev_harness.py','tight_harness.py','tight_capacity.py']:(H/n).write_text('# fixture '+n)
 old=H/'arms/raw/bound-v01';put(old/'READY.json',{'immutable_old':True});put(old/'do-not-touch.json',{'all_old':True});put(H/'arms/raw/OWNERSHIP_HANDOFF.json',{'immutable_old_handoff':True})
 failed=json.loads((S/'arms/raw/LIVE_STATUS.json').read_text());put(H/'arms/raw/LIVE_STATUS.json',failed)
 before={str(p.relative_to(H)):sha(p) for p in H.rglob('*') if p.is_file()}
 sys.argv=['prepare_arm.py','--arm','raw','--attempt','2'];prep.main()
 new=H/'arms/raw/bound-v02';rr=json.loads((new/'READY.json').read_text());job=json.loads((new/'arm-job.json').read_text())
 check('Raw continuation has independent v02 run/stage/snapshot',rr['plan']['run'].endswith('-v02') and rr['plan']['steps'][0]['label'].endswith('-v02') and rr['plan']['steps'][0]['archive_snapshot'].endswith('-v02'))
 check('new handoff is bound-local',rr['ownership_handoff_receipt']==str(new/'OWNERSHIP_HANDOFF.json'))
 check('all old v01 and arm metadata bytes are preserved',all(sha(H/k)==v for k,v in before.items()))
 check('Raw v02 uses no optional compiler seed or candidate policy',all(not x.startswith(('--triton-cache-seed','--triton-cache-policy')) for x in job['replay_argv']))
 check('cold-cache protocol discloses first compile cost',rr['compiler_cache']['protocol']=='fresh_cold_per_lane_all_four_arms' and 'no warmup or subtraction' in rr['compiler_cache']['first_compile_cost'])
 for arm,prev in [('strong-gg','raw'),('full-v5','strong-gg'),('naive','full-v5')]:
  put(H/'arms'/prev/'analysis/GATE_RESULT.json',{'pass_for_next_arm':True,'next_arm':arm,'wire_sha256':wire})
  sys.argv=['prepare_arm.py','--arm',arm];prep.main();b=H/'arms'/arm/'bound-v01';ready=json.loads((b/'READY.json').read_text());job=json.loads((b/'arm-job.json').read_text())
  check('same cold protocol and default v01 for '+arm,ready['attempt']==1 and ready['compiler_cache']==rr['compiler_cache'] and not any(x.startswith(('--triton-cache-seed','--triton-cache-policy')) for x in job['replay_argv']))
 check('cache flag removal handles equals syntax and leaves other options',prep.cold_cache_argv(['x','--triton-cache-seed=/old','--triton-cache-policy=candidate','--out','/new'])==['x','--out','/new'])
 try:sys.argv=['prepare_arm.py','--arm','strong-gg','--attempt','2'];prep.main()
 except AssertionError:check('only authorized zero-request Raw gets attempt2',True)
 else:raise AssertionError('allowed unauthorized automatic rerun')
 # Exercise run_arm main without any connector or subprocess action.
 run=load('cpu_run_arm',S/'run_arm.py');run.HERE=H
 (H/'versioned224.py').write_text('''import json\ndef start(p,r):\n (p.parent/'REMOTE_PROCESS.json').write_text('{}')\n (p.parent/'starts.txt').write_text('once')\ndef follow(p,r):\n (p.parent/'DELIVERY_STATUS.json').write_text(json.dumps({'phase':'actual_stage_failure_archived'}))\n''')
 put(H/'arms/raw/RUN_STATUS.json',{'phase':'failed_archived','old_attempt':1});old_status=(H/'arms/raw/RUN_STATUS.json').read_bytes()
 sys.argv=['run_arm.py','--arm','raw','--ready',str(new/'READY.json')];run.main()
 check('old failed arm status cannot block explicit v02',(new/'starts.txt').read_text()=='once' and json.loads((new/'RUN_STATUS.json').read_text())['phase']=='failed_archived')
 check('process and run status are per-bound',(new/'LOCAL_PROCESS.json').is_file() and (H/'arms/raw/RUN_STATUS.json').read_bytes()==old_status)
 m=(new/'starts.txt').stat().st_mtime_ns;run.main()
 check('same terminal bound cannot rerun GPU',(new/'starts.txt').stat().st_mtime_ns==m)
 # v01 legacy READY needs arm identity only for this isolated main fixture.
 put(old/'READY.json',{'arm':'raw'})
 sys.argv=['run_arm.py','--arm','raw'];run.main()
 check('legacy v01 terminal is retained and not resubmitted',not (old/'starts.txt').exists())
 # Latest authorized v03: same complete input, archived zero-request v02.
 import shutil
 actual_scope=json.loads((S/'SCOPE_CONFIRMATION_PROBES_THEN_FULL.json').read_text())
 actual_scope['same_wire']=wire
 put(H/'SCOPE_CONFIRMATION_PROBES_THEN_FULL.json',actual_scope)
 for name in ('USER_STOP_REQUEST.json','LIVE_STATUS.json','DELIVERY_STATUS.json'):
  shutil.copyfile(S/'arms/raw/bound-v02'/name,new/name)
 real_receipt=S.parent/'receipts/h20-20261205-tight220-raw-v02--tight220-raw-v02'
 receipt=R/'receipts'/real_receipt.name
 shutil.copytree(real_receipt,receipt)
 verified=json.loads((receipt/'verified.json').read_text())
 archive=R/'downloads'/Path(verified['path']).name;archive.parent.mkdir()
 shutil.copyfile(S.parent/'downloads'/archive.name,archive)
 before_old={str(p.relative_to(H)):sha(p) for folder in [old,new] for p in folder.rglob('*') if p.is_file()}
 sys.argv=['prepare_arm.py','--arm','raw','--attempt','3'];prep.main()
 latest=H/'arms/raw/bound-v03';r3=json.loads((latest/'READY.json').read_text())
 check('explicitly authorized interrupted v02 creates only independent v03',r3['attempt']==3 and r3['plan']['run'].endswith('-v03') and r3['plan']['steps'][0]['archive_snapshot'].endswith('-v03'))
 check('v01 and v02 remain byte-identical after v03 binding',all(sha(H/k)==h for k,h in before_old.items()))
 check('v02 classified as interruption before requests not performance failure',r3['startup_continuation']['classification']=='interrupted_before_requests' and r3['startup_continuation']['performance_gate_evaluated'] is False)
 check('Raw health probe is complete220 reusable baseline evidence',r3['role']=='Raw health probe' and r3['result_reuse']==dict(complete_requests=220,reuse_complete_results=True,duplicate_baseline_measurement=False,new_short_window=False))
 strong=json.loads((H/'arms/strong-gg/bound-v01/READY.json').read_text())
 check('Strong is a reusable high-pressure baseline',strong['role']=='Strong-GG high-pressure baseline' and strong['result_reuse']['reuse_complete_results'])
 check('v03 keeps the identical frozen wire and cold protocol',r3['workload_sha256']==wire and r3['compiler_cache']==rr['compiler_cache'])
 scope_path=H/'SCOPE_CONFIRMATION_PROBES_THEN_FULL.json'
 actual_scope['allow_Raw_resume_after_user_stop']=False;put(scope_path,actual_scope)
 try:prep.raw_user_stop_continuation(release)
 except AssertionError:check('v03 cannot proceed without latest explicit resume permission',True)
 else:raise AssertionError('unpermitted v03')
 actual_scope['allow_Raw_resume_after_user_stop']=True;put(scope_path,actual_scope)
 live=json.loads((new/'LIVE_STATUS.json').read_text());live['SSE_started']=1;put(new/'LIVE_STATUS.json',live)
 try:prep.raw_user_stop_continuation(release)
 except AssertionError:check('v03 continuation rejects any started request',True)
 else:raise AssertionError('nonzero-request v03')
 live['SSE_started']=0;put(new/'LIVE_STATUS.json',live)
 saved=archive.read_bytes();archive.write_bytes(b'tampered')
 try:prep.raw_user_stop_continuation(release)
 except AssertionError:check('v03 requires verified archived bytes',True)
 else:raise AssertionError('unverified v02 archive')
 archive.write_bytes(saved)
 # True stage state wins over a stale running controller and stale complete.
 module=ast.parse((S/'versioned224.py').read_text());phase_fn=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='delivery_phase');ns={};exec(compile(ast.Module(body=[phase_fn],type_ignores=[]),str(S/'versioned224.py'),'exec'),ns)
 race=json.loads((S/'arms/raw/bound-v02/DELIVERY_STATUS.json').read_text())
 prior_ready=json.loads((S/'arms/raw/bound-v02/READY.json').read_text())
 check('real archived-failure/running-controller race resolves failed',ns['delivery_phase'](prior_ready['plan'],race['completed'],race['remote'])=='actual_stage_failure_archived')
 check('unarchived failed stage remains archiving',ns['delivery_phase'](prior_ready['plan'],{},race['remote'])=='archiving_stage_failure')
 check('failed completed snapshot remains failed if remote stage disappears',ns['delivery_phase'](prior_ready['plan'],race['completed'],{'stages':{},'controller':{'phase':'running'}})=='actual_stage_failure_archived')
 check('run_arm independently refuses QC for misleading complete failure',not run.stages_allow_qc(prior_ready,race))
 label=prior_ready['plan']['steps'][0]['label']
 success={'phase':'complete','completed':{label:{'stage':{'phase':'complete','holder_restored':True},'payload_and_archive_verified':True}},'remote':{'stages':{label:{'phase':'complete'}},'controller':{'phase':'running'}}}
 check('successful real stage remains eligible despite controller timing',run.stages_allow_qc(prior_ready,success) and ns['delivery_phase'](prior_ready['plan'],success['completed'],success['remote'])=='complete')
 success['completed'][label]['payload_and_archive_verified']=False
 check('QC still requires payload/archive verification',not run.stages_allow_qc(prior_ready,success))
 # Run real wrapper through the race; subprocess/QC must never be invoked.
 (H/'versioned224.py').write_text("import json\ndef start(p,r):\n (p.parent/'REMOTE_PROCESS.json').write_text('{}')\ndef follow(p,r):\n label=r['plan']['steps'][0]['label']\n (p.parent/'DELIVERY_STATUS.json').write_text(json.dumps({'phase':'complete','completed':{label:{'stage':{'phase':'failed','holder_restored':True},'payload_and_archive_verified':True}},'remote':{'controller':{'phase':'running'},'stages':{label:{'phase':'failed'}}}}))\n")
 for name in ('USER_STOP_REQUEST.json','LIVE_STATUS.json'):shutil.copyfile(new/name,latest/name)
 saved_subprocess=run.subprocess.run
 run.subprocess.run=lambda *a,**k:(_ for _ in ()).throw(AssertionError('failed stage reached performance QC'))
 sys.argv=['run_arm.py','--arm','raw','--ready',str(latest/'READY.json')];run.main()
 run.subprocess.run=saved_subprocess
 outcome=json.loads((latest/'RUN_STATUS.json').read_text())
 check('actual run wrapper archives interruption without executing QC',outcome['phase']=='failed_archived' and outcome['stage_outcome']=='interrupted_before_requests' and outcome['performance_gate_evaluated'] is False)

for p in [S/'prepare_arm.py',S/'run_arm.py',S/'versioned224.py']:compile(p.read_bytes(),str(p),'exec')
print(json.dumps({'passed':True,'checks':checks,'check_count':len(checks),'remote_calls':0,'GPU_runs':0,'source_files_changed':False,'controller_sha256':{p.name:sha(p) for p in [S/'prepare_arm.py',S/'run_arm.py',S/'versioned224.py']}},indent=2))
