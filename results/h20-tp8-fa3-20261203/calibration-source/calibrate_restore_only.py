"""One dedicated TP8 calibration worker; production source remains unchanged."""
from pathlib import Path
import argparse,hashlib,json,sys,subprocess,time,traceback,shutil
cli=argparse.ArgumentParser();cli.add_argument('--source',type=Path,required=True);cli.add_argument('--template',type=Path,required=True);cli.add_argument('--out',type=Path,required=True);cli.add_argument('--side',choices=['native','rolling'],required=True);cli.add_argument('--replica',type=int,choices=[0,1],required=True);opt=cli.parse_args()
D=Path(__file__).resolve().parent;sys.path.insert(0,str(opt.source));import run as runner
import assemble
plan=json.loads(opt.template.read_text());sys.argv=plan['argv'][1:];args=runner.parse();profile=json.loads(args.profile.read_text());info=json.loads((args.out/'preflight/preflight.json').read_text())
assert info['pass'] and info['bundle_source']==runner.release_signature()
args.arm='full';args.workload=None;args.prices=None;args.serve_only=False
run=opt.out;budget=runner.profile_geometry().budget(profile,arm='full');runner.check_port(args.port)
assert shutil.disk_usage(args.ssd).free>=budget['ssd_cap_bytes']+4*runner.GIB
argv,env=runner.materialize(run,'full',profile,budget,info['cpu_affinity'],args.port)
work=run/'work';overlay=D/'prepared-overlay-v4';manifest=json.loads((overlay/'MANIFEST.json').read_text());patches={}
mapping={
 'bench/natural_pressure/service_trace.py':['worker/launch-sources/bench/natural_pressure/service_trace.py'],
 'tp2-storage/rev9_async_host.py':['worker/launch-sources/tp2-storage/rev9_async_host.py','rev15/backend-a3/experimental/rev9_async_host.py'],
 'tp2_prices.py':['worker/launch-sources/tp2_prices.py'],
 'tp8_price_probe.py':['worker/launch-sources/tp8_price_probe.py'],
}
for src,targets in mapping.items():
 data=(overlay/src).read_bytes();assert hashlib.sha256(data).hexdigest()==manifest[src]['output_sha256']
 for target in targets:
  dest=work/target;before=runner.digest(dest) if dest.exists() else None
  assert before==manifest[src].get('input_sha256'),(target,before,manifest[src])
  dest.write_bytes(data);patches[target]={'before':before,'after':runner.digest(dest)}
# Actual execution imports the analysis path; patch both active and launch copies.
for rel in ['analysis/osdi-natural-agent-critical-path-20261124/missing_suffix/execution.py','worker/launch-sources/resident/missing_suffix/execution.py']:
 dest=work/rel;s=dest.read_text();before=runner.digest(dest);anchor='def try_promote(scheduler, req, obj):\n';assert s.count(anchor)==1
 s=s.replace(anchor,anchor+'    import tp8_price_probe\n    if tp8_price_probe.hold_promotion(req):\n        return\n')
 anchor='def after_batch(scheduler, batch):\n    if PARTIAL_NATIVE_PAGES and resident.ACTIVE:\n';assert s.count(anchor)==1
 s=s.replace(anchor,'def after_batch(scheduler, batch):\n    import tp8_price_probe\n    calibration_hold = any(tp8_price_probe.hold_promotion(req) for req in batch.reqs)\n    if PARTIAL_NATIVE_PAGES and resident.ACTIVE and not calibration_hold:\n')
 compile(s,str(dest),'exec');dest.write_text(s);patches[rel]={'before':before,'after':runner.digest(dest)}
# Correct the actual Rev15 subclass used by this runtime, not its overridden base.
rel='rev15/backend-a3/experimental/rev15_restore.py';dest=work/rel
s=dest.read_text();before=runner.digest(dest)
assert before=='80b5daed46b6d556503c74da07b13ab5d936b9d1cb499928159d32f1991a4a06'
anchor='        def get(self,tree,req,anchor):\n';assert s.count(anchor)==1
s=s.replace(anchor,anchor+'            import time, tp8_price_probe\n            price_begin_ns = time.monotonic_ns()\n')
anchor='                self.pending[key]=ticket;self.used+=charge\n';assert s.count(anchor)==1
s=s.replace(anchor,anchor+'                tp8_price_probe.restore_queued(ticket,req,price_begin_ns)\n')
compile(s,str(dest),'exec');dest.write_text(s);patches[rel]={'before':before,'after':runner.digest(dest)}
fresh=assemble.stage_environment(work,profile,budget,'full',info['cpu_affinity'],False)
for key,value in fresh.items():
 if key.endswith('_MANIFEST') or key in ['OSDI_RESTORE_EXPECTED_SHA','OSDI_TP_STORAGE_MODULE_SHA256']:env[key]=value
runner.init_run(run,'TP8 calibration only',profile,'full');ssd=runner.new_ssd(args,run.name)
identity={'model_sha256':info['model']['index_sha256'],'source_sha256':info['bundle_source'],'profile_sha256':runner.digest(args.profile),'backend_evidence_sha256':runner.digest(args.out/'preflight/preflight.json')}
lengths=[8192,16384,32768,24576];cases=[]
for length in lengths:
 name=f'price-{length}-reader';rid='smoke-'+name
 cases.append(dict(side='restore',case_id=f'restore-after-first-use-{length}',pair_id=f'restore-after-first-use-{length}',rids=[rid],focal_rid=rid,start_progress=[0],steps=2,measure_restore=True,output_dir=f'/run/osdi/price-cases/{length}'))
# The observed first restore is recorded separately, never a fit sample.
prime_rid='smoke-price-prime-reader'
cases.insert(0,dict(side='restore',case_id='restore-first-use-excluded',pair_id='restore-first-use-excluded',rids=[prime_rid],focal_rid=prime_rid,start_progress=[0],steps=2,measure_restore=True,output_dir='/run/osdi/price-cases/prime'))
cfg=dict(tp_size=8,backend=['fa3','flashinfer'],carrier_backend='triton',identity=identity,prepare_device_cache=True,native_slots=profile['native_slots'],recurrent_slots=profile['recurrent_slots'],cases=cases)
runner.write_json(run/'price-config.json',cfg);runner.write_json(run/'CALIBRATION_OVERLAY.json',dict(patches=patches,identity=identity,side=opt.side,replica=opt.replica,scope='same input and one-reader cohort at output progress 32..63; autoregressive history recorded; not bitwise full-state equivalence',production_source_unchanged=True))
# The dedicated hook holds elastic views for the same bounded rolling window.
# Preserve native-view caps so the unchanged online-cohort installer is valid.
env.update(OSDI_TP8_CALIBRATION_ONLY='1',OSDI_TP8_PRICE_PROBE_JSON='/run/osdi/price-config.json',OSDI_TP2_PAIRED_CALIBRATION='admission:'+opt.side,OSDI_TP8_SHARED_NUMERICS='0')
mounts=json.loads((run/'mounts.json').read_text());mounts['effective']={str(p.relative_to(work)):runner.digest(p) for p in work.rglob('*') if p.is_file()};runner.write_json(run/'mounts.json',mounts)
runner.write_json(run/'command.json',{'env':env,'args':argv});cmd=runner.container(args,run,ssd,info['devices'],profile,info['model'],env=env);runner.write_json(run/'launch.json',{'arm':'full-calibration-only','ssd':str(ssd),'argv':argv,'identity':identity})
process=None
try:
 with (run/'server.log').open('xb') as log:
  process=subprocess.Popen([*cmd,'-u','-m','sglang.launch_server',*argv],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  ranks=runner.wait_ready(process,run,args.port,profile);print('CALIBRATION READY',run,flush=True)
  stream=runner.workload.Stream(run,args.port)
  def settle():runner.wait_drain(run,ranks,time.time(),alive=lambda:process.poll() is None)
  try:
   prime=runner.workload.ids('price-prime-seed',8192)
   stream.send('price-prime-seed',prime+[4600],1).result(timeout=420);settle()
   stream.send('price-prime-reader',prime+runner.workload.ids('price-prime-tail',256),1).result(timeout=420);settle()
   runner.write_json(run/'FIRST_USE_EXCLUSION.json',{'excluded_case':'prime','reason':'prior actual first restoration0.467s versus later0.105..0.138s makes frozen linear fit negative; retain first-use cost separately','production_cold_policy_changed':False,'all_measured_readers_device_evicted':True,'no_decode_repetition':True})
   for length in lengths:
    prefix=runner.workload.ids(f'price-{length}-seed',length)
    stream.send(f'price-{length}-seed',prefix+[4600],1).result(timeout=420);settle()
    # The opt-in scheduler hook uses the existing Device eviction API before
    # this reader's admission; Host remains intact in both paired sides.
    stream.send(f'price-{length}-reader',prefix+runner.workload.ids(f'price-{length}-tail',256),1).result(timeout=420);settle()
  finally:stream.close()
  after=max(x['ended_ns'] for x in stream.out.values())/1e9;drain=runner.wait_drain(run,ranks,after,alive=lambda:process.poll() is None);runner.write_json(run/'physical-drain.json',{'after':after,'ranks':drain})
  runner.write_json(run/'CALIBRATION_REQUESTS_COMPLETE.json',{'pass':True,'requests':len(stream.out),'side':'restore-only','replica':opt.replica,'prices_fitted':False,'first_use_recorded_separately':True,'measured_cases':4,'decode_cohorts_reused_from_prior_workers':True})
except BaseException as exc:
 runner.write_json(run/'failure.json',{'error':repr(exc),'traceback':traceback.format_exc()});raise
finally:
 if process is not None:runner.stop_worker(process,args,None)
