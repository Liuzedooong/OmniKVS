"""Bind exactly one authorized arm; later arms require the preceding gate."""
from hashlib import sha256
import argparse
import json
from pathlib import Path
import shutil
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent


def read(p):return json.loads(Path(p).read_text())
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def digest(p):return sha256(Path(p).read_bytes()).hexdigest()


def cold_cache_argv(argv):
    """No cross-profile compiler candidates; every new lane compiles cold."""
    result=[];index=0
    while index<len(argv):
        value=argv[index]
        if value in ('--triton-cache-seed','--triton-cache-policy'):
            assert index+1<len(argv),'Missing optional compiler-cache argument'
            index+=2
        elif value.startswith(('--triton-cache-seed=','--triton-cache-policy=')):
            index+=1
        else:
            result.append(value);index+=1
    return result


def raw_user_stop_continuation(release):
    """Bind the explicitly authorized continuation of interrupted Raw v02."""
    scope_path=HERE/'SCOPE_CONFIRMATION_PROBES_THEN_FULL.json';scope=read(scope_path)
    assert scope['allow_Raw_resume_after_user_stop'] is True
    assert scope['same_wire']==release['wire_sha256']
    prior=HERE/'arms/raw/bound-v02';ready=read(prior/'READY.json')
    stop=read(prior/'USER_STOP_REQUEST.json');live=read(prior/'LIVE_STATUS.json')
    assert scope['epoch']>stop['epoch'] and stop['SSE_files_before_stop']==0
    assert ready['arm']=='raw' and ready['attempt']==2 and ready['workload_sha256']==release['wire_sha256']
    assert live['ready'] is False and live['SSE_started']==live['SSE_finished']==0
    step=ready['plan']['steps'][0]
    assert live['stage']['phase']=='failed' and live['stage']['holder_restored'] is True
    assert live['stage']['pid']==stop['stage_pid'] and 'stage termination requested' in live['stage']['error']
    delivered=read(prior/'DELIVERY_STATUS.json')['completed'][step['label']]
    assert delivered['stage']['phase']=='failed' and delivered['payload_and_archive_verified'] is True
    receipt=ROOT/'receipts'/(ready['plan']['run']+'--'+step['archive_snapshot'])
    verified=read(receipt/'verified.json');manifest=read(receipt/'manifest.json')
    assert verified['payload_verified'] is True and manifest['run']==ready['plan']['run']
    assert manifest['stages']==[step['label']] and manifest['snapshot']==step['archive_snapshot']
    assert len(manifest['files'])==verified['files']
    for entry in manifest['files']:
        path=receipt/entry['path']
        assert path.stat().st_size==entry['bytes'] and digest(path)==entry['sha256'],entry['path']
    archived_stage=read(receipt/'stages'/step['label']/'stage-status.json')
    assert archived_stage['phase']=='failed' and archived_stage['holder_restored'] is True
    assert archived_stage['pid']==stop['stage_pid']
    archive=ROOT/'downloads'/Path(verified['path']).name
    assert archive.stat().st_size==verified['bytes'] and digest(archive)==verified['sha256']
    return dict(reason='explicit_user_resume_after_scope_interpretation_stop',
        classification='interrupted_before_requests',performance_gate_evaluated=False,
        scope_confirmation=str(scope_path),prior_ready=str(prior/'READY.json'),
        user_stop_receipt=str(prior/'USER_STOP_REQUEST.json'),prior_payload_receipt=str(receipt/'verified.json'),
        prior_archive_sha256=verified['sha256'],automatic_performance_rerun=False)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=['raw','strong-gg','full-v5','naive'],required=True)
    parser.add_argument('--attempt',type=int,default=1);args=parser.parse_args()
    arm=args.arm;release=read(HERE/'CPU_RELEASE_READY.json')
    assert args.attempt==1 or (arm=='raw' and args.attempt in (2,3)),'Only the explicitly authorized zero-request Raw continuations may use attempts 2 or 3'
    continuation=None
    if args.attempt==2:
        failed=read(HERE/'arms/raw/LIVE_STATUS.json')
        assert failed['stage']['phase']=='failed' and failed['stage']['holder_restored'] is True
        assert failed['ready'] is False and failed['SSE_started']==failed['SSE_finished']==0
        assert failed['failure']['error']=='compiler candidate profile mismatch'
        continuation=dict(reason='zero_request_compiler_profile_startup_failure',
            prior_ready=str(HERE/'arms/raw/bound-v01/READY.json'),automatic_performance_rerun=False)
    elif args.attempt==3:
        continuation=raw_user_stop_continuation(release)
    assert all(release[k] for k in ['local_Full_CPU_pass','remote_Full_CPU_pass','local_tight_CPU_pass','remote_tight_CPU_pass','source_and_CPU_published_before_GPU'])
    previous={'strong-gg':'raw','full-v5':'strong-gg','naive':'full-v5'}
    prior=None
    if arm in previous:
        prior=HERE/'arms'/previous[arm]/'analysis/GATE_RESULT.json';gate=read(prior)
        assert gate['pass_for_next_arm'] and gate['next_arm']==arm and gate['wire_sha256']==release['wire_sha256']
    full=arm=='full-v5';source=ROOT/('source-h20-v10-full-v5' if full else 'source-h20-v09-full-v4')
    manifest_path=ROOT/('SOURCE_V10_FULL_V5_MANIFEST.json' if full else 'SOURCE_V09_FULL_V4_MANIFEST.json')
    manifest=read(manifest_path)
    for n,h in manifest['files'].items():assert digest(source/n)==h,n
    freeze=read(ROOT/'inputs-v10-tight220-20261205/FREEZE_RECEIPT.json')
    assert digest(freeze['workload'])==freeze['wire_sha256']==release['wire_sha256']
    version=f'v{args.attempt:02d}'
    destination=HERE/'arms'/arm/('bound-'+version);destination.mkdir(parents=True,exist_ok=True)
    assert not (destination/'READY.json').exists(),'Existing immutable arm; resume it instead of creating another'
    remote='/home/shared/moccl/omnikvs-h20-20261202'
    run='h20-20261205-tight220-'+arm+'-'+version;stage='n224-tight220-'+arm+'-'+version;lane=arm+'-replay'
    controller=remote+'/controllers/'+run;output=remote+'/runs/'+run
    remote_source=remote+'/repo-h20-20261205-'+('v10-full-v5' if full else 'v09-full-v4')
    template=read(ROOT/'full-v4-formal/bound-v01/full-job.json');argv=cold_cache_argv(template['replay_argv'])
    argv[1]=controller+'/tight_harness.py'
    updates={'--source':remote_source,'--out':output,'--preflight':output+'/preflight/preflight.json',
        '--profile':remote+'/inputs/h20-20261205-tight220-v01/profile.json',
        '--workload':remote+'/inputs/h20-20261205-tight220-v01/tight220-scale015-delay015-cap15.json',
        '--arm':'full' if full else arm,'--lane':lane}
    for k,v in updates.items():argv[argv.index(k)+1]=v
    profile=read(ROOT/'inputs-v10-tight220-20261205/profile.json')
    cold_cache=dict(protocol='fresh_cold_per_lane_all_four_arms',compiler_candidate_reuse=False,
        seed=None,policy='native_default_strict_without_seed',first_compile_cost='included in native startup/first-use measurements; no warmup or subtraction')
    role={'raw':'Raw health probe','strong-gg':'Strong-GG high-pressure baseline',
          'full-v5':'Full-v5 formal','naive':'Naive conditional comparison'}[arm]
    reuse=dict(complete_requests=220,reuse_complete_results=arm in {'raw','strong-gg'},
               duplicate_baseline_measurement=False,new_short_window=False)
    job=dict(arm='full' if full else arm,attempt=args.attempt,replay_argv=argv,compiler_cache=cold_cache,formal_input=dict(wire_sha256=freeze['wire_sha256'],requests=220,
        arrival_scale=.15,dependency_delay_multiplier=.15,dependency_delay_cap_s=15,profile=profile),
        role=role,result_reuse=reuse,uniform_SSD_GiB=dict(cap=56,high=48,low=38),no_automatic_performance_rerun=True)
    python=argv[0]
    plan=dict(node='224',root=remote,python=python,source=remote_source,run=run,output=output,controllers=controller,
        stages_role=job['role'],steps=[dict(label=stage,argv=[python,'-B',controller+'/formal_arm224.py',controller+'/arm-job.json'],
        timeout_s=14400,archive_lane=lane,archive_snapshot='tight220-'+arm+'-'+version)])
    for n in ['node224_driver.py','formal_arm224.py','dev_harness.py','tight_harness.py','tight_capacity.py']:shutil.copyfile(HERE/n,destination/n)
    write(destination/'arm-job.json',job);write(destination/'node224-plan.json',plan)
    handoff=dict(node='224',ownership_transferred=True,cpu_contract_224_passed=True,
        skip_GPU_short_by_explicit_user_request=True,user_request=str(ROOT/'full-v5-upgrade/REQUEST.json'),
        source_manifest=str(manifest_path),source_local_directory=str(source),source_remote_path=remote_source,
        observability_contract=str(ROOT/'full-v5-upgrade/OBSERVABILITY_CONTRACT.json') if full else None,
        logical_event_reader=read(ROOT/'full-v4-formal/OWNERSHIP_HANDOFF.json')['logical_event_reader'],
        CPU_release=str(HERE/'CPU_RELEASE_READY.json'),epoch=time.time())
    handoff_path=destination/'OWNERSHIP_HANDOFF.json';write(handoff_path,handoff)
    names=['node224_driver.py','formal_arm224.py','dev_harness.py','tight_harness.py','tight_capacity.py','arm-job.json','node224-plan.json']
    ready=dict(arm=arm,attempt=args.attempt,lane=lane,plan=plan,files={n:digest(destination/n) for n in names},
        compiler_cache=cold_cache,startup_continuation=continuation,role=role,result_reuse=reuse,
        source_receipt='SOURCE_H20_20261205_'+('V10_FULL_V5' if full else 'V09_FULL_V4')+'.json',
        source_archive_sha256=manifest['archive_sha256'],source_manifest=str(manifest_path),source_local_directory=str(source),
        ownership_handoff_receipt=str(handoff_path),workload_local=freeze['workload'],workload_sha256=freeze['wire_sha256'],
        formal_requests=220,arrival_scale=.15,prior_arm_gate=str(prior) if prior else None,
        short_explicitly_waived_by_user=True,one_arm_only=True,uniform_capacity=dict(cap=56,high=48,low=38),epoch=time.time())
    write(destination/'READY.json',ready);print(destination/'READY.json')


if __name__=='__main__':main()
