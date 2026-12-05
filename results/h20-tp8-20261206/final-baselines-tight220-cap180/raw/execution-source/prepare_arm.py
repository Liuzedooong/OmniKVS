"""Bind one original v09 baseline, using the existing frozen 224 lifecycle."""
import argparse,json,shutil,time
from experiment import HERE,ROOT,CAPACITY,validated_inputs,read,digest
from baseline_authorization import authorize,EXPERIMENT
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def cold_cache_argv(argv):
    result=[];i=0
    while i<len(argv):
        v=argv[i]
        if v in ('--triton-cache-seed','--triton-cache-policy'):i+=2
        elif v.startswith(('--triton-cache-seed=','--triton-cache-policy=')):i+=1
        else:result.append(v);i+=1
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['naive','raw'],required=True);arm=p.parse_args().arm
    binding=authorize(arm);release=read(HERE/'CPU_RELEASE_READY.json');auth,freeze,profile=validated_inputs()
    assert release['candidate_manifest_sha256']==digest(HERE/'CANDIDATE_MANIFEST.json')
    source=ROOT/'source-h20-v09-full-v4';manifest_path=ROOT/'SOURCE_V09_FULL_V4_MANIFEST.json';manifest=read(manifest_path)
    for name,h in manifest['files'].items():assert digest(source/name)==h,name
    dest=HERE/'arms'/arm/'bound-v01';dest.mkdir(parents=True,exist_ok=True)
    assert not (dest/'READY.json').exists(),'Resume the existing immutable READY'
    remote='/home/shared/moccl/omnikvs-h20-20261202';run='h20-20261206-final-baselines-tight220-cap180-'+arm+'-v01'
    stage='n224-final-baselines-tight220-cap180-'+arm+'-v01';lane=arm+'-replay'
    controller=remote+'/controllers/'+run;output=remote+'/runs/'+run;remote_source=remote+'/repo-h20-20261205-v09-full-v4'
    argv=cold_cache_argv(read(ROOT/'full-v4-formal/bound-v01/full-job.json')['replay_argv']);argv[1]=controller+'/tight_harness.py'
    updates={'--source':remote_source,'--out':output,'--preflight':output+'/preflight/preflight.json',
        '--profile':remote+'/inputs/h20-20261205-tight220-cap180-v01/profile.json',
        '--workload':remote+'/inputs/h20-20261205-tight220-cap180-v01/tight220-scale015-delay015-cap15.json','--arm':arm,'--lane':lane}
    for k,v in updates.items():argv[argv.index(k)+1]=v
    cold=dict(protocol='fresh_cold_per_lane_all_four_arms',compiler_candidate_reuse=False,seed=None,
        policy='native_default_strict_without_seed',first_compile_cost='Original native startup/first-use protocol; no additional GPU short')
    reuse=dict(complete_requests=220,reuse_complete_results=True,duplicate_baseline_measurement=False,new_short_window=False)
    job=dict(arm=arm,attempt=1,replay_argv=argv,compiler_cache=cold,formal_input=dict(wire_sha256=freeze['wire_sha256'],requests=220,
        arrival_scale=.15,dependency_delay_multiplier=.15,dependency_delay_cap_s=15,profile=profile),
        role='Round18 original '+arm+' final comparison',result_reuse=reuse,uniform_SSD_GiB=CAPACITY,no_automatic_performance_rerun=True)
    python=argv[0];plan=dict(node='224',root=remote,python=python,source=remote_source,run=run,output=output,controllers=controller,
        stages_role=job['role'],steps=[dict(label=stage,argv=[python,'-B',controller+'/formal_arm224.py',controller+'/arm-job.json'],
        timeout_s=14400,archive_lane=lane,archive_snapshot='final-baselines-tight220-cap180-'+arm+'-v01')])
    for name in ['node224_driver.py','formal_arm224.py','dev_harness.py','tight_harness.py','tight_capacity.py']:shutil.copyfile(HERE/name,dest/name)
    write(dest/'arm-job.json',job);write(dest/'node224-plan.json',plan)
    handoff=dict(node='224',ownership_transferred=True,cpu_contract_224_passed=True,skip_GPU_short_by_explicit_user_request=True,
        user_request=str(HERE/'REQUEST.json'),source_manifest=str(manifest_path),source_local_directory=str(source),
        source_remote_path=remote_source,observability_contract=None,logical_event_reader=read(ROOT/'full-v4-formal/OWNERSHIP_HANDOFF.json')['logical_event_reader'],
        CPU_release=str(HERE/'CPU_RELEASE_READY.json'),epoch=time.time())
    handoff_path=dest/'OWNERSHIP_HANDOFF.json';write(handoff_path,handoff)
    names=['node224_driver.py','formal_arm224.py','dev_harness.py','tight_harness.py','tight_capacity.py','arm-job.json','node224-plan.json']
    ready=dict(arm=arm,attempt=1,lane=lane,plan=plan,files={name:digest(dest/name) for name in names},experiment=EXPERIMENT,
        compiler_cache=cold,startup_continuation=None,initial_authorization=binding,dispatch_authorization=binding,role=job['role'],result_reuse=reuse,
        candidate_manifest_sha256=release['candidate_manifest_sha256'],source_receipt='SOURCE_H20_20261205_V09_FULL_V4.json',
        source_archive_sha256=manifest['archive_sha256'],source_manifest=str(manifest_path),source_local_directory=str(source),
        ownership_handoff_receipt=str(handoff_path),workload_local=freeze['workload'],workload_sha256=freeze['wire_sha256'],formal_requests=220,
        arrival_scale=.15,prior_arm_gate=str(HERE/'arms/naive/analysis/GATE_RESULT.json') if arm=='raw' else None,
        short_explicitly_waived_by_user=True,one_arm_only=True,uniform_capacity=CAPACITY,epoch=time.time())
    authorize(arm,ready);write(dest/'READY.json',ready);print(dest/'READY.json')
if __name__=='__main__':main()
