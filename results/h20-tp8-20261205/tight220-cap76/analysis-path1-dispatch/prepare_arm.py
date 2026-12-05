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


def initial_strong_authorization():
    """New human cap76 scope uses old Raw only as completed runtime evidence."""
    auth=read(HERE/'HUMAN_AUTHORIZATION.json')
    assert auth['approved'] is True and auth['human_quote']=='开始跑吧'
    assert auth['sequence']==['strong-gg','full-v5','naive','raw']
    assert auth['uniform_capacity_GiB']==dict(cap=76,high=48,low=38)
    old=ROOT/'full-v5-tight220/arms/raw/failure-analysis/RAW_MEASUREMENT_DIAGNOSTIC.json'
    facts=read(old)
    assert facts['requests']==220 and facts['output_tokens']==120009
    assert facts['wire_sha256']==auth['wire_sha256']
    assert all(facts[k] is True for k in ['all_original_payloads_verified','all_SSE_input_and_output_lengths_verified',
        'original_clocks_and_DAG_verified','all_eight_exit_observations_verified','fresh_physical_drain_verified'])
    assert facts['stage']['phase']=='complete' and facts['stage']['holder_restored'] is True
    assert facts['formal_budget_pass'] is False and facts['accepted_formal_comparison'] is False
    return dict(human_authorization=str(HERE/'HUMAN_AUTHORIZATION.json'),human_authorization_sha256=digest(HERE/'HUMAN_AUTHORIZATION.json'),
        completed_Raw56_runtime_evidence=str(old),completed_Raw56_runtime_evidence_sha256=digest(old),
        old_Raw56_budget_pass=False,old_Raw56_accepted_as_cap76_baseline=False,
        distinction='Same-wire completed runtime facts only; new cap76 Strong starts by explicit human authorization')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=['raw','strong-gg','full-v5','naive'],required=True)
    parser.add_argument('--attempt',type=int,default=1)
    parser.add_argument('--continuation-authorization',type=Path);args=parser.parse_args()
    arm=args.arm;release=read(HERE/'CPU_RELEASE_READY.json')
    assert args.attempt==1,'Only one new cap76 v01 per arm is authorized; no automatic retries'
    assert all(release[k] for k in ['local_Full_CPU_pass','remote_Full_CPU_pass','local_tight_CPU_pass','remote_tight_CPU_pass','source_and_CPU_published_before_GPU'])
    assert release['experiment']=='tight220-cap76' and release['uniform_capacity']==dict(cap=76,high=48,low=38)
    assert release['candidate_manifest_sha256']==digest(HERE/'CANDIDATE_MANIFEST.json')
    auth=read(HERE/'HUMAN_AUTHORIZATION.json');assert auth['approved'] and auth['wire_sha256']==release['wire_sha256']
    previous={'full-v5':'strong-gg','naive':'full-v5','raw':'naive'}
    prior=None;initial=None;continuation=None
    if args.continuation_authorization:
        from human_path1_continuation import authorize
        continuation=authorize(arm,HERE,args.continuation_authorization)
        # Preserve the actual predecessor gate, including Full's failure. The
        # independent route decision is recorded separately, never as a pass.
        prior=HERE/'arms'/previous[arm]/'analysis/GATE_RESULT.json'
    elif arm in previous:
        prior=HERE/'arms'/previous[arm]/'analysis/GATE_RESULT.json';gate=read(prior)
        assert gate['pass_for_next_arm'] and gate['next_arm']==arm and gate['wire_sha256']==release['wire_sha256']
        assert gate['experiment']=='tight220-cap76' and gate['uniform_capacity']==dict(cap=76,high=48,low=38)
    else:
        assert arm=='strong-gg'
        initial=initial_strong_authorization()
    full=arm=='full-v5';source=ROOT/('source-h20-v10-full-v5' if full else 'source-h20-v09-full-v4')
    manifest_path=ROOT/('SOURCE_V10_FULL_V5_MANIFEST.json' if full else 'SOURCE_V09_FULL_V4_MANIFEST.json')
    manifest=read(manifest_path)
    for n,h in manifest['files'].items():assert digest(source/n)==h,n
    freeze=read(ROOT/'inputs-v10-tight220-cap76-20261205/FREEZE_RECEIPT.json')
    assert digest(freeze['workload'])==freeze['wire_sha256']==release['wire_sha256']
    version=f'v{args.attempt:02d}'
    destination=HERE/'arms'/arm/('bound-'+version);destination.mkdir(parents=True,exist_ok=True)
    assert not (destination/'READY.json').exists(),'Existing immutable arm; resume it instead of creating another'
    remote='/home/shared/moccl/omnikvs-h20-20261202'
    run='h20-20261205-tight220-cap76-'+arm+'-'+version;stage='n224-tight220-cap76-'+arm+'-'+version;lane=arm+'-replay'
    controller=remote+'/controllers/'+run;output=remote+'/runs/'+run
    remote_source=remote+'/repo-h20-20261205-'+('v10-full-v5' if full else 'v09-full-v4')
    template=read(ROOT/'full-v4-formal/bound-v01/full-job.json');argv=cold_cache_argv(template['replay_argv'])
    argv[1]=controller+'/tight_harness.py'
    updates={'--source':remote_source,'--out':output,'--preflight':output+'/preflight/preflight.json',
        '--profile':remote+'/inputs/h20-20261205-tight220-cap76-v01/profile.json',
        '--workload':remote+'/inputs/h20-20261205-tight220-cap76-v01/tight220-scale015-delay015-cap15.json',
        '--arm':'full' if full else arm,'--lane':lane}
    for k,v in updates.items():argv[argv.index(k)+1]=v
    profile=read(ROOT/'inputs-v10-tight220-cap76-20261205/profile.json')
    cold_cache=dict(protocol='fresh_cold_per_lane_all_four_arms',compiler_candidate_reuse=False,
        seed=None,policy='native_default_strict_without_seed',first_compile_cost='included in native startup/first-use measurements; no warmup or subtraction')
    role={'raw':'Raw cap76 formal comparison after Naive','strong-gg':'Strong-GG cap76 high-pressure baseline',
          'full-v5':'Full-v5 cap76 formal','naive':'Naive cap76 conditional comparison'}[arm]
    reuse=dict(complete_requests=220,reuse_complete_results=True,
               duplicate_baseline_measurement=False,new_short_window=False)
    job=dict(arm='full' if full else arm,attempt=args.attempt,replay_argv=argv,compiler_cache=cold_cache,formal_input=dict(wire_sha256=freeze['wire_sha256'],requests=220,
        arrival_scale=.15,dependency_delay_multiplier=.15,dependency_delay_cap_s=15,profile=profile),
        role=role,result_reuse=reuse,uniform_SSD_GiB=dict(cap=76,high=48,low=38),no_automatic_performance_rerun=True)
    python=argv[0]
    plan=dict(node='224',root=remote,python=python,source=remote_source,run=run,output=output,controllers=controller,
        stages_role=job['role'],steps=[dict(label=stage,argv=[python,'-B',controller+'/formal_arm224.py',controller+'/arm-job.json'],
        timeout_s=14400,archive_lane=lane,archive_snapshot='tight220-cap76-'+arm+'-'+version)])
    for n in ['node224_driver.py','formal_arm224.py','dev_harness.py','tight_harness.py','tight_capacity.py']:shutil.copyfile(HERE/n,destination/n)
    write(destination/'arm-job.json',job);write(destination/'node224-plan.json',plan)
    handoff=dict(node='224',ownership_transferred=True,cpu_contract_224_passed=True,
        skip_GPU_short_by_explicit_user_request=True,user_request=str(HERE/'HUMAN_AUTHORIZATION.json'),
        source_manifest=str(manifest_path),source_local_directory=str(source),source_remote_path=remote_source,
        observability_contract=str(ROOT/'full-v5-upgrade/OBSERVABILITY_CONTRACT.json') if full else None,
        logical_event_reader=read(ROOT/'full-v4-formal/OWNERSHIP_HANDOFF.json')['logical_event_reader'],
        CPU_release=str(HERE/'CPU_RELEASE_READY.json'),epoch=time.time())
    handoff_path=destination/'OWNERSHIP_HANDOFF.json';write(handoff_path,handoff)
    names=['node224_driver.py','formal_arm224.py','dev_harness.py','tight_harness.py','tight_capacity.py','arm-job.json','node224-plan.json']
    ready=dict(arm=arm,attempt=args.attempt,lane=lane,plan=plan,files={n:digest(destination/n) for n in names},
        experiment='tight220-cap76',compiler_cache=cold_cache,startup_continuation=None,initial_authorization=initial,role=role,result_reuse=reuse,
        candidate_manifest_sha256=release['candidate_manifest_sha256'],
        source_receipt='SOURCE_H20_20261205_'+('V10_FULL_V5' if full else 'V09_FULL_V4')+'.json',
        source_archive_sha256=manifest['archive_sha256'],source_manifest=str(manifest_path),source_local_directory=str(source),
        ownership_handoff_receipt=str(handoff_path),workload_local=freeze['workload'],workload_sha256=freeze['wire_sha256'],
        formal_requests=220,arrival_scale=.15,prior_arm_gate=str(prior) if prior else None,
        short_explicitly_waived_by_user=True,one_arm_only=True,uniform_capacity=dict(cap=76,high=48,low=38),epoch=time.time())
    if continuation is not None:
        ready['human_path1_continuation']=continuation
    write(destination/'READY.json',ready);print(destination/'READY.json')


if __name__=='__main__':main()
