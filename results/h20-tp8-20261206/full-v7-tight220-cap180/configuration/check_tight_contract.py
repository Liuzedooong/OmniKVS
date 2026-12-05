"""Actual workload/parser/materialization checks for the common tight budget."""
from array import array
from hashlib import sha256
import argparse
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
from tight_capacity import install


def read(p):return json.loads(Path(p).read_text())


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--baseline-source',type=Path,required=True)
    parser.add_argument('--inputs',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--baseline-mounts',type=Path,required=True);a=parser.parse_args()
    result=dict(schema='tight220_actual_CPU_contract_v1',source=str(a.source),inputs=str(a.inputs),
                baseline_source=str(a.baseline_source),epoch=time.time(),GPU_runs=0,checks=[],passed=False)
    def check(name,condition,**evidence):
        result['checks'].append(dict(name=name,passed=bool(condition),**evidence));assert condition,name
    try:
        sys.path.insert(0,str(a.source.resolve()))
        workload=importlib.import_module('workload');assemble=importlib.import_module('assemble')
        spec=importlib.util.spec_from_file_location('cap180_baseline_assemble',a.baseline_source.resolve()/'assemble.py')
        baseline_assemble=importlib.util.module_from_spec(spec);spec.loader.exec_module(baseline_assemble)
        geometry=importlib.import_module('osdi_tp8_geometry')
        freeze=read(a.inputs/'FREEZE_RECEIPT.json');profile=read(a.inputs/'profile.json');capacity=read(a.inputs/'capacity.json')
        wire=a.inputs/'tight220-scale015-delay015-cap15.json';raw=wire.read_bytes()
        check('wire_matches_frozen_local_remote_contract',sha256(raw).hexdigest()==freeze['wire_sha256'])
        rows=workload.validate_replay(raw,profile)
        check('actual_source_workload_validator_accepts',len(rows)==220)
        check('fixed_output_work',sum(r['max_new_tokens'] for r in rows)==120009)
        identities={r['id']:r for r in freeze['request_identities']}
        check('request_order_and_membership',list(identities)==[r['id'] for r in rows])
        for row in rows:
            prior=identities[row['id']]
            assert sha256(array('i',row['input_ids']).tobytes()).hexdigest()==prior['input_i32le_sha256']
            assert len(row['input_ids'])==prior['input_tokens'] and row['max_new_tokens']==prior['max_new_tokens']
            assert [dict(id=e['id'],at=e['at']) for e in row['after']]==prior['dependency_id_and_trigger']
        check('all220_payloads_and_DAG_trigger_identities_preserved',True)
        check('dependency_delay_cap15',all(0<=e['delay_s']<=15 for r in rows for e in r['after']))
        check('positive_integer_profile_and_physical_budget',
              profile['native_slots']==393216 and profile['recurrent_slots']==197 and profile['host_cap_mib_per_rank']==capacity['host_total_mib_per_rank'] and profile['host_pool_arg_gb_per_rank']==capacity['host_pool_arg_gb_per_rank'] and profile['ssd_gib']==180)
        check('uniform_absolute_SSD_thresholds',capacity['ssd_cap_gib']==180 and capacity['ssd_high_gib']==140 and capacity['ssd_low_gib']==96)
        baselines=read(a.baseline_mounts)
        runners={key:SimpleNamespace(materialize=value.materialize) for key,value in [('baseline',baseline_assemble),('full',assemble)]}
        for runner in runners.values():install(runner)
        materialized={}
        with tempfile.TemporaryDirectory(prefix='tight220_cpu_') as tmp:
            for arm in ['raw','strong-gg','full','naive']:
                budget=geometry.profile_geometry().budget(profile,arm=arm)
                destination=Path(tmp)/arm
                runner=runners['full' if arm=='full' else 'baseline']
                args,env=runner.materialize(destination,arm,profile,budget,list(range(192)),32970,replay=True)
                index=args.index('--hicache-storage-backend-extra-config')+1;storage=json.loads(args[index])
                check(arm+':actual_host_and_SSD_budget',budget['host_charged_per_rank']<=profile['host_cap_mib_per_rank']*1024**2 and budget['ssd_cap_bytes']==180*1024**3,
                      charged_Host_bytes=budget['host_charged_per_rank'])
                check(arm+':actual_environment180_140_96',[env.get(k) for k in ['OSDI_SSD_CAP_GIB','OSDI_SSD_HIGH_GIB','OSDI_SSD_LOW_GIB']]==['180','140','96'])
                check(arm+':actual_backend_percentage_thresholds',storage['l3_cleaner_high_watermark']==100*140/180 and storage['l3_cleaner_low_watermark']==100*96/180)
                saved=read(destination/'command.json')
                check(arm+':saved_command_matches_actual_launch',saved['env']==env and saved['args']==args)
                mount=read(destination/'mounts.json')
                if arm in baselines:
                    expected=baselines[arm]['effective'];actual=mount['effective']
                    changes=[n for n in expected.keys()|actual.keys() if expected.get(n)!=actual.get(n)]
                    check(arm+':runtime_worker_files_byte_identical_to_locked_original',not changes,changed_files=changes)
                check(arm+':unchanged_baseline_or_authorized_Full_timing',env['OSDI_PREFETCH_TIMING']==('late' if arm in {'raw','full'} else 'early'))
                if arm=='full':
                    import full_v2_patches
                    rel='env/sglang/lib/python3.12/site-packages/sglang/srt/managers/schedule_policy.py'
                    policy=a.source/'runtime/arms/full/overlay'/rel
                    effective=full_v2_patches.patch_schedule_policy(policy.read_text()).encode()
                    check('full:effective_scheduler_contains_the_verified_budget_fix',
                        (destination/'work'/rel).read_bytes()==effective and
                        mount['effective'][rel]==sha256(effective).hexdigest())
                materialized[arm]=dict(args=args,env=env,runtime_worker_hashes=mount['effective'],budget=budget)
        result['materialized']=materialized;result['profile']=profile;result['capacity']=capacity
        check('no_torch_or_GPU_imports',not any(k=='torch' or k.startswith('torch.') for k in sys.modules))
        result['passed']=True
    except BaseException:
        result['traceback']=traceback.format_exc()
        raise
    finally:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        result['checks_total']=len(result['checks']);result['completed_epoch']=time.time()
        a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        print(json.dumps(dict(passed=result['passed'],checks=result['checks_total'],output=str(a.output))))


if __name__=='__main__':main()
