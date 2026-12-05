"""Exercise actual single Full-v8 entry and post-measurement stop; no runtime."""
import ast
from contextlib import redirect_stderr,redirect_stdout
from copy import deepcopy
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import experiment
import prepare_arm
from full_v8_timing_report import report


def main():
    checks=[]
    def check(name,value):assert value,name;checks.append(name)
    auth,freeze,profile=experiment.validated_inputs();strong=experiment.locked_strong()
    check('Round16 authorizes only Full-v8 and locks original cap180 Strong',
        experiment.ORDER==['full-v8'] and strong['elapsed_ns']==863818672753
        and strong['SSD_deleted_bytes']==144620650496 and strong['gate']['pass_for_next_arm'])
    original_here=prepare_arm.HERE;original_argv=sys.argv
    try:
        with tempfile.TemporaryDirectory(prefix='full_v8_entry_CPU_') as tmp:
            root=Path(tmp);prepare_arm.HERE=root
            for name in ['node224_driver.py','formal_arm224.py','dev_harness.py','tight_harness.py','tight_capacity.py','HUMAN_AUTHORIZATION.json']:
                shutil.copyfile(HERE/name,root/name)
            candidate=root/'CANDIDATE_MANIFEST.json';candidate.write_text('{}\n')
            release=dict(ready=True,authorization=auth,experiment=experiment.EXPERIMENT,
                uniform_capacity=experiment.CAPACITY,wire_sha256=experiment.WIRE,
                candidate_manifest_sha256=sha256(candidate.read_bytes()).hexdigest(),
                local_Full_CPU_pass=True,remote_Full_CPU_pass=True,local_tight_CPU_pass=True,
                remote_tight_CPU_pass=True,source_and_CPU_published_before_GPU=True,
                synthetic_CPU_fixture_never_operational=True)
            (root/'CPU_RELEASE_READY.json').write_text(json.dumps(release))
            def bind(arm,attempt=1):
                sys.argv=['prepare_arm.py','--arm',arm,'--attempt',str(attempt)]
                with redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):prepare_arm.main()
            bind('full-v8')
            full=json.loads((root/'arms/full-v8/bound-v01/READY.json').read_text())
            job=json.loads((root/'arms/full-v8/bound-v01/arm-job.json').read_text())
            check('actual isolated v13 Full binding keeps wire budget cold cache and authority',
                full['plan']['run']=='h20-20261206-full-v8-tight220-cap180-full-v8-v01'
                and full['source_receipt']=='SOURCE_H20_20261206_V13_FULL_V8.json'
                and full['initial_authorization']['analysis_authority']==auth
                and full['prior_arm_gate'] is None and job['formal_input']['profile']==profile
                and '--triton-cache-seed' not in job['replay_argv'])
            for arm,attempt in [('strong-gg',1),('full-v8',1),('full-v8',2),('naive',1),('raw',1)]:
                try:bind(arm,attempt)
                except (AssertionError,SystemExit,FileNotFoundError):check('actual entry rejects '+arm+' attempt'+str(attempt),True)
                else:raise AssertionError('unauthorized binding accepted')
            actual=dict(ranks={str(r):dict(pid=100+r) for r in range(8)});rows=[]
            for rank in range(8):
                common=dict(pid=100+rank,rid='cpu',attempt_id=0,enqueue_epoch=1)
                rows.extend([dict(event='timing_startup',pid=100+rank,policy='late',window=4,outside_limit=2),
                    dict(common,event='timing_window_boundary',position=4,window=4,reason='nonbackfill'),
                    dict(common,event='timing_issue',where='candidate'),
                    dict(common,event='timing_candidate_outcome',position=3,noop=True,outside=False),
                    dict(common,event='timing_noop_rearmed',position=3,previous_epochs=[0,0],current_epochs=[1,0]),
                    dict(common,event='timing_outside_gpu_fit',position=4,allowed=True,backfill=True,chunked_active=False,gpu_need_tokens=2048,gpu_room_tokens=4096),
                    dict(common,event='timing_issue',where='candidate'),
                    dict(common,event='timing_candidate_outcome',position=4,noop=False,outside=True,outside_owned=2,backfill=True,chunked_active=False,gpu_need_tokens=2048,gpu_room_tokens=4096),
                    dict(common,event='timing_shadow_eligible',position=4,deterministic_output=True,chunked_active=False,remaining_output=100,shadow_steps=512,gpu_need_tokens=2048,gpu_room_tokens=4096),
                    dict(common,event='timing_backfill_admitted',position=4,shadow=True,remaining_output=100,shadow_steps=512),
                    dict(common,event='timing_hard_sweep_set',soft_wait=False,hard_wait=True,window=4)])
            path=root/'trace.jsonl'
            def observation(data):path.write_text(''.join(json.dumps(r)+'\n' for r in data));return report(path,actual)
            measured=observation(rows)
            check('actual observation reader accepts TP8 W4 bounded outside and shadow rows',measured['validation_pass'] and measured['summary']['0']['observed_shadow_admissions']==1)
            bad=deepcopy(rows);bad[-4]['outside_owned']=3
            check('actual reader rejects an outside active count above2',not observation(bad)['validation_pass'])
            bad=deepcopy(rows);bad[-3]['remaining_output']=500
            check('actual reader rejects output longer than0.8shadow',not observation(bad)['validation_pass'])
    finally:prepare_arm.HERE=original_here;sys.argv=original_argv
    seq=ast.parse((HERE/'continue_sequence.py').read_text())
    order=next(n for n in seq.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ORDER' for t in n.targets))
    check('actual sequence has exactly one arm',ast.literal_eval(order.value)==['full-v8'])
    stop=next(n for n in ast.walk(seq) if isinstance(n,ast.If) and ast.unparse(n.test)=="arm == 'full-v8'")
    wrapper=ast.parse('def actual_stop(gate):\n    pass\n').body[0];wrapper.body=[stop]
    updates=[];scope=dict(arm='full-v8',update=lambda *a,**kw:updates.append((a,kw)))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper],type_ignores=[])),str(HERE/'continue_sequence.py'),'exec'),scope)
    for gate,expected in [(False,2),(True,0)]:
        updates.clear();value=scope['actual_stop'](dict(pass_for_next_arm=gate))
        check('actual sequence stops for measurement_gate='+str(gate),value==expected and len(updates)==1
            and updates[0][0][0]=='full_v8_complete_waiting_analysis_decision'
            and updates[0][1]['no_further_GPU_scheduled'] is True
            and updates[0][1]['Naive_Raw_autostart_authorized'] is False)
    for path in HERE.glob('*.py'):ast.parse(path.read_text(),filename=str(path))
    check('all new local entry/helper files parse',True)
    result=dict(passed=True,checks_total=len(checks),checks=checks,GPU_runs=0,network_calls=0,
        fixture_receipts='temporary synthetic CPU directory removed; never operational release evidence',
        files={n:sha256((HERE/n).read_bytes()).hexdigest() for n in ['experiment.py','prepare_arm.py','continue_sequence.py','versioned224.py','qc_arm.py','full_v8_timing_report.py']})
    (HERE/'CPU_ENTRY_CONTRACT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(passed=True,checks=len(checks))))


if __name__=='__main__':main()
