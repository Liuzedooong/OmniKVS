"""Exercise local Full-v6 binding and the conditional continuation; no runtime."""
import ast
from contextlib import redirect_stderr,redirect_stdout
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
from full_v6_timing_report import report


def main():
    checks=[]
    def check(name,value):assert value,name;checks.append(name)
    auth,freeze,profile=experiment.validated_inputs()
    strong=experiment.locked_strong()
    check('Round14 locks complete immutable cap180 Strong and excludes its rerun',
        experiment.ORDER==['full-v6','naive','raw'] and strong['elapsed_ns']==863818672753
        and strong['SSD_deleted_bytes']==144620650496 and strong['gate']['pass_for_next_arm'])
    original_here=prepare_arm.HERE;original_argv=sys.argv
    try:
        with tempfile.TemporaryDirectory(prefix='full_v6_entry_CPU_') as tmp:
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
            bind('full-v6')
            full=json.loads((root/'arms/full-v6/bound-v01/READY.json').read_text())
            job=json.loads((root/'arms/full-v6/bound-v01/arm-job.json').read_text())
            check('Full-v6 binds one isolated v11 run with unchanged wire and budget',
                full['plan']['run']=='h20-20261205-full-v6-tight220-cap180-full-v6-v01'
                and full['source_receipt']=='SOURCE_H20_20261205_V11_FULL_V6.json'
                and full['initial_authorization']['analysis_authority']==auth
                and full['prior_arm_gate'] is None and job['formal_input']['profile']==profile
                and '--triton-cache-seed' not in job['replay_argv'])
            rejected=[]
            for arm,attempt in [('strong-gg',1),('full-v6',1),('full-v6',2),('naive',1)]:
                try:bind(arm,attempt)
                except (AssertionError,SystemExit,FileNotFoundError):rejected.append((arm,attempt))
            check('baseline Strong, duplicate Full, automatic retry and ungated Naive are all rejected',len(rejected)==4)
            analysis=root/'arms/full-v6/analysis';analysis.mkdir()
            gate=dict(pass_for_next_arm=False,next_arm='naive',wire_sha256=experiment.WIRE,
                experiment=experiment.EXPERIMENT,uniform_capacity=experiment.CAPACITY)
            (analysis/'GATE_RESULT.json').write_text(json.dumps(gate))
            try:bind('naive')
            except AssertionError:check('a failed Full-v6 gate cannot continue into Naive',True)
            else:raise AssertionError('failed gate accepted')
            gate['pass_for_next_arm']=True;(analysis/'GATE_RESULT.json').write_text(json.dumps(gate));bind('naive')
            naive=json.loads((root/'arms/naive/bound-v01/READY.json').read_text())
            check('passed synthetic Full gate binds unchanged v09 Naive and distinct paths',
                naive['source_receipt']=='SOURCE_H20_20261205_V09_FULL_V4.json'
                and '/full-v6/' in naive['prior_arm_gate'] and naive['plan']['run'].endswith('naive-v01'))
            analysis=root/'arms/naive/analysis';analysis.mkdir();gate['next_arm']='raw'
            (analysis/'GATE_RESULT.json').write_text(json.dumps(gate));bind('raw')
            raw=json.loads((root/'arms/raw/bound-v01/READY.json').read_text())
            check('Raw follows only the new independent Naive gate with original v09',
                raw['source_receipt']=='SOURCE_H20_20261205_V09_FULL_V4.json' and '/naive/' in raw['prior_arm_gate'])
            actual=dict(ranks={str(r):dict(pid=100+r) for r in range(8)})
            rows=[]
            for rank in range(8):
                common=dict(pid=100+rank,rid='cpu',attempt_id=0,enqueue_epoch=1)
                rows.extend([dict(event='timing_startup',pid=100+rank,policy='late',window=2),
                    dict(common,event='timing_window_skip',position=3,issued=False,backfill=True),
                    dict(common,event='timing_issue',where='candidate'),
                    dict(common,event='timing_candidate_outcome',position=0,noop=True),
                    dict(common,event='timing_noop_rearmed',position=0,previous_epochs=[0,0],current_epochs=[1,0])])
            path=root/'trace.jsonl'
            def observation():path.write_text(''.join(json.dumps(r)+'\n' for r in rows));return report(path,actual)
            check('actual new observation reader accepts matching TP8 window/rearm evidence',observation()['validation_pass'])
            rows[-2]['position']=2
            check('actual observation reader rejects deep candidate and rank mismatch',not observation()['validation_pass'])
    finally:prepare_arm.HERE=original_here;sys.argv=original_argv
    for path in HERE.glob('*.py'):ast.parse(path.read_text(),filename=str(path))
    check('all new local entry/helper files parse',True)
    result=dict(passed=True,checks_total=len(checks),checks=checks,GPU_runs=0,network_calls=0,
        fixture_receipts='temporary synthetic CPU directory removed; never used as operational release evidence',
        files={n:sha256((HERE/n).read_bytes()).hexdigest() for n in ['experiment.py','prepare_arm.py','continue_sequence.py','versioned224.py','qc_arm.py','full_v6_timing_report.py']})
    (HERE/'CPU_ENTRY_CONTRACT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(passed=True,checks=len(checks))))


if __name__=='__main__':main()
