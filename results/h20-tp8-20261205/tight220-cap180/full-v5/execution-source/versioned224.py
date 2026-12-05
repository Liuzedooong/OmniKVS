"""Start or follow one immutable 224 plan, preserving prior failed stages."""
from pathlib import Path
import argparse
import base64
import fcntl
import hashlib
import inspect
import json
import os
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import ops

HERE = Path(__file__).resolve().parent


def write(path, value):
    pending = path.with_suffix(path.suffix + '.incoming')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    pending.replace(path)


def rank_exit_observation(lane, stage_phase, proc_root='/proc'):
    """Archive missing startup evidence honestly; successful ranks stay strict."""
    from pathlib import Path
    import json,time
    lane=Path(lane);target=lane/'rank-process-exit.json'
    if target.exists():
        receipt=json.loads(target.read_text())
    else:
        reports={}
        for rank in range(8):
            path=lane/f'rank-{rank}-ready.json'
            ready=json.loads(path.read_text()) if path.exists() else {}
            pid=ready.get('pid')
            if type(pid) is not int or pid<=0:
                if stage_phase!='failed':
                    raise RuntimeError(f'Completed stage lacks real rank {rank} readiness/PID')
                reports[str(rank)]=dict(pid=None,exists=None,state=None,live=None,start_ticks=None,
                    status='unknown_not_ready',exit_observed=False,
                    reason='ready_record_missing' if not path.exists() else 'ready_pid_missing_or_invalid')
                continue
            p=Path(proc_root)/str(pid)/'stat'
            fields=p.read_text().rsplit(') ',1)[1].split() if p.exists() else []
            live=bool(fields) and fields[0]!='Z'
            reports[str(rank)]=dict(pid=pid,exists=bool(fields),state=fields[0] if fields else None,
                live=live,start_ticks=int(fields[19]) if fields else None,
                status='live' if live else 'exit_observed',exit_observed=not live)
        receipt=dict(epoch=time.time(),ranks=reports,stage_phase=stage_phase,after_holder_restored=True,
            unknown_ranks=[r for r,v in reports.items() if v['pid'] is None],
            all_rank_exit_observed=all(v['exit_observed'] for v in reports.values()))
        if stage_phase=='complete' and not receipt['all_rank_exit_observed']:
            raise RuntimeError('Completed stage still has a live rank process')
        lane.mkdir(parents=True,exist_ok=True)
        target.write_text(json.dumps(receipt,indent=2)+'\n')
    if stage_phase=='complete':
        ranks=receipt['ranks']
        if (set(ranks)!={str(r) for r in range(8)} or any(
                type(v.get('pid')) is not int or v['pid']<=0 or v.get('live') is not False
                for v in ranks.values())):
            raise RuntimeError('Successful archive requires eight real rank exit observations')
    return receipt


def delivery_phase(plan, done, observed):
    """A terminal stage failure outranks the asynchronously updated driver."""
    planned={step['label'] for step in plan['steps']}
    stages=observed.get('stages',{})
    failed=(observed.get('controller',{}).get('phase')=='actual_failure'
            or any(value.get('phase')=='failed' for value in stages.values())
            or any(value.get('stage',{}).get('phase')=='failed' for value in done.values()))
    if failed:
        return ('actual_stage_failure_archived' if set(stages)<=set(done)
                else 'archiving_stage_failure')
    return 'complete' if planned<=set(done) else 'following'


def start(ready_path, ready):
    release = json.loads((HERE / 'CPU_RELEASE_READY.json').read_text())
    sys.path.insert(0,str(HERE))
    from experiment import validated_inputs
    latest,_,_=validated_inputs()
    assert release['ready'] is True and release['authorization']==latest
    assert release['local_Full_CPU_pass'] and release['remote_Full_CPU_pass']
    assert release['local_tight_CPU_pass'] and release['remote_tight_CPU_pass']
    assert release['wire_sha256'] == ready['workload_sha256']
    assert release['source_and_CPU_published_before_GPU']
    assert release['experiment']==ready['experiment']=='tight220-cap180'
    assert release['uniform_capacity']==ready['uniform_capacity']==dict(cap=180,high=140,low=96)
    assert release['candidate_manifest_sha256']==ready['candidate_manifest_sha256']==hashlib.sha256((HERE/'CANDIDATE_MANIFEST.json').read_bytes()).hexdigest()
    assert ready['arm'] in {'raw', 'strong-gg', 'full-v5', 'naive'}
    handoff = json.loads(Path(ready['ownership_handoff_receipt']).read_text())
    assert handoff['node'] == '224' and handoff['ownership_transferred'] is True
    assert handoff['cpu_contract_224_passed'] is True
    assert handoff['skip_GPU_short_by_explicit_user_request'] is True
    if ready['prior_arm_gate'] is not None:
        gate = json.loads(Path(ready['prior_arm_gate']).read_text())
        assert gate['pass_for_next_arm'] is True
        assert gate['wire_sha256'] == ready['workload_sha256']
        assert gate['next_arm'] == ready['arm']
        assert gate['experiment']=='tight220-cap180' and gate['uniform_capacity']==dict(cap=180,high=140,low=96)
    else:
        assert ready['arm']=='strong-gg'
        sys.path.insert(0,str(HERE))
        from prepare_arm import initial_strong_authorization
        assert initial_strong_authorization()==ready['initial_authorization']
    plan = ready['plan']
    assert len(plan['steps']) == 1 and plan['steps'][0]['archive_lane'] == ready['lane']
    assert plan['node'] == '224' and plan['root'] == ops.ROOTS['224']
    files = {}
    for name, expected in ready['files'].items():
        assert Path(name).name == name
        raw = (ready_path.parent / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == expected
        files[name] = dict(sha256=expected, data=base64.b64encode(raw).decode())
    bridge = ROOT.parent / 'omnikvs-h20-20261202/gpu_stage_v3.py'
    result = json.loads(ops.remote('224', '''
from pathlib import Path
import base64,hashlib,json,subprocess,time
r=Path(PAYLOAD['root']);d=Path(PAYLOAD['controller'])
assert d.parent==r/'controllers'
d.mkdir(parents=True,exist_ok=True)
assert hashlib.sha256((r/'gpu_stage_v3.py').read_bytes()).hexdigest()==PAYLOAD['bridge_sha256']
source=json.loads((r/PAYLOAD['source_receipt']).read_text())
assert source['source']==PAYLOAD['source']
assert source['manifest']['archive_sha256']==PAYLOAD['source_sha256']
assert source['files_verified']==len(source['manifest']['files'])
for name,expected in source['manifest']['files'].items():
 assert hashlib.sha256((Path(source['source'])/name).read_bytes()).hexdigest()==expected,name
for name,item in PAYLOAD['files'].items():
 assert Path(name).name==name
 raw=base64.b64decode(item['data']);assert hashlib.sha256(raw).hexdigest()==item['sha256']
 p=d/name
 if p.exists():assert p.read_bytes()==raw,'Deployed controllers are immutable'
 else:p.write_bytes(raw)
plan=json.loads((d/'node224-plan.json').read_text())
assert plan['controllers']==str(d) and plan['source']==source['source']
record=d/'NODE224_PROCESS.json'
if record.exists():
 result=json.loads(record.read_text());p=Path('/proc')/str(result['pid'])/'stat'
 stat=p.read_text().rsplit(') ',1)[1].split() if p.exists() else []
 live=bool(stat) and stat[0]!='Z' and stat[19]==str(result['start_ticks'])
 status=json.loads((d/'NODE224_STATUS.json').read_text()) if (d/'NODE224_STATUS.json').exists() else {}
 assert live or status.get('phase') in {'calibration_complete_awaiting_local_assessment','actual_failure'},status
else:
 with (d/'controller.log').open('xb') as log:
  p=subprocess.Popen([plan['python'],'-B',str(d/'node224_driver.py'),str(d/'node224-plan.json')],
   stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 stat=(Path('/proc')/str(p.pid)/'stat').read_text().rsplit(') ',1)[1].split()
 result=dict(pid=p.pid,start_ticks=stat[19],argv=p.args,epoch=time.time(),node='224',
             source=plan['source'],controller=str(d),files_sha256=PAYLOAD['file_hashes'])
 record.write_text(json.dumps(result,indent=2)+chr(10))
print(json.dumps(result))
''', dict(root=plan['root'], controller=plan['controllers'], files=files,
          file_hashes=ready['files'], source=plan['source'],
          source_receipt=ready['source_receipt'], source_sha256=ready['source_archive_sha256'],
          bridge_sha256=hashlib.sha256(bridge.read_bytes()).hexdigest()), timeout=60))
    write(ready_path.parent / 'REMOTE_PROCESS.json', result)
    write(HERE / 'NODE224_ACTIVE_PLAN.json', dict(ready=str(ready_path), process=result,
          source_archive_sha256=ready['source_archive_sha256'], epoch=time.time()))
    print(json.dumps(result), flush=True)


def follow(ready_path, ready):
    lock = (ROOT / 'follow-node224.lock').open('a+')
    # The previous, already-drained arm may still own its sole archive transfer.
    # Wait for that existing lock; do not spawn a second downloader or fail a
    # newly started GPU arm merely because old payload delivery is finishing.
    write(ready_path.parent / 'WAITING_GLOBAL_DELIVERY_LOCK.json',dict(pid=os.getpid(),epoch=time.time()))
    fcntl.flock(lock, fcntl.LOCK_EX)
    write(ready_path.parent / 'DELIVERY_PROCESS.json', dict(pid=os.getpid(), epoch=time.time(), ready=str(ready_path)))
    plan = ready['plan']
    status_path = ready_path.parent / 'DELIVERY_STATUS.json'
    previous = json.loads(status_path.read_text()) if status_path.exists() else {}
    done = previous.get('completed', {})
    while True:
        try:
            observed = json.loads(ops.remote('224', '''
from pathlib import Path
import json
r=Path(PAYLOAD['root']);d={}
for label in PAYLOAD['labels']:
 p=r/'stages'/label/'stage-status.json'
 if p.exists():d[label]=json.loads(p.read_text())
p=Path(PAYLOAD['controller'])/'NODE224_STATUS.json'
print(json.dumps(dict(stages=d,controller=json.loads(p.read_text()) if p.exists() else {})))
''', dict(root=plan['root'], controller=plan['controllers'],
          labels=[step['label'] for step in plan['steps']]), timeout=45))
            # Publish the observed controller state before a long archive
            # transfer so a completed/restored stage does not appear running.
            observed_status = dict(phase='following', completed=done, remote=observed,
                                   ready=str(ready_path), epoch=time.time())
            write(status_path, observed_status)
            write(HERE / 'NODE224_DELIVERY_STATUS.json', observed_status)
            for step in plan['steps']:
                current = observed['stages'].get(step['label'], {})
                if (step['label'] not in done and current.get('phase') in ('complete', 'failed')
                        and current.get('holder_restored') is True):
                    archiving = dict(observed_status, phase='archiving_completed_stage',
                                     transferring=step['label'], epoch=time.time())
                    write(status_path, archiving)
                    write(HERE / 'NODE224_DELIVERY_STATUS.json', archiving)
                    exit_receipt = json.loads(ops.remote('224', inspect.getsource(rank_exit_observation) + '''
import json
print(json.dumps(rank_exit_observation(PAYLOAD['lane'], PAYLOAD['stage_phase'])))
''', dict(lane=str(Path(plan['output']) / step['archive_lane']),stage_phase=current['phase']), timeout=45))
                    write(ready_path.parent / 'RANK_EXIT_OBSERVATION.json', exit_receipt)
                    cmd = [sys.executable, str(ROOT / 'collect_receipts.py'), plan['run'],
                           '--node', '224', '--stages', step['label'], '--lanes', step['archive_lane'],
                           '--snapshot', step['archive_snapshot']]
                    with (ready_path.parent / ('delivery-' + step['archive_snapshot'] + '.log')).open('ab') as log:
                        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
                    done[step['label']] = dict(stage=current, payload_and_archive_verified=True)
            phase = delivery_phase(plan, done, observed)
            status = dict(phase=phase, completed=done, remote=observed, ready=str(ready_path), epoch=time.time())
            write(status_path, status)
            write(HERE / 'NODE224_DELIVERY_STATUS.json', status)
            if phase in {'complete','actual_stage_failure_archived'}:
                return
        except Exception:
            status = dict(phase='delivery_error_retrying', completed=done,
                          traceback=traceback.format_exc(), ready=str(ready_path), epoch=time.time())
            write(status_path, status)
            write(HERE / 'NODE224_DELIVERY_STATUS.json', status)
        time.sleep(20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['start', 'follow'])
    parser.add_argument('--ready', type=Path, required=True)
    args = parser.parse_args()
    ready_path = args.ready.resolve()
    ready = json.loads(ready_path.read_text())
    assert ready['plan']['node'] == '224'
    globals()[args.action](ready_path, ready)


if __name__ == '__main__':
    main()
