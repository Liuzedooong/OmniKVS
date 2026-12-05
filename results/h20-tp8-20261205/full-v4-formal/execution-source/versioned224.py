"""Start or follow one immutable 224 plan, preserving prior failed stages."""
from pathlib import Path
import argparse
import base64
import fcntl
import hashlib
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


def start(ready_path, ready):
    release = json.loads((ROOT / 'SGLANG_HANDOVER_RELEASE.json').read_text())
    assert release['phase'] == 'predecessor_completed_and_locally_verified'
    handoff = json.loads(Path(ready['ownership_handoff_receipt']).read_text())
    assert handoff['node'] == '224' and handoff['ownership_transferred'] is True
    assert handoff['cpu_contract_224_passed'] is True
    assert handoff['skip_GPU_short_by_explicit_user_request'] is True
    published = json.loads((HERE.parent / 'full-v4-upgrade/CANDIDATE_PUBLISHED.json').read_text())
    assert published['source_archive_sha256'] == ready['source_archive_sha256']
    assert published['CPU224_passed'] is True
    plan = ready['plan']
    assert len(plan['steps']) == 1 and plan['steps'][0]['archive_lane'] == 'full-replay'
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
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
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
                    exit_receipt = json.loads(ops.remote('224', '''
from pathlib import Path
import json,time
lane=Path(PAYLOAD['lane']);target=lane/'rank-process-exit.json'
if not target.exists():
 reports={}
 for rank in range(8):
  ready=json.loads((lane/f'rank-{rank}-ready.json').read_text());p=Path('/proc')/str(ready['pid'])/'stat'
  fields=p.read_text().rsplit(') ',1)[1].split() if p.exists() else []
  reports[str(rank)]=dict(pid=ready['pid'],exists=bool(fields),state=fields[0] if fields else None,
   live=bool(fields) and fields[0]!='Z',start_ticks=int(fields[19]) if fields else None)
 target.write_text(json.dumps(dict(epoch=time.time(),ranks=reports,after_holder_restored=True),indent=2)+chr(10))
print(target.read_text())
''', dict(lane=str(Path(plan['output']) / step['archive_lane'])), timeout=45))
                    write(ready_path.parent / 'RANK_EXIT_OBSERVATION.json', exit_receipt)
                    cmd = [sys.executable, str(ROOT / 'collect_receipts.py'), plan['run'],
                           '--node', '224', '--stages', step['label'], '--lanes', step['archive_lane'],
                           '--snapshot', step['archive_snapshot']]
                    with (ready_path.parent / ('delivery-' + step['archive_snapshot'] + '.log')).open('ab') as log:
                        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
                    done[step['label']] = dict(stage=current, payload_and_archive_verified=True)
            complete = len(done) == len(plan['steps'])
            failed = observed['controller'].get('phase') == 'actual_failure'
            phase = 'complete' if complete else 'following'
            if failed:
                phase = ('actual_stage_failure_archived' if set(observed['stages']) <= set(done)
                         else 'archiving_stage_failure')
            status = dict(phase=phase, completed=done, remote=observed, ready=str(ready_path), epoch=time.time())
            write(status_path, status)
            write(HERE / 'NODE224_DELIVERY_STATUS.json', status)
            if complete or phase == 'actual_stage_failure_archived':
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
