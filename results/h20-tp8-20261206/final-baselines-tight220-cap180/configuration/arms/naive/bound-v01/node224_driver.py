"""Run the root-owned 224 preflight and Naive pressure calibration, then stop."""
from pathlib import Path
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback

plan_path = Path(sys.argv[1]).resolve()
plan = json.loads(plan_path.read_text())
base = Path(plan['root'])
assert str(base) == '/home/shared/moccl/omnikvs-h20-20261202'
state_path = plan_path.parent / 'NODE224_STATUS.json'


def save(phase, **extra):
    tmp = state_path.with_suffix('.incoming')
    tmp.write_text(json.dumps(dict(phase=phase, node='224', pid=os.getpid(),
                                  epoch=time.time(), **extra), indent=2) + '\n')
    tmp.replace(state_path)


def live(record):
    proc = Path('/proc') / str(record['pid'])
    if not (proc / 'stat').exists():
        return False
    stat = (proc / 'stat').read_text().rsplit(') ', 1)[1].split()
    return stat[0] != 'Z' and stat[19] == str(record['start_ticks'])


def run_stage(step):
    stage = base / 'stages' / step['label']
    stage.mkdir(parents=True, exist_ok=True)
    job = dict(node='224', argv=step['argv'], cwd=plan['source'], timeout_s=step['timeout_s'])
    job_path = stage / 'job.json'
    if job_path.exists():
        assert json.loads(job_path.read_text()) == job
    else:
        job_path.write_text(json.dumps(job, indent=2) + '\n')
    status = stage / 'stage-status.json'
    process_path = stage / 'controller-process.json'
    if not process_path.exists():
        assert not status.exists(), 'Inspect incomplete stage metadata before restarting'
        with (stage / 'controller.log').open('xb') as log:
            child = subprocess.Popen([plan['python'], '-B', str(base / 'gpu_stage_v3.py'), str(job_path)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        stat = (Path('/proc') / str(child.pid) / 'stat').read_text().rsplit(') ', 1)[1].split()
        record = dict(pid=child.pid, start_ticks=stat[19], argv=child.args, epoch=time.time())
        process_path.write_text(json.dumps(record, indent=2) + '\n')
    else:
        record = json.loads(process_path.read_text())
    while True:
        current = json.loads(status.read_text()) if status.exists() else {}
        if current.get('phase') in ('complete', 'failed'):
            assert current['phase'] == 'complete' and current.get('holder_restored') is True, current
            return current
        assert live(record), ('Owned stage disappeared', step['label'], record, current)
        save('running', stage=step['label'], stage_pid=record['pid'])
        time.sleep(10)


try:
    queue = (base / 'v3-node-queue.lock').open('a+')
    fcntl.flock(queue, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finished = {}
    for step in plan['steps']:
        save('starting_stage', stage=step['label'], completed=finished)
        finished[step['label']] = run_stage(step)
        save('stage_complete', stage=step['label'], completed=finished)
    save('calibration_complete_awaiting_local_assessment', completed=finished,
         formal_four_arm_qualification=False, holder_restored=True)
except BaseException:
    save('actual_failure', traceback=traceback.format_exc())
    raise
