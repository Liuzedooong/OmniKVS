"""One authorized Full-v4 stage, original delivery protocol and local QC."""
from pathlib import Path
import fcntl
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent


def save(name, value):
    target = HERE / name
    pending = target.with_suffix(target.suffix + '.incoming')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    pending.replace(target)


def main():
    lock = (HERE / 'FULL_V4_EXECUTION.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ready_path = HERE / 'bound-v01/READY.json'
    ready = json.loads(ready_path.read_text())
    assert ready['plan']['run'] == 'h20-20261205-full-v4-final220-v01'
    assert len(ready['plan']['steps']) == 1
    assert ready['no_baseline_jobs'] and ready['short_explicitly_waived_by_user']
    handoff = json.loads(Path(ready['ownership_handoff_receipt']).read_text())
    assert handoff['cpu_contract_224_passed'] and handoff['ownership_transferred']
    save('LOCAL_PROCESS.json', dict(pid=os.getpid(), epoch=time.time(), ready=str(ready_path)))
    spec = importlib.util.spec_from_file_location('full_v4_delivery', HERE / 'versioned224.py')
    delivery = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(delivery)
    try:
        if not (ready_path.parent / 'REMOTE_PROCESS.json').exists():
            save('RUN_STATUS.json', dict(phase='starting_single_full_v4', epoch=time.time()))
            delivery.start(ready_path, ready)
        save('RUN_STATUS.json', dict(phase='following_and_archiving', epoch=time.time()))
        delivery.follow(ready_path, ready)
        status = json.loads((ready_path.parent / 'DELIVERY_STATUS.json').read_text())
        if status['phase'] != 'complete':
            save('RUN_STATUS.json', dict(phase='actual_stage_failure_archived', delivery=status,
                                        automatic_GPU_retry=False, epoch=time.time()))
            return
        qc = subprocess.run([sys.executable, '-B', str(HERE / 'qc_full_v4.py'), '--ready', str(ready_path)])
        complete = (HERE / 'analysis/LOCAL_QC.json').exists()
        phase = ('complete_local_qc' if qc.returncode == 0 else
                 'complete_archived_health_qc_failed' if complete else 'local_qc_error')
        summary_rc = None
        mechanism_rc = None
        if complete:
            mechanism_rc = subprocess.run([sys.executable, '-B', str(HERE / 'verify_mechanisms.py')]).returncode
            if mechanism_rc:
                phase = 'complete_archived_health_qc_failed'
            summary_rc = subprocess.run([sys.executable, '-B', str(HERE / 'summarize_results.py')]).returncode
        save('RUN_STATUS.json', dict(phase=phase, local_qc_returncode=qc.returncode,
                                    qc=str(HERE / 'analysis/LOCAL_QC.json'),
                                    summary_returncode=summary_rc, mechanism_returncode=mechanism_rc,
                                    automatic_GPU_retry=False, epoch=time.time()))
    except BaseException:
        save('RUN_STATUS.json', dict(phase='actual_failure', traceback=traceback.format_exc(),
                                    automatic_GPU_retry=False, epoch=time.time()))
        raise


if __name__ == '__main__':
    main()
