"""One independent arm, one original archive download, one local QC; no retry."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent


def save(p,v):
    q=p.with_suffix('.incoming');q.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');q.replace(p)


def stages_allow_qc(ready, result):
    """Archive completion alone is not evidence of an executed successful arm."""
    if result.get('phase')!='complete':
        return False
    observed=result.get('remote',{}).get('stages',{})
    if any(stage.get('phase')=='failed' for stage in observed.values()):
        return False
    completed=result.get('completed',{})
    return all(completed.get(step['label'],{}).get('stage',{}).get('phase')=='complete'
        and completed[step['label']]['stage'].get('holder_restored') is True
        and completed[step['label']].get('payload_and_archive_verified') is True
        for step in ready['plan']['steps'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=['raw','strong-gg','full-v5','naive'],required=True)
    parser.add_argument('--ready',type=Path);a=parser.parse_args()
    lock=(HERE/'ONE_ACTIVE_ARM.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    folder=HERE/'arms'/a.arm;ready_path=(a.ready or folder/'bound-v01/READY.json').resolve();ready=json.loads(ready_path.read_text())
    assert ready['arm']==a.arm and ready_path.parent.parent==folder.resolve(),'READY does not belong to the selected arm'
    status=ready_path.parent/'RUN_STATUS.json'
    # Old v01 used arm-level state. Preserve it and consult it only for v01;
    # a distinct immutable v02 must not inherit the old failure terminal.
    prior_status=status
    if not status.exists() and ready_path.parent.name=='bound-v01':
        prior_status=folder/'RUN_STATUS.json'
    if prior_status.exists() and json.loads(prior_status.read_text()).get('phase') in {'complete_local_qc','stopped_at_gate','failed_archived','interrupted_before_requests_archived'}:
        print('Arm is already terminal; no repeated GPU or QC');return
    save(ready_path.parent/'LOCAL_PROCESS.json',dict(pid=os.getpid(),epoch=time.time(),arm=a.arm,ready=str(ready_path)))
    spec=importlib.util.spec_from_file_location('gated224_delivery',HERE/'versioned224.py');delivery=importlib.util.module_from_spec(spec);spec.loader.exec_module(delivery)
    try:
        if not (ready_path.parent/'REMOTE_PROCESS.json').exists():
            save(status,dict(phase='starting',arm=a.arm,epoch=time.time()));delivery.start(ready_path,ready)
        save(status,dict(phase='following_and_archiving',arm=a.arm,epoch=time.time()));delivery.follow(ready_path,ready)
        result=json.loads((ready_path.parent/'DELIVERY_STATUS.json').read_text())
        if not stages_allow_qc(ready,result):
            interrupted=False
            live_path=ready_path.parent/'LIVE_STATUS.json'
            if (ready_path.parent/'USER_STOP_REQUEST.json').exists() and live_path.exists():
                live=json.loads(live_path.read_text())
                interrupted=(live.get('ready') is False and live.get('SSE_started')==live.get('SSE_finished')==0)
            save(status,dict(phase='failed_archived',arm=a.arm,delivery=result,
                stage_outcome='interrupted_before_requests' if interrupted else 'execution_not_successful',
                performance_gate_evaluated=False,epoch=time.time(),automatic_GPU_retry=False));return
        save(status,dict(phase='independent_local_QC',arm=a.arm,epoch=time.time()))
        p=subprocess.run([sys.executable,'-B',str(HERE/'qc_arm.py'),'--ready',str(ready_path)])
        save(status,dict(phase='complete_local_qc' if p.returncode==0 else 'stopped_at_gate',arm=a.arm,
            local_qc_returncode=p.returncode,epoch=time.time(),automatic_GPU_retry=False))
    except BaseException:
        save(status,dict(phase='actual_failure',arm=a.arm,traceback=traceback.format_exc(),epoch=time.time(),automatic_GPU_retry=False));raise


if __name__=='__main__':main()
