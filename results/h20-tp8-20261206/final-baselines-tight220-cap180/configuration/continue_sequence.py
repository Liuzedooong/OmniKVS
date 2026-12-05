"""Run original Naive then Raw; each completes local QC, light and LFS first."""
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ORDER = ['naive','raw']


def read(p):
    return json.loads(Path(p).read_text())


def save(p, value):
    tmp = p.with_suffix(p.suffix + '.incoming')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(p)


def own_process_live(record):
    p = subprocess.run(['ps', '-p', str(record['pid']), '-o', 'command='], capture_output=True, text=True)
    return p.returncode == 0 and str(HERE / 'run_arm.py') in p.stdout and record['arm'] in p.stdout


def command(script, *args):
    subprocess.run([sys.executable, '-u', '-B', str(HERE / script), *map(str, args)], check=True)


def update(phase, arm=None, ready=None, **extra):
    status = dict(epoch=time.time(), phase=phase, sequence_owner_pid=os.getpid(),
                  active_arm=arm, active_ready=str(ready) if ready else None, **extra)
    save(HERE / 'SEQUENCE_STATUS.json', status)
    current = read(HERE / 'CURRENT_STATUS.json')
    current.update(epoch=time.time(), phase=phase, active_arm=arm, sequence_owner_pid=os.getpid(),
                   active_224_plan=str(ready) if ready else None,
                   sequence_status=str(HERE / 'SEQUENCE_STATUS.json'),
                   sequence_owner=str(HERE / 'SEQUENCE_PROCESS.json'),
                   scope_question_pending=False, human_cap180_approved=True)
    if ready:
        current['active_run_status'] = str(ready.parent / 'RUN_STATUS.json')
        for file, key in [('BACKGROUND_LAUNCH.json', 'active_224_delivery'),
                          ('REMOTE_PROCESS.json', 'active_224_controller')]:
            current[key] = read(ready.parent / file) if (ready.parent / file).exists() else None
    else:
        current['active_run_status'] = None
        current['active_224_delivery'] = None
        current['active_224_controller'] = None
    current.update(extra)
    save(ROOT / 'CURRENT_STATUS.json', current)
    save(HERE / 'CURRENT_STATUS.json', current)
    save(HERE / 'EXPERIMENT_STATE.json', current)


def publish_board(arm, result, gate):
    metric = result['metrics']
    entry = HERE / ('BOARD_' + arm + '_LOCAL_GATE.txt')
    text = (f'\n\n## EXECUTOR | CAP180 {arm}完整本地核验 | CST_NOW\n'
            f"- {result['run']}：220请求/120009输出、同f39d9cce输入、180/140/96GiB；完整原档和payload已本地验证。\n"
            f"- 实测{metric['output_tokens_per_makespan_s']:.6f}tok/s、{metric['makespan_s']:.6f}s；TTFT P95 {metric['ttft']['p95_s']:.6f}s / JCT P95 {metric['jct']['p95_s']:.6f}s。\n"
            f"- retractions={result['retractions']}；cleaner删除{result['SSD_deleted_GB']:.6f}GB；测量目标gate={gate['pass_for_next_arm']}，逐项条件已发布。\n"
            f'- 轻量表/实际配置：results/h20-tp8-20261206/final-baselines-tight220-cap180/{arm}/；原始失败56与旧0.55不纳入比较。\n'
            '- Round18：本臂完整LFS发布后直接推进下一原版基线；不在Naive/Raw间等待分析回复；锁定Full-v9和Strong复用。\n')
    entry.write_text(text)
    command('publish_board.py', entry)


def main():
    lock = (HERE / 'SEQUENCE_OWNER.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    from experiment import validated_inputs
    latest,_,_=validated_inputs()
    assert read(HERE / 'REQUEST.json')['root_read_complete_and_accepted'] is True
    assert read(HERE / 'CPU_RELEASE_READY.json')['authorization']==latest
    assert read(HERE / 'CPU_RELEASE_READY.json')['ready'] is True
    save(HERE / 'SEQUENCE_PROCESS.json', dict(pid=os.getpid(), argv=sys.argv, epoch=time.time(),
        role='one authorized sequence owner; one existing run_arm follower per active arm'))
    try:
        for arm in ORDER:
            ready = HERE / 'arms' / arm / 'bound-v01/READY.json'
            if not ready.exists():
                command('prepare_arm.py', '--arm', arm)
            bound = read(ready)
            assert bound['arm'] == arm and bound['plan']['run'] == 'h20-20261206-final-baselines-tight220-cap180-' + arm + '-v01'
            assert bound['uniform_capacity'] == dict(cap=180, high=140, low=96)
            b = ready.parent
            record_path = b / 'BACKGROUND_LAUNCH.json'
            state_path = b / 'RUN_STATUS.json'
            terminal = {'complete_local_qc', 'stopped_at_gate', 'failed_archived',
                        'interrupted_before_requests_archived', 'actual_failure'}
            state = read(state_path) if state_path.exists() else {}
            if state.get('phase') not in terminal:
                if record_path.exists():
                    record = read(record_path)
                    assert own_process_live(record), 'Existing follower is not live; do not auto-retry GPU or duplicate delivery'
                else:
                    assert not (b / 'REMOTE_PROCESS.json').exists(), 'An unowned remote run needs explicit recovery'
                    argv = [sys.executable, '-u', '-B', str(HERE / 'run_arm.py'), '--arm', arm, '--ready', str(ready)]
                    with (b / 'background.log').open('xb') as log:
                        p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log,
                                             stderr=subprocess.STDOUT, start_new_session=True)
                    record = dict(pid=p.pid, argv=argv, arm=arm, ready=str(ready), epoch=time.time())
                    save(record_path, record)
                update('cap180_' + arm + '_running_or_delivering', arm, ready)
                while True:
                    state = read(state_path) if state_path.exists() else {}
                    if state.get('phase') in terminal:
                        break
                    if not own_process_live(record):
                        time.sleep(1)
                        state = read(state_path) if state_path.exists() else {}
                        if state.get('phase') not in terminal:
                            raise RuntimeError('Follower stopped without a terminal result; preserve and request fault diagnosis')
                        break
                    time.sleep(15)
            gate_path = ready.parent.parent / 'analysis/GATE_RESULT.json'
            result_path = ready.parent.parent / 'analysis/DELIVERY_RESULT.json'
            if state.get('phase') not in {'complete_local_qc', 'stopped_at_gate'} or not gate_path.exists() or not result_path.exists():
                update('cap180_actual_fault_requires_diagnosis', None, None, failed_arm=arm,
                       actual_run_status=state, no_further_GPU_scheduled=True)
                return 3
            gate, result = read(gate_path), read(result_path)
            assert gate['arm'] == result['arm'] == arm and result['run'] == bound['plan']['run']
            assert result['original_archive']['payload_verified'] is True
            analysis_gate_path = gate_path.parent / 'ANALYSIS_GATE_RESULT.json'
            light = ready.parent.parent / 'LIGHTWEIGHT_PUBLISHED.json'
            needs_publish = True
            if light.exists():
                assert read(light)['archive_sha256'] == result['original_archive']['sha256']
                expected_analysis_sha = sha256(analysis_gate_path.read_bytes()).hexdigest() if analysis_gate_path.exists() else None
                needs_publish = read(light).get('analysis_gate_sha256') != expected_analysis_sha
            if needs_publish:
                update('cap180_' + arm + '_publishing_light', arm, ready)
                command('publish_arm_light.py', '--ready', ready)
            board_receipt = HERE / ('BOARD_' + arm + '_LOCAL_GATE_PUBLISHED.json')
            if not board_receipt.exists():
                publish_board(arm, result, gate)
            if not (ready.parent.parent/'DATA_PUBLISHED.json').exists():
                update('baseline_'+arm+'_publishing_original_LFS',arm,ready)
                command('publish_arm_archives.py','--ready',ready)
            original=read(ready.parent.parent/'DATA_PUBLISHED.json')
            assert original['complete_original_receipts'] and original['archive_sha256']==result['original_archive']['sha256']
            if not gate['pass_for_next_arm']:
                update('baseline_actual_QC_failure',None,None,failed_arm=arm,failed_gate=gate,no_further_GPU_scheduled=True)
                return 2
            update('baseline_'+arm+'_complete_QC_light_and_LFS',None,None,completed_arm=arm)
        update('all_four_measurements_complete_pending_report',None,None,no_further_GPU_scheduled=True,
               final_report_and_analysis_verdict_pending=True)
        return 0
    except BaseException:
        update('cap180_sequence_fault_requires_diagnosis', None, None,
               traceback=traceback.format_exc(), no_further_GPU_scheduled=True)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
