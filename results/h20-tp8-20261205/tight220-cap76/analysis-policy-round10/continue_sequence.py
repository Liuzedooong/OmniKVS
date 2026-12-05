"""Own the authorized background sequence, adopting the existing Strong run."""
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
ORDER = ['strong-gg', 'full-v5', 'naive', 'raw']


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
    current = read(ROOT / 'CURRENT_STATUS.json')
    current.update(epoch=time.time(), phase=phase, active_arm=arm,
                   active_224_plan=str(ready) if ready else None,
                   sequence_status=str(HERE / 'SEQUENCE_STATUS.json'),
                   sequence_owner=str(HERE / 'SEQUENCE_PROCESS.json'),
                   scope_question_pending=False, human_cap76_approved=True)
    if ready:
        current['active_run_status'] = str(ready.parent / 'RUN_STATUS.json')
        for file, key in [('BACKGROUND_LAUNCH.json', 'active_224_delivery'),
                          ('REMOTE_PROCESS.json', 'active_224_controller')]:
            current[key] = read(ready.parent / file) if (ready.parent / file).exists() else None
    else:
        current['active_224_delivery'] = None
        current['active_224_controller'] = None
    current.update(extra)
    save(ROOT / 'CURRENT_STATUS.json', current)
    save(HERE / 'CURRENT_STATUS.json', current)
    save(HERE / 'EXPERIMENT_STATE.json', current)


def publish_board(arm, result, gate):
    metric = result['metrics']
    entry = HERE / ('BOARD_' + arm + '_LOCAL_GATE.txt')
    text = (f'\n\n## EXECUTOR | CAP76 {arm}完整本地核验 | CST_NOW\n'
            f"- {result['run']}：220请求/120009输出、同f39d9cce输入、76/48/38GiB；完整原档和payload已本地验证。\n"
            f"- 实测{metric['output_tokens_per_makespan_s']:.6f}tok/s、{metric['makespan_s']:.6f}s；TTFT P95 {metric['ttft']['p95_s']:.6f}s / JCT P95 {metric['jct']['p95_s']:.6f}s。\n"
            f"- retractions={result['retractions']}；cleaner删除{result['SSD_deleted_GB']:.6f}GB；继续gate={gate['pass_for_next_arm']}，逐项条件已发布。\n"
            f'- 轻量表/实际配置：results/h20-tp8-20261205/tight220-cap76/{arm}/；原始失败56与旧0.55不纳入比较。\n'
            '- 未通过则停步，不自动重跑；通过才按已授权顺序推进下一臂。大原档LFS与逐页验收PDF后传。\n')
    entry.write_text(text)
    command('publish_board.py', entry)


def main():
    lock = (HERE / 'SEQUENCE_OWNER.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert read(HERE / 'HUMAN_AUTHORIZATION.json')['approved'] is True
    assert read(HERE / 'CPU_RELEASE_READY.json')['ready'] is True
    save(HERE / 'SEQUENCE_PROCESS.json', dict(pid=os.getpid(), argv=sys.argv, epoch=time.time(),
        role='one authorized sequence owner; one existing run_arm follower per active arm'))
    try:
        for arm in ORDER:
            ready = HERE / 'arms' / arm / 'bound-v01/READY.json'
            if not ready.exists():
                command('prepare_arm.py', '--arm', arm)
            bound = read(ready)
            assert bound['arm'] == arm and bound['plan']['run'] == 'h20-20261205-tight220-cap76-' + arm + '-v01'
            assert bound['uniform_capacity'] == dict(cap=76, high=48, low=38)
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
                update('cap76_' + arm + '_running_or_delivering', arm, ready)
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
                update('cap76_actual_fault_requires_diagnosis', None, None, failed_arm=arm,
                       actual_run_status=state, no_further_GPU_scheduled=True)
                return 3
            gate, result = read(gate_path), read(result_path)
            assert gate['arm'] == result['arm'] == arm and result['run'] == bound['plan']['run']
            assert result['original_archive']['payload_verified'] is True
            analysis_gate_path = gate_path.parent / 'ANALYSIS_GATE_RESULT.json'
            if arm == 'full-v5' and (HERE / 'ANALYSIS_POLICY_ROUND10.json').exists():
                from apply_analysis_gate import effective_gate
                policy_path = HERE / 'ANALYSIS_POLICY_ROUND10.json'
                strong_path = HERE / 'arms/strong-gg/analysis/DELIVERY_RESULT.json'
                gate = effective_gate(arm, gate, result, read(strong_path), read(policy_path))
                gate['input_files'] = {str(path.resolve()): sha256(path.read_bytes()).hexdigest()
                    for path in [gate_path, result_path, policy_path, strong_path]}
                save(analysis_gate_path, gate)
            light = ready.parent.parent / 'LIGHTWEIGHT_PUBLISHED.json'
            needs_publish = True
            if light.exists():
                assert read(light)['archive_sha256'] == result['original_archive']['sha256']
                expected_analysis_sha = sha256(analysis_gate_path.read_bytes()).hexdigest() if analysis_gate_path.exists() else None
                needs_publish = read(light).get('analysis_gate_sha256') != expected_analysis_sha
            if needs_publish:
                update('cap76_' + arm + '_publishing_light', arm, ready)
                command('publish_arm_light.py', '--ready', ready)
            board_receipt = HERE / ('BOARD_' + arm + '_LOCAL_GATE_PUBLISHED.json')
            if not board_receipt.exists():
                publish_board(arm, result, gate)
            if not gate['pass_for_next_arm']:
                update('cap76_stopped_at_actual_gate', None, None, failed_arm=arm,
                       failed_gate=gate, no_further_GPU_scheduled=True)
                return 2
        update('cap76_all_four_complete_local_verified', None, None,
               no_further_GPU_scheduled=True, report_and_original_LFS_pending=True)
        return 0
    except BaseException:
        update('cap76_sequence_fault_requires_diagnosis', None, None,
               traceback=traceback.format_exc(), no_further_GPU_scheduled=True)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
