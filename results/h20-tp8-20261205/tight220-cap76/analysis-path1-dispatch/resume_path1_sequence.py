"""Complete only Naive -> Raw after the latest analysis route is confirmed."""
import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import continue_sequence as original
from human_path1_continuation import ORDER, authorize

HERE = Path(__file__).resolve().parent
TERMINAL = {'complete_local_qc', 'stopped_at_gate', 'failed_archived',
            'interrupted_before_requests_archived', 'actual_failure'}
read, save = original.read, original.save


def dispatch_action(state, record_exists, owner_live, remote_exists):
    if state.get('phase') in TERMINAL:
        return 'reuse_terminal'
    if record_exists:
        assert owner_live, 'Existing follower is not live; no automatic GPU or download retry'
        return 'adopt'
    assert not remote_exists, 'An unowned remote arm needs explicit recovery'
    return 'start'


def update(phase, arm=None, ready=None, **extra):
    original.update(phase, arm, ready, continuation_path1=True,
        continuation_order=list(ORDER), original_Full_performance_gate_pass=False,
        **extra)


def queue_board(arm, result, gate):
    """Always use the existing coordinator outbox; this script never edits Git."""
    delegation = read(HERE / 'BOARD_PUBLICATION_DELEGATION.json')
    assert delegation['active'] is True
    outbox = HERE / 'coordination-outbox'
    outbox.mkdir(exist_ok=True)
    name = 'BOARD_' + arm + '_LOCAL_GATE'
    metric = result['metrics']
    text = (f'\n\n## EXECUTOR | CAP76 {arm}完整本地核验 | CST_NOW\n'
        f"- {result['run']}：220请求/120009输出、同f39d9cce输入、76/48/38GiB；原档/payload已验证。\n"
        f"- 吞吐{metric['output_tokens_per_makespan_s']:.6f} tok/s，makespan {metric['makespan_s']:.6f}s；"
        f"TTFT P50/P95 {metric['ttft']['p50_s']:.6f}/{metric['ttft']['p95_s']:.6f}s；"
        f"JCT P50/P95 {metric['jct']['p50_s']:.6f}/{metric['jct']['p95_s']:.6f}s。\n"
        f"- retractions={result['retractions']}；cleaner删除st_size合计{result['SSD_deleted_bytes']}B（非物理写入量）；本臂原QC通过={gate['pass_for_next_arm']}。\n"
        '- 按分析侧已确认的路径1补齐Naive→Raw；Full原性能gate仍失败，未重标达标。\n'
        '- 未增加短窗或重跑Strong/Full；下一臂仍要求本臂完整本地原QC通过。\n')
    entry = HERE / (name + '.txt')
    entry.write_text(text)
    (outbox / entry.name).write_text(text)
    save(outbox / (name + '.json'), dict(coordinator=delegation['coordinator'],
        source=str(entry), sha256=sha256(text.encode()).hexdigest(), pending_board_upload=True))
    save(HERE / (name + '_PATH1_QUEUED.json'), dict(outbox=str(outbox / entry.name),
        pending_board_upload=True, epoch=time.time()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--run', action='store_true')
    args = parser.parse_args()
    # Pending/rejected/superseded decisions fail before any READY or process.
    binding = authorize('naive', HERE)
    if args.check_only:
        print(json.dumps(dict(authorized=True, GPU_started=False, binding=binding), ensure_ascii=False))
        return 0
    lock = (HERE / 'SEQUENCE_OWNER.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    prior = HERE / 'path1-dispatch/prior_sequence'
    prior.mkdir(parents=True, exist_ok=True)
    for name in ('SEQUENCE_PROCESS.json', 'SEQUENCE_STATUS.json'):
        if (HERE / name).exists() and not (prior / name).exists():
            (prior / name).write_bytes((HERE / name).read_bytes())
    save(HERE / 'SEQUENCE_PROCESS.json', dict(pid=os.getpid(), argv=sys.argv, epoch=time.time(),
        role='analysis-confirmed path1 owner; remaining Naive -> Raw only',
        analysis_source_commit=binding['analysis_source_commit'], original_Full_gate_pass=False))
    try:
        for arm in ORDER:
            binding = authorize(arm, HERE)
            ready = HERE / 'arms' / arm / 'bound-v01/READY.json'
            if not ready.exists():
                original.command('prepare_arm.py', '--arm', arm,
                                 '--continuation-authorization', binding['authorization'])
            bound = read(ready)
            authorize(arm, HERE, ready=bound)
            b = ready.parent
            record_path = b / 'BACKGROUND_LAUNCH.json'
            state_path = b / 'RUN_STATUS.json'
            state = read(state_path) if state_path.exists() else {}
            record = read(record_path) if record_path.exists() else None
            action = dispatch_action(state, record is not None,
                original.own_process_live(record) if record else False, (b / 'REMOTE_PROCESS.json').exists())
            if action != 'reuse_terminal':
                if action == 'start':
                    argv = [sys.executable, '-u', '-B', str(HERE / 'run_arm.py'), '--arm', arm, '--ready', str(ready)]
                    with (b / 'background.log').open('xb') as log:
                        p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True)
                    record = dict(pid=p.pid, argv=argv, arm=arm, ready=str(ready), epoch=time.time())
                    save(record_path, record)
                update('cap76_' + arm + '_running_or_delivering', arm, ready,
                       analysis_source_commit=binding['analysis_source_commit'])
                while True:
                    state = read(state_path) if state_path.exists() else {}
                    if state.get('phase') in TERMINAL:
                        break
                    if not original.own_process_live(record):
                        time.sleep(1)
                        state = read(state_path) if state_path.exists() else {}
                        if state.get('phase') not in TERMINAL:
                            raise RuntimeError('Follower stopped without a terminal result; preserve it for diagnosis')
                        break
                    time.sleep(15)
            analysis = b.parent / 'analysis'
            if state.get('phase') not in {'complete_local_qc', 'stopped_at_gate'} or not all(
                    (analysis / name).exists() for name in ('GATE_RESULT.json', 'DELIVERY_RESULT.json')):
                update('cap76_actual_fault_requires_diagnosis', failed_arm=arm,
                       actual_run_status=state, no_further_GPU_scheduled=True)
                return 3
            gate, result = read(analysis / 'GATE_RESULT.json'), read(analysis / 'DELIVERY_RESULT.json')
            assert gate['arm'] == result['arm'] == arm and result['run'] == bound['plan']['run']
            assert result['gate'] == gate and result['original_archive']['payload_verified'] is True
            light = b.parent / 'LIGHTWEIGHT_PUBLISHED.json'
            if light.exists():
                assert read(light)['archive_sha256'] == result['original_archive']['sha256']
            else:
                update('cap76_' + arm + '_publishing_light', arm, ready)
                original.command('publish_arm_light.py', '--ready', ready)
            if not (HERE / ('BOARD_' + arm + '_LOCAL_GATE_PATH1_QUEUED.json')).exists():
                queue_board(arm, result, gate)
            if not gate['pass_for_next_arm']:
                update('cap76_stopped_at_actual_gate', failed_arm=arm, failed_gate=gate,
                       no_further_GPU_scheduled=True)
                return 2
        update('cap76_four_arm_measurements_complete_full_targets_not_met',
               no_further_GPU_scheduled=True, report_and_original_LFS_pending=True,
               all_four_measurements_complete=True, all_four_performance_gates_pass=False)
        return 0
    except BaseException:
        update('cap76_sequence_fault_requires_diagnosis', traceback=traceback.format_exc(),
               no_further_GPU_scheduled=True)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
