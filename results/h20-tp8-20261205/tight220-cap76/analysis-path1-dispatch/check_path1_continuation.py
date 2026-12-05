"""Six local CPU contracts for dispatch only; no GPU, remote call or full QC."""
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile

import human_path1_continuation as route
import prepare_arm
import resume_path1_sequence as sequence

HERE = Path(__file__).resolve().parent


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def rejected(function):
    try:
        function()
    except (AssertionError, FileNotFoundError):
        return True
    return False


def main():
    checks = []
    def check(name, value):
        checks.append(dict(name=name, passed=bool(value)))
        assert value, name
    read = route.read
    old_gate = HERE / 'arms/full-v5/analysis/GATE_RESULT.json'
    old_analysis = old_gate.with_name('ANALYSIS_GATE_RESULT.json')
    preserved = {str(p): route.digest(p) for p in [old_gate, old_analysis, HERE / 'qc_arm.py',
        HERE / 'run_arm.py', HERE / 'CANDIDATE_MANIFEST.json', HERE / 'CPU_RELEASE_READY.json']}
    with tempfile.TemporaryDirectory(prefix='cap76-path1-cpu-') as temp:
        root = Path(temp)
        base = root / 'full-v5-tight220-cap76'
        base.mkdir()
        for name in ['HUMAN_AUTHORIZATION.json', 'CPU_RELEASE_READY.json', 'CANDIDATE_MANIFEST.json',
                     'node224_driver.py', 'formal_arm224.py', 'dev_harness.py', 'tight_harness.py', 'tight_capacity.py']:
            shutil.copyfile(HERE / name, base / name)
        for arm in ['strong-gg', 'full-v5']:
            for name in ['analysis/GATE_RESULT.json', 'analysis/DELIVERY_RESULT.json', 'bound-v01/RUN_STATUS.json']:
                target = base / 'arms' / arm / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(HERE / 'arms' / arm / name, target)
        shutil.copyfile(old_analysis, base / 'arms/full-v5/analysis/ANALYSIS_GATE_RESULT.json')
        for name in ['source-h20-v09-full-v4', 'inputs-v10-tight220-cap76-20261205', 'full-v4-formal']:
            (root / name).symlink_to(HERE.parent / name, target_is_directory=True)
        shutil.copyfile(HERE.parent / 'SOURCE_V09_FULL_V4_MANIFEST.json', root / 'SOURCE_V09_FULL_V4_MANIFEST.json')
        path = base / 'HUMAN_PATH1_CONTINUATION.json'
        approved = dict(schema='CPU_fixture_only_not_authority',
            analysis_decision=dict(approved=True, path='path1', source_commit='0' * 40),
            root_activation_confirmed=True)
        variants = [dict(approved, analysis_decision=dict(approved=False, path='pending_analysis_reply', source_commit=None)),
            dict(approved, root_activation_confirmed=False),
            dict(approved, analysis_decision=dict(approved=True, path='path2', source_commit='0' * 40)),
            dict(approved, analysis_decision=dict(approved=True, path='path1', source_commit=None))]
        outcomes = []
        for value in variants:
            write(path, value)
            outcomes.append(rejected(lambda: route.authorize('naive', base)))
        check('pending_rejected_other_route_unconfirmed_or_unbound_decisions_cannot_dispatch', all(outcomes))

        write(path, approved)
        binding = route.authorize('naive', base)
        check('path1_authorizes_only_remaining_arms_and_preserves_actual_failed_Full_gate',
            binding['original_Full_pass_for_next_arm'] is False and not binding['original_gates_modified']
            and binding['original_Full_gate_sha256'] == route.digest(old_gate)
            and route.ORDER == ('naive', 'raw')
            and all(rejected(lambda arm=arm: route.authorize(arm, base)) for arm in ['strong-gg', 'full-v5']))

        source_gate = read(base / 'arms/full-v5/analysis/GATE_RESULT.json')
        changed = deepcopy(source_gate)
        changed['conditions']['physical_SSD_budget_healthy'] = False
        bad_result = read(base / 'arms/full-v5/analysis/DELIVERY_RESULT.json')
        good_result = deepcopy(bad_result)
        bad_result['gate'] = changed
        write(base / 'arms/full-v5/analysis/GATE_RESULT.json', changed)
        write(base / 'arms/full-v5/analysis/DELIVERY_RESULT.json', bad_result)
        health_rejected = rejected(lambda: route.authorize('naive', base))
        write(base / 'arms/full-v5/analysis/GATE_RESULT.json', source_gate)
        write(base / 'arms/full-v5/analysis/DELIVERY_RESULT.json', good_result)
        check('route_exception_does_not_waive_original_physical_or_mechanism_QC', health_rejected)

        previous_here, previous_root, previous_argv = prepare_arm.HERE, prepare_arm.ROOT, sys.argv
        prepare_arm.HERE, prepare_arm.ROOT = base, root
        try:
            # Exercise the actual arm materializer, including source SHA,
            # cold-cache argv and original job/profile construction.
            sys.argv = ['prepare_arm.py', '--arm', 'naive', '--continuation-authorization', str(path)]
            with redirect_stdout(io.StringIO()):
                prepare_arm.main()
        finally:
            prepare_arm.HERE, prepare_arm.ROOT, sys.argv = previous_here, previous_root, previous_argv
        ready = read(base / 'arms/naive/bound-v01/READY.json')
        bound = route.authorize('naive', base, ready=ready)
        job = read(base / 'arms/naive/bound-v01/arm-job.json')
        changes = []
        for key, value in [('workload_sha256', 'wrong'), ('source_archive_sha256', 'wrong'),
                           ('uniform_capacity', dict(cap=96, high=48, low=38))]:
            wrong = deepcopy(ready)
            wrong[key] = value
            changes.append(rejected(lambda: route.validate_ready(wrong, bound)))
        wrong = deepcopy(ready); wrong['compiler_cache']['compiler_candidate_reuse'] = True
        changes.append(rejected(lambda: route.validate_ready(wrong, bound)))
        write(path, variants[0])
        changes.append(rejected(lambda: route.authorize('naive', base, ready=ready)))
        write(path, approved)
        check('actual_prepare_keeps_wire_cap76_baseline_source_cold_cache_and_rechecks_latest_decision',
            all(changes) and job['formal_input']['profile']['ssd_gib'] == 76
            and job['uniform_SSD_GiB'] == route.CAPACITY
            and job['formal_input']['requests'] == 220
            and not any(str(a).startswith(('--triton-cache-seed', '--triton-cache-policy')) for a in job['replay_argv'])
            and ready['prior_arm_gate'] == str(base / 'arms/full-v5/analysis/GATE_RESULT.json')
            and all(route.digest(base / 'arms/naive/bound-v01' / n) == route.digest(HERE / n)
                    for n in ['node224_driver.py', 'formal_arm224.py', 'dev_harness.py', 'tight_harness.py', 'tight_capacity.py']))

        raw_requires_naive = rejected(lambda: route.authorize('raw', base))
        naive = deepcopy(read(base / 'arms/strong-gg/analysis/DELIVERY_RESULT.json'))
        naive.update(arm='naive', run='h20-20261205-tight220-cap76-naive-v01')
        naive['gate'].update(arm='naive', next_arm='raw')
        write(base / 'arms/naive/analysis/GATE_RESULT.json', naive['gate'])
        write(base / 'arms/naive/analysis/DELIVERY_RESULT.json', naive)
        write(base / 'arms/naive/bound-v01/RUN_STATUS.json', dict(phase='complete_local_qc', local_qc_returncode=0))
        raw_allowed = route.authorize('raw', base)['prior_Naive_gate'] is not None
        write(base / 'arms/naive/bound-v01/RUN_STATUS.json', dict(phase='failed_archived', local_qc_returncode=1))
        check('Raw_requires_completed_verified_Naive_QC_and_never_uses_Full_as_a_pass',
            raw_requires_naive and raw_allowed and rejected(lambda: route.authorize('raw', base)))

        import ast
        original_source = ast.parse((HERE / 'path1-dispatch/original/versioned224.py').read_text())
        current_source = ast.parse((HERE / 'versioned224.py').read_text())
        functions = lambda tree: {n.name: ast.dump(n, include_attributes=False) for n in tree.body if isinstance(n, ast.FunctionDef)}
        old, new = functions(original_source), functions(current_source)
        check('existing_owner_is_adopted_terminal_never_restarted_original_follow_QC_and_guards_unchanged',
            sequence.dispatch_action({}, True, True, True) == 'adopt'
            and sequence.dispatch_action(dict(phase='stopped_at_gate'), True, False, True) == 'reuse_terminal'
            and rejected(lambda: sequence.dispatch_action({}, True, False, True))
            and rejected(lambda: sequence.dispatch_action({}, False, False, True))
            and all(old[name] == new[name] for name in ['rank_exit_observation', 'delivery_phase', 'follow'])
            and all(route.digest(Path(p)) == h for p, h in preserved.items()))

    result = dict(schema='path1_dispatch_CPU_v1', passed=all(c['passed'] for c in checks),
        checks_total=len(checks), checks=checks, original_evidence_sha256=preserved,
        GPU_runs=0, remote_calls=0, full_QC_runs=0, actual_READY_created=False,
        fixture_authorizations_not_real_decisions=True,
        module_sha256={name: route.digest(HERE / name) for name in [
            'human_path1_continuation.py', 'prepare_arm.py', 'versioned224.py', 'resume_path1_sequence.py',
            'check_path1_continuation.py']})
    write(HERE / 'CPU_PATH1_CONTINUATION.json', result)
    print(json.dumps(dict(passed=result['passed'], checks=result['checks_total'])))


if __name__ == '__main__':
    main()
