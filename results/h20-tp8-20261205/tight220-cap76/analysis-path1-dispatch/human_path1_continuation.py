"""Separate route authorization; never changes an experimental QC/gate result."""
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ORDER = ('naive', 'raw')
WIRE = 'f39d9ccec0ac1ad47dd8b6eb06d3af0255d0a5db206820f08fdf3f594ba856bd'
CAPACITY = dict(cap=76, high=48, low=38)
BASELINE_SOURCE = '7e2c8b41c19b305c87629ef4b237e1726360a1d13ac39fd6e9bb34052982f75b'
PERFORMANCE_CONDITIONS = {'throughput_at_least20percent', 'SSD_zero_or_over80percent_less'}


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def completed_qc(base, arm, require_pass):
    folder = base / 'arms' / arm
    gate_path = folder / 'analysis/GATE_RESULT.json'
    result = read(folder / 'analysis/DELIVERY_RESULT.json')
    gate = read(gate_path)
    state = read(folder / 'bound-v01/RUN_STATUS.json')
    assert state['phase'] in {'complete_local_qc', 'stopped_at_gate'}, 'Original local QC is not complete'
    assert gate['arm'] == result['arm'] == arm
    assert result['run'] == 'h20-20261205-tight220-cap76-' + arm + '-v01'
    assert result['gate'] == gate and result['original_archive']['payload_verified'] is True
    assert gate['experiment'] == 'tight220-cap76' and gate['uniform_capacity'] == CAPACITY
    assert gate['wire_sha256'] == result['wire_sha256'] == WIRE
    assert result['requests'] == 220 and result['output_tokens'] == 120009
    assert result['profile']['ssd_gib'] == 76
    if require_pass:
        assert state['phase'] == 'complete_local_qc' and state['local_qc_returncode'] == 0
        assert gate['pass_for_next_arm'] is True and all(v is True for v in gate['conditions'].values())
    else:
        assert arm == 'full-v5' and gate['pass_for_next_arm'] is False
        assert PERFORMANCE_CONDITIONS <= set(gate['conditions'])
        assert all(value is True for name, value in gate['conditions'].items()
                   if name not in PERFORMANCE_CONDITIONS), 'Route selection does not waive original physical/mechanism QC'
    return gate_path, gate


def validate_ready(ready, binding):
    """The continuation changes dispatch permission only, not an arm's workload."""
    arm = ready['arm']
    assert arm in ORDER and ready['attempt'] == 1
    assert ready['human_path1_continuation'] == binding, 'Continuation decision changed since READY was bound'
    assert ready['experiment'] == 'tight220-cap76' and ready['uniform_capacity'] == CAPACITY
    assert ready['workload_sha256'] == WIRE and ready['formal_requests'] == 220
    assert ready['source_archive_sha256'] == BASELINE_SOURCE
    assert ready['source_receipt'] == 'SOURCE_H20_20261205_V09_FULL_V4.json'
    cache = ready['compiler_cache']
    assert cache['protocol'] == 'fresh_cold_per_lane_all_four_arms'
    assert cache['compiler_candidate_reuse'] is False and cache['seed'] is None
    assert ready['plan']['node'] == '224' and ready['one_arm_only'] is True
    assert ready['plan']['run'] == 'h20-20261205-tight220-cap76-' + arm + '-v01'
    assert ready['short_explicitly_waived_by_user'] is True


def authorize(arm, base=HERE, authorization_path=None, ready=None):
    base = Path(base).resolve()
    assert arm in ORDER, 'Path1 permits only the remaining Naive -> Raw arms'
    path = (Path(authorization_path) if authorization_path else base / 'HUMAN_PATH1_CONTINUATION.json').resolve()
    assert path == base / 'HUMAN_PATH1_CONTINUATION.json'
    auth = read(path)
    decision = auth.get('analysis_decision', {})
    assert decision.get('approved') is True and decision.get('path') == 'path1', 'Awaiting latest analysis-side path1 decision'
    assert re.fullmatch(r'[0-9a-f]{40}', decision.get('source_commit') or ''), 'Analysis decision must identify its real source commit'
    assert auth.get('root_activation_confirmed') is True, 'Root has not confirmed the latest analysis route'
    if 'wire_sha256' in auth:
        assert auth['wire_sha256'] == WIRE and auth['uniform_capacity_GiB'] == CAPACITY
    if 'continue_only_arms' in decision:
        assert decision['continue_only_arms'] == list(ORDER)
    if 'original_Full_failed_targets_waived_for_continuation_only' in decision:
        assert set(decision['original_Full_failed_targets_waived_for_continuation_only']) == PERFORMANCE_CONDITIONS
    if decision.get('source_record'):
        assert digest(decision['source_record']) == decision['source_record_sha256']
    # The inherited experiment defines the immutable workload/resources. The
    # latest analysis decision selects only whether to complete its two arms.
    scope = read(base / 'HUMAN_AUTHORIZATION.json')
    assert scope['approved'] is True and scope['wire_sha256'] == WIRE
    assert scope['uniform_capacity_GiB'] == CAPACITY
    release = read(base / 'CPU_RELEASE_READY.json')
    assert release['ready'] is True and release['wire_sha256'] == WIRE
    assert release['uniform_capacity'] == CAPACITY
    full_path, full_gate = completed_qc(base, 'full-v5', require_pass=False)
    _, strong_gate = completed_qc(base, 'strong-gg', require_pass=True)
    assert strong_gate['next_arm'] == 'full-v5'
    prior_path = None
    if arm == 'raw':
        prior_path, prior = completed_qc(base, 'naive', require_pass=True)
        assert prior['next_arm'] == 'raw', 'Raw still requires the actual new Naive QC pass'
    analysis_path = full_path.with_name('ANALYSIS_GATE_RESULT.json')
    for name, expected in auth.get('original_gate_sha256', {}).items():
        assert name in {'GATE_RESULT.json', 'ANALYSIS_GATE_RESULT.json'}
        assert digest(full_path.with_name(name)) == expected, 'Historical Full gate changed after route decision'
    binding = dict(
        schema='independent_path1_dispatch_authorization_v1',
        authorization=str(path), authorization_sha256=digest(path),
        analysis_source_commit=decision['source_commit'],
        root_activation_confirmed=True, arm=arm, order=list(ORDER),
        wire_sha256=WIRE, uniform_capacity=CAPACITY,
        original_Full_gate=str(full_path), original_Full_gate_sha256=digest(full_path),
        original_Full_pass_for_next_arm=full_gate['pass_for_next_arm'],
        original_analysis_gate_sha256=digest(analysis_path) if analysis_path.exists() else None,
        prior_Naive_gate=str(prior_path) if prior_path else None,
        prior_Naive_gate_sha256=digest(prior_path) if prior_path else None,
        authority='Latest analysis route confirmed by root; separate from experimental performance acceptance',
        original_gates_modified=False, automatic_retry=False)
    if ready is not None:
        validate_ready(ready, binding)
    return binding
