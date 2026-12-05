"""Independent analysis-side gate after original local QC; never schedules work."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _integer(value):
    return type(value) is int and value >= 0


def effective_gate(arm, base_gate, result, strong_result, policy):
    """Return a separate result. Inputs, original gate and delivery never mutate."""
    assert base_gate['arm'] == result['arm'] == arm
    assert result['gate'] == base_gate, 'Delivery must refer to this exact original QC gate'
    assert result['original_archive']['payload_verified'] is True
    assert base_gate['conditions']['complete_local_archive_verified'] is True
    assert base_gate['conditions']['original_SSE_clocks_DAG_and_exit_verified'] is True
    base_conditions = deepcopy(base_gate['conditions'])
    base_pass = base_gate.get('pass_for_next_arm') is True and all(v is True for v in base_conditions.values())
    report = dict(schema='analysis_gate_round10_v1', arm=arm, next_arm=base_gate.get('next_arm'),
        source_commit=policy['source_commit'], source_section=policy['source_section'],
        source_evidence=deepcopy(policy.get('source_evidence')),
        policy_sha256=sha256(json.dumps(policy, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
        original_gate=deepcopy(base_gate), original_conditions=base_conditions,
        original_gate_pass=base_pass, additional_conditions={}, comparisons={},
        applied=arm == 'full-v5', review_required=False,
        original_QC_and_delivery_unchanged=True, no_automatic_GPU_retry=True)
    if arm != 'full-v5':
        report.update(conditions=base_conditions, pass_for_next_arm=base_pass,
                      decision='pass' if base_pass else 'fail')
        return report

    assert policy['applies_to_arm'] == 'full-v5'
    assert strong_result['arm'] == 'strong-gg' and strong_result['gate']['pass_for_next_arm'] is True
    assert result['wire_sha256'] == strong_result['wire_sha256'] == base_gate['wire_sha256']
    assert result['profile'] == strong_result['profile'] and result['profile']['ssd_gib'] == 76
    assert result['requests'] == strong_result['requests'] == 220
    assert result['output_tokens'] == strong_result['output_tokens'] == 120009
    assert policy['latency_operator'] == '<' and policy['ssd_peak_limit_bytes'] == 76 * 1024**3
    assert policy['throughput_integer_inequality'] == 'Full.elapsed_ns * 6 <= Strong.elapsed_ns * 5'
    extra = report['additional_conditions']
    for metric in ('ttft', 'jct'):
        for quantile in ('p50_s', 'p95_s'):
            full = result['metrics'][metric].get(quantile)
            strong = strong_result['metrics'][metric].get(quantile)
            key = 'analysis_' + metric + '_' + quantile + '_strictly_better'
            extra[key] = _number(full) and _number(strong) and full < strong
            report['comparisons'][key] = dict(Full=full, Strong=strong, operator='<', unit='seconds')
    full_elapsed, strong_elapsed = result.get('elapsed_ns'), strong_result.get('elapsed_ns')
    extra['analysis_exact_throughput_at_least20percent'] = (
        _integer(full_elapsed) and _integer(strong_elapsed) and full_elapsed > 0 and strong_elapsed > 0
        and full_elapsed * 6 <= strong_elapsed * 5)
    report['comparisons']['analysis_exact_throughput_at_least20percent'] = dict(
        Full_elapsed_ns=full_elapsed, Strong_elapsed_ns=strong_elapsed,
        inequality='Full.elapsed_ns * 6 <= Strong.elapsed_ns * 5',
        rounded_display_thresholds_not_used=True)
    peak = result.get('SSD_peak_bytes')
    extra['analysis_SSD_peak_at_most76GiB'] = _integer(peak) and peak <= policy['ssd_peak_limit_bytes']
    report['comparisons']['analysis_SSD_peak_at_most76GiB'] = dict(
        observed_bytes=peak, max_bytes=policy['ssd_peak_limit_bytes'], operator='<=')

    deleted = result.get('SSD_deleted_bytes')
    rule = policy['near_zero_deleted_bytes']
    review = False
    if not _integer(deleted):
        near_zero = False
        status = 'invalid_or_missing_deleted_bytes'
    elif deleted == 0:
        near_zero = True
        status = 'exact_zero_satisfies_near_zero'
    elif rule['mode'] == 'zero_sufficient_nonzero_review':
        assert rule['max_deleted_bytes'] is None, 'No numerical nonzero threshold has been authorized'
        near_zero = None
        review = True
        status = 'review_required_nonzero_qualitative_threshold_unresolved'
    elif rule['mode'] == 'explicit_max_bytes':
        assert _integer(rule['max_deleted_bytes']) and rule.get('threshold_source_commit'), 'Explicit byte limit needs its instruction provenance'
        near_zero = deleted <= rule['max_deleted_bytes']
        status = 'compared_to_explicit_analysis_byte_threshold'
    else:
        raise ValueError('Unknown near-zero interpretation')
    extra['analysis_SSD_cleaner_deletion_near_zero'] = near_zero
    report['near_zero_deletion'] = dict(observed_deleted_bytes=deleted, status=status,
        rule=deepcopy(rule), satisfied=near_zero, review_required=review,
        original_over80percent_reduction_is_not_near_zero_equivalence=True,
        bytes_basis='native deleted-file os.stat.st_size sum; not cumulative physical writes')
    report['review_required'] = review
    report['conditions'] = {**base_conditions, **extra}
    hard_failure = not base_pass or any(value is False for value in extra.values())
    report['pass_for_next_arm'] = base_pass and all(value is True for value in extra.values())
    report['decision'] = 'fail' if hard_failure else 'review_required' if review else 'pass'
    report['limits'] = [
        'Original ACK, debt, final-tick, retraction, capacity and performance conditions remain required in full.',
        'The original capacity rule may be stricter than <=76GiB; this layer cannot override an original failure.',
        '162.27 tok/s and 739.57s are rounded display values, never independent numerical gates.',
        'Any positive deletion awaits an explicit analysis-side byte threshold while the qualitative rule is unresolved.',
    ]
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', choices=['strong-gg', 'full-v5', 'naive', 'raw'], required=True)
    p.add_argument('--analysis-dir', type=Path, required=True)
    p.add_argument('--strong-result', type=Path)
    p.add_argument('--policy', type=Path, default=Path(__file__).with_name('ANALYSIS_POLICY_ROUND10.json'))
    a = p.parse_args()
    read = lambda path: json.loads(path.read_text())
    base, result = read(a.analysis_dir/'GATE_RESULT.json'), read(a.analysis_dir/'DELIVERY_RESULT.json')
    strong_path = a.strong_result or Path(__file__).parent/'arms/strong-gg/analysis/DELIVERY_RESULT.json'
    strong = read(strong_path) if a.arm == 'full-v5' else None
    policy = read(a.policy)
    decision = effective_gate(a.arm, base, result, strong, policy)
    decision['input_files'] = {str(path.resolve()): sha256(path.read_bytes()).hexdigest()
        for path in [a.analysis_dir/'GATE_RESULT.json', a.analysis_dir/'DELIVERY_RESULT.json', a.policy]
        + ([strong_path] if a.arm == 'full-v5' else [])}
    target = a.analysis_dir/'ANALYSIS_GATE_RESULT.json'
    pending = target.with_suffix('.json.incoming')
    pending.write_text(json.dumps(decision, ensure_ascii=False, indent=2)+'\n')
    pending.replace(target)
    print(json.dumps(dict(path=str(target), decision=decision['decision'],
                         pass_for_next_arm=decision['pass_for_next_arm'], review_required=decision['review_required'])))
    return 0 if decision['pass_for_next_arm'] else 3 if decision['decision'] == 'review_required' else 2


if __name__ == '__main__':
    raise SystemExit(main())
