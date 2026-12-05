"""Exact Path2 acceptance conditions, separate from all historical cap76 gates."""
import math

CAP_BYTES = 180 * 1024**3
DELETE_LIMIT = 2147483648


def integer(value):
    return type(value) is int and value >= 0


def finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def conditions(arm, original, measured, strong=None):
    assert arm in {'strong-gg', 'full-v8', 'naive', 'raw'}
    result = dict(original)
    peak = measured.get('SSD_peak_bytes')
    deleted = measured.get('SSD_deleted_bytes')
    result['physical_SSD_peak_at_most180GiB'] = integer(peak) and peak <= CAP_BYTES
    if arm in {'strong-gg', 'full-v8'}:
        result['zero_retractions'] = measured.get('retractions') == 0 and integer(measured.get('retractions'))
    if arm == 'strong-gg':
        result['actual_cleaner_deleted_positive'] = integer(deleted) and deleted > 0
    if arm == 'full-v8':
        assert strong is not None and strong['gate']['pass_for_next_arm'] is True
        assert strong['gate']['experiment'] == 'tight220-cap180'
        assert measured['profile'] == strong['profile'] and measured['wire_sha256'] == strong['wire_sha256']
        elapsed, baseline = measured.get('elapsed_ns'), strong.get('elapsed_ns')
        baseline_deleted = strong.get('SSD_deleted_bytes')
        result['throughput_at_least15percent'] = (integer(elapsed) and elapsed > 0
            and integer(baseline) and baseline > 0 and elapsed * 23 <= baseline * 20)
        result['SSD_deleted_at_most2GiB'] = integer(deleted) and deleted <= DELETE_LIMIT
        result['SSD_deletion_reduction_at_least90percent'] = (integer(deleted)
            and integer(baseline_deleted) and baseline_deleted > 0 and deleted * 10 <= baseline_deleted)
        for metric in ('ttft', 'jct'):
            for quantile in ('p50_s', 'p95_s'):
                actual = measured.get('metrics', {}).get(metric, {}).get(quantile)
                reference = strong.get('metrics', {}).get(metric, {}).get(quantile)
                result[metric + '_' + quantile + '_strictly_better'] = (
                    finite(actual) and finite(reference) and actual < reference)
    for name,value in original.items():
        if value is not True:
            result[name]=value
    return result
