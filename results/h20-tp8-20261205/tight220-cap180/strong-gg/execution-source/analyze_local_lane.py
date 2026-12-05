"""Recompute one completed lane only after independent local payload verification."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import importlib
import json
import math
import sys

HERE = Path(__file__).resolve().parent


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_text())


def rows(path):
    if not path.exists():
        return
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def distribution(values, scale=1):
    values = sorted(x / scale for x in values)
    def quantile(q):
        if not values:
            return None
        p = (len(values) - 1) * q
        i, j = math.floor(p), math.ceil(p)
        return values[i] + (values[j] - values[i]) * (p - i)
    return dict(samples=len(values), mean=sum(values) / len(values) if values else None,
                p50=quantile(.5), p95=quantile(.95), maximum=max(values) if values else None,
                sum=sum(values))


def analyze(receipt, run, wire, source):
    verified = load(receipt / 'verified.json')
    assert verified['payload_verified'] is True
    manifest = load(receipt / 'manifest.json')
    for row in manifest['files']:
        path = receipt / row['path']
        assert path.resolve().is_relative_to(receipt.resolve())
        assert path.stat().st_size == row['bytes'] and digest(path) == row['sha256'], row['path']
    assert not (run / 'failure.json').exists()
    sys.path.insert(0, str(source))
    evidence = importlib.import_module('evidence')
    workload = importlib.import_module('workload')
    assert Path(evidence.__file__).resolve() == source / 'evidence.py'
    profile = load(run / 'profile.json')
    declared = workload.validate_replay(wire.read_bytes(), profile)
    outputs, contract = load(run / 'outputs.json'), load(run / 'requests.json')
    assert set(outputs) == set(contract) == {r['id'] for r in declared}
    for row in declared:
        name = row['id']
        saved = contract[name]
        assert saved['input_sha256'] == workload.token_hash(row['input_ids'])
        assert saved['prompt_tokens'] == len(row['input_ids'])
        assert saved['max_new_tokens'] == row['max_new_tokens']
        assert saved['salt'] == row.get('salt', 'osdi122b-replay')
        assert evidence.verified_sse(run / 'sse' / (name + '.sse'), saved, outputs[name]), name
    arrivals = load(run / 'replay-arrivals.json')
    delay_ms = evidence.verify_replay_arrivals(arrivals, declared, outputs)
    ranks = evidence.rank_receipts(run)
    drain = load(run / 'physical-drain.json')
    # Match run.start's integer denominator: float-denominator division can
    # differ by one epoch-time ULP even for the identical integer timestamp.
    assert drain['after'] >= max(r['ended_ns'] for r in outputs.values()) / 10**9
    assert set(map(int, drain['ranks'])) == set(range(8))
    for rank, report in ranks.items():
        row = drain['ranks'][str(rank)]
        assert evidence.drain_ok(row) and row['pid'] == report['pid']
        assert row['time_unix'] >= drain['after']
    from summarize_output_clocks import analyze as output_clock_analysis
    clocks = output_clock_analysis(run, wire)
    cache = {tier: sum(o.get('cache_tokens', {}).get(tier, 0) for o in outputs.values())
             for tier in ['device', 'host', 'storage']}
    queues = [r['meta']['queue_time'] for r in outputs.values() if r['meta'].get('queue_time') is not None]
    retractions = sum(r['meta'].get('num_retractions', 0) for r in outputs.values())
    ssd_peak, ssd_errors = None, []
    for row in rows(run / 'rev18-ssd.jsonl'):
        if row.get('event') == 'rev18_ssd_measure':
            size = row['allocated_bytes']
            ssd_peak = max(ssd_peak or 0, size)
        elif row.get('event') in {'rev18_ssd_breach', 'rev18_ssd_measurement_error'}:
            ssd_errors.append(row)
    assert ssd_peak is not None and ssd_peak <= profile['ssd_gib'] * 2**30 and not ssd_errors
    hbm = {rank: row.get('hbm', {}) for rank, row in drain['ranks'].items()}
    assert all(r['free_bytes'] >= profile['hbm_headroom_mib_per_rank'] * 2**20
               and 0 < r['peak_allocated_bytes'] <= r['peak_reserved_bytes'] <= r['total_bytes']
               for r in hbm.values())
    timing = defaultdict(lambda: defaultdict(list))
    retries, event_counts, lost, control_failures = Counter(), Counter(), [], []
    for path in run.glob('h20-timing-*.jsonl'):
        for row in rows(path):
            event = row.get('event')
            if event == 'h20_control_timing':
                assert row['elapsed_ns'] >= 0, row
                timing[str(row['pid'])][row['stage']].append(row['elapsed_ns'])
                if row.get('failed'):
                    control_failures.append(row)
            elif event == 'h20_storage_retry':
                retries[row['source']] += 1
            elif event == 'h20_timing_summary':
                assert row['write_errors'] == 0
    for name in ['residency.jsonl', 'rev19-scheduler.jsonl', 'prefetch-timing.jsonl', 'host-compression.jsonl']:
        for row in rows(run / name):
            event = row.get('event', '<missing>')
            event_counts[event] += 1
            if event == 'osdi_frontier_debt_lost':
                lost.append(row)
    census = evidence.triton_replay_changes(load(run / 'triton-replay.json'),
        arrivals['start_mono_s'], max(r['ended_mono_ns'] for r in outputs.values()))
    command = load(run / 'command.json')
    result = dict(schema='omnikvs_local_lane_recomputed_v1', run=str(run), receipt=str(receipt),
        wire_sha256=digest(wire), requests=len(outputs), timings=clocks,
        queue_s=distribution(queues), dispatch_lag_ms=distribution(delay_ms), cache_tokens=cache,
        ssd_fraction_of_adopted_cache_tokens=cache['storage'] / sum(cache.values()) if sum(cache.values()) else None,
        retractions=retractions, ssd_peak_bytes=ssd_peak, ssd_errors=ssd_errors,
        hbm_by_rank=hbm, frontier_debt_lost=lost,
        nested_control_timing_ms_by_pid={pid: {stage: distribution(values, 1e6) for stage, values in groups.items()}
                                         for pid, groups in timing.items()},
        storage_retry_sources=dict(retries), mechanism_event_counts=dict(event_counts),
        failed_control_calls=control_failures,
        triton_census=census, profile=profile, actual_command=command,
        all_payloads_rehashed=True, all_requests_SSE_verified=True,
        original_arrival_and_dependency_clocks_verified=True, all_eight_fresh_drains_verified=True,
        health_flags=dict(zero_retractions=retractions == 0, zero_frontier_debt_lost=not lost),
        measurement_limits=[
            'Nested action/native/insert timings overlap; do not add them as critical-path wall time.',
            'The eight ranks progress concurrently; per-rank elapsed sums are not global stalls.',
            'Cache census detects artifact changes, not exact compilation duration; no estimated time subtraction.',
            'Client gaps refer to token-bearing SSE chunks, not individual GPU token emission.',
            'This receipt verifies replay integrity and measurement; Full mechanism/attention diagnosis is separate.'
        ])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--wire', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(*(getattr(args, key).resolve() for key in ['receipt', 'run', 'wire', 'source']))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(requests=result['requests'],cache_tokens=result['cache_tokens'],
                         queue_s=result['queue_s'],health_flags=result['health_flags'],output=str(args.out))))


if __name__ == '__main__':
    main()
