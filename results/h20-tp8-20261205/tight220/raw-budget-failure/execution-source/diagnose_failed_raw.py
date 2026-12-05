"""Report a failed-budget run without weakening or passing original QC."""
import csv
from hashlib import sha256
import importlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def read(p):
    return json.loads(Path(p).read_text())


def digest(path):
    h = sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    b = HERE / 'arms/raw/bound-v03'
    ready = read(b / 'READY.json')
    step = ready['plan']['steps'][0]
    receipt = ROOT / 'receipts' / (ready['plan']['run'] + '--' + step['archive_snapshot'])
    verified = read(receipt / 'verified.json')
    archive = ROOT / 'downloads' / Path(verified['path']).name
    assert verified['payload_verified'] and digest(archive) == verified['sha256']
    manifest = read(receipt / 'manifest.json')
    for row in manifest['files']:
        p = receipt / row['path']
        assert p.resolve().is_relative_to(receipt.resolve())
        assert p.stat().st_size == row['bytes'] and digest(p) == row['sha256']
    lane = receipt / 'runs' / ready['plan']['run'] / ready['lane']
    assert not (lane / 'failure.json').exists()
    source = Path(ready['source_local_directory'])
    sys.path.insert(0, str(source))
    evidence = importlib.import_module('evidence')
    workload = importlib.import_module('workload')
    profile, outputs = read(lane / 'profile.json'), read(lane / 'outputs.json')
    requests = read(lane / 'requests.json')
    wire = Path(ready['workload_local'])
    assert digest(wire) == ready['workload_sha256']
    declared = workload.validate_replay(wire.read_bytes(), profile)
    assert set(outputs) == set(requests) == {r['id'] for r in declared}
    for row in declared:
        name = row['id']
        saved = requests[name]
        assert saved['input_sha256'] == workload.token_hash(row['input_ids'])
        assert saved['prompt_tokens'] == len(row['input_ids'])
        assert saved['max_new_tokens'] == row['max_new_tokens']
        assert saved['salt'] == row.get('salt', 'osdi122b-replay')
        assert evidence.verified_sse(lane / 'sse' / (name + '.sse'), saved, outputs[name])
    evidence.verify_replay_arrivals(read(lane / 'replay-arrivals.json'), declared, outputs)
    ranks = evidence.rank_receipts(lane)
    drain = read(lane / 'physical-drain.json')
    assert drain['after'] >= max(r['ended_ns'] for r in outputs.values()) / 10**9
    assert set(map(int, drain['ranks'])) == set(range(8))
    for rank, report in ranks.items():
        row = drain['ranks'][str(rank)]
        assert evidence.drain_ok(row) and row['pid'] == report['pid']
        assert row['time_unix'] >= drain['after']
    exits = read(lane / 'rank-process-exit.json')
    assert exits['all_rank_exit_observed'] and not exits['unknown_ranks']
    assert all(v['live'] is False and v['exit_observed'] for v in exits['ranks'].values())
    stage = read(receipt / 'stages' / step['label'] / 'stage-status.json')
    assert stage['phase'] == 'complete' and stage['returncode'] == 0 and stage['holder_restored']
    from summarize_output_clocks import analyze
    timing = analyze(lane, wire)
    assert timing['requests'] == 220 and timing['output_tokens'] == 120009
    out = HERE / 'arms/raw/failure-analysis'
    out.mkdir(exist_ok=True)
    ret_known = all('num_retractions' in r['meta'] for r in outputs.values())
    retractions = sum(r['meta']['num_retractions'] for r in outputs.values()) if ret_known else None
    result = dict(schema='failed_physical_budget_raw_timing_diagnostic_v1', epoch=time.time(),
        run=ready['plan']['run'], arm='raw', node='224',
        formal_budget_pass=False, pass_for_next_arm=False, accepted_formal_comparison=False,
        diagnosis='Actual SSD capacity failure. Original QC remains failed; these are diagnostic timings only.',
        original_QC_failure_log=str(b / 'background.log'), wire_sha256=ready['workload_sha256'],
        original_archive=verified, requests=220, output_tokens=120009, retractions=retractions,
        timings=timing, all_original_payloads_verified=True,
        all_SSE_input_and_output_lengths_verified=True, original_clocks_and_DAG_verified=True,
        all_eight_exit_observations_verified=True, fresh_physical_drain_verified=True,
        stage=stage, actual_command=read(lane / 'command.json'),
        actual_configuration=dict(profile=profile, ready=read(lane / 'ready.json'),
            host_context=read(receipt / 'runs' / ready['plan']['run'] / 'ACTUAL_HOST_CONTEXT.json'),
            capacity=read(lane / 'TIGHT220_CAPACITY.json'),
            prices=read(lane / 'prices.json') if (lane / 'prices.json').exists() else None,
            prices_collection='recorded' if (lane / 'prices.json').exists() else 'not collected for this arm'),
        limits=['Raw exceeded the common physical SSD budget and cannot be promoted to an admissible baseline.',
                'No Strong-GG, Full-v5 or Naive inference is implied by this diagnostic.',
                'Physical capacity failure is not excused by complete outputs or zero retractions.'])
    (out / 'RAW_MEASUREMENT_DIAGNOSTIC.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    rows = [dict(method='raw', formal_budget_pass=False, accepted_formal_comparison=False,
        requests=220, output_tokens=120009, throughput_tok_s=timing['output_tokens_per_makespan_s'],
        makespan_s=timing['makespan_s'], ttft_p50_s=timing['ttft']['p50_s'],
        ttft_p95_s=timing['ttft']['p95_s'], jct_p50_s=timing['jct']['p50_s'],
        jct_p95_s=timing['jct']['p95_s'], retractions=retractions)]
    per = []
    for rid, row in timing['per_request'].items():
        o = outputs[rid]
        meta, cache = o['meta'], o.get('cache_tokens', {})
        per.append(dict(method='raw', formal_budget_pass=False, rid=rid,
            **{k: v for k, v in row.items() if k != 'chunk_gaps'},
            prompt_tokens=meta.get('prompt_tokens'), output_tokens=len(o['tokens']),
            queue_s=meta.get('queue_time'), retractions=meta.get('num_retractions'),
            cache_device_tokens=cache.get('device'), cache_host_tokens=cache.get('host'),
            cache_SSD_tokens=cache.get('storage'), SSE_sha256=o['sse_sha256']))
    branches = [dict(method='raw', formal_budget_pass=False, rid=rid,
        **{k: v for k, v in row.items() if k != 'dependencies'}) for rid, row in timing['joins'].items()]
    for name, values in [('summary_metrics.csv', rows), ('per_request_metrics.csv', per),
                         ('branch_join_metrics.csv', branches)]:
        with (out / name).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in values for k in row)))
            writer.writeheader()
            writer.writerows(values)
    print(json.dumps(rows[0], ensure_ascii=False))


if __name__ == '__main__':
    main()
