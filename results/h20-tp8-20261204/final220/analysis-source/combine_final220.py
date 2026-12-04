"""Combine four complete local224 results; never substitute development rows."""
from functools import reduce
from bisect import bisect_right
from hashlib import sha256
from pathlib import Path
import csv
import json
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'outputs/omnikvs-h20-final220-20261204'
ARMS = ['raw', 'naive', 'strong-gg', 'full']


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    state = read(HERE / 'node224-final220-v01/LOCAL_ANALYSIS_STATUS.json')
    assert state['phase'] == 'all_three_complete_local_analyses_ready_for_crossarm_review'
    freeze = read(HERE / 'PRESSURE_FREEZE_220_SCALE055_USER_ACCEPTED.json')
    wire_path = Path(freeze['local_wire'])
    assert sha256(wire_path.read_bytes()).hexdigest() == freeze['wire_sha256']
    wire = [{k: v for k, v in row.items() if k != 'input_ids'} for row in read(wire_path)]
    order = {row['id']: i for i, row in enumerate(wire)}
    by_id = {row['id']: row for row in wire}
    selection = read(HERE / 'inputs-v03/capacity220-plan.json')['suggested_plan']
    roles = {f'session-{i}': row['role'] for i, row in enumerate(selection)}
    ancestors = {}
    for row in wire:
        parents = {dep['id'] for dep in row['after']}
        ancestors[row['id']] = parents | set().union(*(ancestors[p] for p in parents))
    paths = dict(naive=HERE / 'analysis-v06/naive-calibration.json',
        **{arm: HERE / 'analysis-final220-v01' / (arm + '-replay.json') for arm in ['full', 'strong-gg', 'raw']})
    results, per_request, branch_rows, configs, inclusion, completion, liveness = {}, [], [], {}, {}, {}, {}
    contracts_reference = None
    OUT.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        data = read(paths[arm])
        assert data['requests'] == 220 and data['wire_sha256'] == freeze['wire_sha256']
        assert data['all_payloads_rehashed'] and data['all_requests_SSE_verified']
        assert data['original_arrival_and_dependency_clocks_verified'] and data['all_eight_fresh_drains_verified']
        assert data['profile'] == freeze['profile'] and data['retractions'] == 0 and not data['frontier_debt_lost']
        run = Path(data['run']); receipt = Path(data['receipt'])
        contract, outputs = read(run / 'requests.json'), read(run / 'outputs.json')
        assert set(contract) == set(outputs) == set(by_id)
        if contracts_reference is None:
            contracts_reference = contract
        assert contract == contracts_reference, 'Cross-arm payload/length/salt contract differs'
        assert data['timings']['output_tokens'] == 120009
        t0 = min(row['start_mono_ns'] for row in outputs.values())
        completion[arm] = sorted((row['ended_mono_ns'] - t0) / 1e9 for row in outputs.values())
        cache_requests = {tier: 0 for tier in ['device', 'host', 'storage']}
        for name, actual in outputs.items():
            observed = data['timings']['per_request'][name]
            cached = actual.get('cache_tokens', {})
            for tier in cache_requests:
                cache_requests[tier] += int(cached.get(tier, 0) > 0)
            per_request.append(dict(arm=arm, id=name, rid=contract[name]['rid'],
                role=roles[by_id[name]['segment']], prompt_tokens=contract[name]['prompt_tokens'],
                output_tokens=len(actual['tokens']), ttft_s=observed['ttft_s'], jct_s=observed['jct_s'],
                queue_s=actual['meta'].get('queue_time'), device_tokens=cached.get('device', 0),
                host_tokens=cached.get('host', 0), ssd_tokens=cached.get('storage', 0),
                start_from_first_request_s=(actual['start_mono_ns'] - t0) / 1e9,
                end_from_first_request_s=(actual['ended_mono_ns'] - t0) / 1e9,
                max_token_bearing_client_chunk_gap_s=observed['chunk_gaps']['max_s']))
        for row in wire:
            if not row['join']:
                continue
            parents = [dep['id'] for dep in row['after']]
            common = reduce(set.intersection, [ancestors[p] | {p} for p in parents]) if parents else set()
            ancestor = max(common, key=order.get) if common else None
            if ancestor:
                start = outputs[ancestor]['start_mono_ns']
                definition = 'Latest common request ancestor start to join DONE'
            else:
                start = min(outputs[r['id']]['start_mono_ns'] for r in wire if r['segment'] == row['segment'])
                definition = 'Earliest request in the closed fork window to join DONE; no common request ancestor in selected window'
            branch_rows.append(dict(arm=arm, segment=row['segment'], join_id=row['id'],
                common_ancestor_id=ancestor, span_s=(outputs[row['id']]['ended_mono_ns'] - start) / 1e9,
                join_ttft_s=data['timings']['per_request'][row['id']]['ttft_s'],
                join_jct_s=data['timings']['per_request'][row['id']]['jct_s'], definition=definition))
        intervals = []
        for segment, role in roles.items():
            if role != 'fork':
                continue
            events = sorted((stamp, delta) for row in wire if row['segment'] == segment
                            for stamp, delta in [(outputs[row['id']]['start_mono_ns'], 1),
                                                 (outputs[row['id']]['ended_mono_ns'], -1)])
            active, previous = 0, None
            for stamp, delta in events:
                if active >= 2 and previous is not None and stamp > previous:
                    intervals.append((previous, stamp))
                active += delta
                previous = stamp
        merged = []
        for start, end in sorted(intervals):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        starts = [start for start, _ in merged]
        witnessed = {}
        for row in wire:
            if roles[row['segment']] == 'fork':
                continue
            count = packets = 0
            for line in (run / 'sse-clocks' / (row['id'] + '.jsonl')).read_text().splitlines():
                clock = json.loads(line)
                index = bisect_right(starts, clock['received_mono_ns']) - 1
                if clock.get('new_tokens', 0) > 0 and index >= 0 and clock['received_mono_ns'] < merged[index][1]:
                    count += clock['new_tokens']; packets += 1
            if count:
                witnessed[row['id']] = dict(new_tokens_received=count, token_bearing_packets=packets)
        liveness[arm] = dict(ordinary_requests_with_progress=len(witnessed), requests=witnessed,
            tokens_received=sum(row['new_tokens_received'] for row in witnessed.values()),
            intervals_from_first_request_s=[[(start-t0)/1e9, (end-t0)/1e9] for start, end in merged],
            definition='Ordinary nonfork requests receive new-token SSE packets while at least two requests of the same fork window are in flight. In-flight includes queueing; not proof of concurrent GPU kernels.')
        timings = {k: v for k, v in data['timings'].items() if k not in {'per_request', 'joins'}}
        results[arm] = dict(timings=timings, queue_s=data['queue_s'], cache_tokens=data['cache_tokens'],
            cache_requests=cache_requests, ssd_fraction=data['ssd_fraction_of_adopted_cache_tokens'],
            retractions=data['retractions'], ssd_peak_bytes=data['ssd_peak_bytes'],
            hbm_by_rank=data['hbm_by_rank'], frontier_debt_lost=data['frontier_debt_lost'],
            triton_census=data['triton_census'], nested_control_timing_ms_by_pid=data['nested_control_timing_ms_by_pid'],
            mechanism_event_counts=data['mechanism_event_counts'], failed_control_calls=data['failed_control_calls'],
            archive_sha256=read(receipt / 'verified.json')['sha256'], analysis=str(paths[arm]),
            analysis_sha256=sha256(paths[arm].read_bytes()).hexdigest(), run=str(run),
            reused_completed_Naive=(arm == 'naive'))
        configs[arm] = dict(node='224', profile=data['profile'], actual_command=data['actual_command'],
            source_release='v03 baseline byte-identical' if arm == 'naive' else 'v06',
            compiler_census=data['triton_census'], archive_sha256=results[arm]['archive_sha256'])
        inclusion[receipt.name] = dict(final_comparison=True, arm=arm, node='224',
            wire_sha256=freeze['wire_sha256'], analysis_sha256=results[arm]['analysis_sha256'],
            scientific_scope='Single fixed220 causal replay; no model quality or multi-load/16GPU claim')
    base, final = read(HERE / 'SOURCE_V03_MANIFEST.json')['files'], read(HERE / 'SOURCE_V06_MANIFEST.json')['files']
    assert set(base) == set(final)
    changed = {name: dict(before=base[name], after=final[name]) for name in base if base[name] != final[name]}
    assert all(name.startswith(('runtime/arms/full/', 'runtime/arms/strong-gg/')) for name in changed)
    scope = dict(changed_files=changed, raw_naive_and_shared_files_unchanged=True,
        same_framework_backend_model_and_physical_profile=True, same_frozen_input_contract=True,
        same_output_token_budgets=True, all_formal_measurements_on224=True,
        compression_internal_buffer_layouts_and_scheduling_intentionally_differ=True,
        no_equal_generated_token_value_requirement='Graph batch and cache quantization can change values; same counts do not prove quality.',
        no_compilation_time_subtraction=True,
        compiler_candidate_coverage_is_observed_not_assumed_equal=True,
        runtime_first_use_costs_included=True,
        triton_added_and_rewritten_files={a:{k:len(results[a]['triton_census']['through_response_census'][k]) for k in ['added','rewritten']} for a in ARMS},
        no_pure_algorithmic_latency_attribution_without_paired_cache_state_control=True,
        runs_per_arm=1, inferential_significance_not_established=True)
    write(OUT / 'four-arm.json', dict(status='all_four_original_local_arms_verified', epoch=time.time(),
        node='224', arms=results, freeze=freeze, fairness_and_limits=scope))
    software_path = HERE / 'receipts/h20-20261204-v03--preflight-v03/runs/h20-20261204-v03/preflight/container-preflight.json'
    write(OUT / 'actual_configurations_full.json', dict(model='Qwen3.5-122B-A10B', arms=configs,
        frozen_input=freeze, fairness_and_limits=scope,
        actual_isolated_service_software_receipt=read(software_path),
        software_receipt_scope='Actual224 v03 GPU preflight; runtime/backend unchanged throughv06, CPU-private source changes sealed separately; not a claim of a new preflight.',
        node224_hardware_snapshot=read(HERE / 'machine-state-v06/node224-current-safe.json'),
        node224_block_devices=read(HERE / 'machine-state-v06/node224-block-devices.json')))
    write(OUT / 'request_completion_times.json', completion)
    write(OUT / 'ordinary_progress_during_parallel_branches.json', liveness)
    subprocess.run([sys.executable, '-B', str(HERE / 'full_path_evidence.py')], check=True)
    (OUT / 'full_execution_path_evidence.json').write_bytes((HERE / 'analysis-final220-v01/full-execution-path-evidence.json').read_bytes())
    for name, rows in [('per_request_metrics.csv', per_request), ('branch_join_metrics.csv', branch_rows)]:
        with (OUT / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n'); writer.writeheader(); writer.writerows(rows)
    write(HERE / 'FINAL_FORMAL_INCLUSIONS.json', inclusion)
    subprocess.run([sys.executable, '-B', str(HERE / 'build_local_index.py')], check=True)
    (OUT / 'local_data_index.json').write_bytes((HERE / 'local_data_index_current.json').read_bytes())
    print(json.dumps(dict(output=str(OUT), formal_rows=4, node='224', requests_per_arm=220)))


if __name__ == '__main__':
    main()
