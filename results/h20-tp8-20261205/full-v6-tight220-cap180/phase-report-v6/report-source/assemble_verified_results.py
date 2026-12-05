"""Prepare report inputs from completed, SHA-verified CAP180 measurements.

This does not start experiments, change an experiment gate, or publish a report.
The default requires all four current methods; --phase allows a labelled
two-method snapshot after Full-v6 has reached its actual local terminal state.
"""
import argparse
import csv
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re
import shutil
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROJECT = ROOT.parents[1]
OLD = ROOT / 'full-v5-tight220-cap180'
NEW = ROOT / 'full-v6-tight220-cap180'
WIRE = 'f39d9ccec0ac1ad47dd8b6eb06d3af0255d0a5db206820f08fdf3f594ba856bd'
SOURCES = {'raw': NEW, 'naive': NEW, 'strong-gg': OLD, 'full-v6': NEW}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def combine_csv(paths, dest):
    rows = []
    for path in paths:
        with path.open(newline='') as stream:
            rows.extend(csv.DictReader(stream))
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with dest.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', action='store_true')
    args = parser.parse_args()
    authority = read(NEW / 'ANALYSIS_FULL_V6_DECISION.json')
    locked = authority['baseline_Strong_reused']
    for name, expected in locked['files'].items():
        assert digest(Path(locked['folder']) / name) == expected, name

    available = [a for a, source in SOURCES.items()
                 if (source / 'arms' / a / 'analysis/DELIVERY_RESULT.json').exists()]
    assert 'full-v6' in available, 'Full-v6 has not completed independent local QC'
    assert args.phase or len(available) == 4, 'Four-arm inputs require four local results'
    out = PROJECT / ('outputs/omnikvs-h20-tight220-cap180-full-v6-'
                     + ('phase' if args.phase else 'four-arm') + '-20261205')
    records, configs, index, mechanisms = {}, {}, [], {}
    spec = importlib.util.spec_from_file_location('v6_light_projection', NEW / 'publish_arm_light.py')
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)

    # Establish that all selected results are terminal before emitting outputs.
    for arm in available:
        folder = SOURCES[arm] / 'arms' / arm
        result = read(folder / 'analysis/DELIVERY_RESULT.json')
        ready_paths = [p for p in folder.glob('bound-*/READY.json')
                       if read(p)['plan']['run'] == result['run']]
        assert len(ready_paths) == 1, (arm, ready_paths)
        status = read(ready_paths[0].parent / 'RUN_STATUS.json')
        assert status['phase'] in {'complete_local_qc', 'stopped_at_gate'}, status
        assert result['wire_sha256'] == WIRE and result['requests'] == 220
        assert result['output_tokens'] == 120009 and result['node'] == '224'
        assert result['profile']['native_slots'] == 393216
        assert result['profile']['host_cap_mib_per_rank'] == 10240
        assert result['profile']['host_pool_arg_gb_per_rank'] == 8
        assert result['profile']['ssd_gib'] == 180
        original = result['original_archive']
        archive = ROOT / 'downloads' / Path(original['path']).name
        assert original['payload_verified'] is True
        assert archive.stat().st_size == original['bytes']
        assert digest(archive) == original['sha256'], arm
        records[arm] = result

    out.mkdir(parents=True, exist_ok=True)
    for arm, result in records.items():
        folder = SOURCES[arm] / 'arms' / arm
        analysis = folder / 'analysis'
        ready_path = next(p for p in folder.glob('bound-*/READY.json')
                          if read(p)['plan']['run'] == result['run'])
        ready = read(ready_path)
        full = read(analysis / 'full-analysis.json')
        receipt, lane = Path(full['receipt']), Path(full['run'])
        dest = out / 'per_arm' / arm
        dest.mkdir(parents=True, exist_ok=True)
        exporter.lightweight_mechanism(analysis, result, dest)
        mechanisms[arm] = read(dest / 'MECHANISM_VALIDATION.json')
        for name in ['summary_metrics.csv', 'per_request_metrics.csv', 'branch_join_metrics.csv',
                     'DELIVERY_RESULT.json', 'GATE_RESULT.json', 'SSD_CLEANER_SUMMARY.json',
                     'full-v6-mechanisms.json', 'full-v5-mechanisms.json',
                     'full_v5_mechanism_counters.csv', 'logical-four-component-ACK.json']:
            if (analysis / name).exists():
                shutil.copyfile(analysis / name, dest / name)
        server = (lane / 'server.log').read_text(errors='replace')
        configs[arm] = dict(command=read(lane / 'command.json'), profile=result['profile'],
            actual_ready=read(lane / 'ready.json'), capacity=read(lane / 'TIGHT220_CAPACITY.json'),
            actual_host_context=read(receipt / 'runs' / result['run'] / 'ACTUAL_HOST_CONTEXT.json'),
            prices=read(lane / 'prices.json') if (lane / 'prices.json').exists() else None,
            actual_engine_running_request_caps=sorted(set(map(int, re.findall(
                r'max_running_requests=(\d+)', server)))),
            compiler_cache=ready['compiler_cache'], source_archive_sha256=ready['source_archive_sha256'],
            source_manifest=ready['source_manifest'], ready=ready,
            physical_drain=read(lane / 'physical-drain.json'),
            real_rank_exit=read(lane / 'rank-process-exit.json'))
        original = result['original_archive']
        archive = ROOT / 'downloads' / Path(original['path']).name
        index.append(dict(arm=arm, run=result['run'], archive_local=str(archive),
            archive_bytes=archive.stat().st_size, archive_sha256=original['sha256'],
            whole_archive_verified=True, payload_verified=True, payload_files=original['files'],
            receipt_local=str(receipt), source_archive_sha256=ready['source_archive_sha256'],
            local_QC=str(analysis / 'MECHANISM_VALIDATION.json'),
            local_QC_sha256=digest(analysis / 'MECHANISM_VALIDATION.json'),
            lightweight_publication=read(folder / 'LIGHTWEIGHT_PUBLISHED.json'),
            complete_archive_publication=read(folder / 'DATA_PUBLISHED.json')
                if (folder / 'DATA_PUBLISHED.json').exists() else None))

    strong, full = records['strong-gg'], records['full-v6']
    relative = dict(throughput_percent=100 * (strong['elapsed_ns'] / full['elapsed_ns'] - 1),
        makespan_percent=100 * (full['elapsed_ns'] / strong['elapsed_ns'] - 1),
        SSD_deletion_reduction_percent=100 * (1-full['SSD_deleted_bytes']/strong['SSD_deleted_bytes']))
    for metric in ['ttft', 'jct']:
        for quantile in ['p50_s', 'p95_s']:
            relative[metric + '_' + quantile + '_percent'] = 100 * (
                full['metrics'][metric][quantile] / strong['metrics'][metric][quantile] - 1)
    acceptance_path = NEW / 'FINAL_ANALYSIS_ACCEPTANCE.json'
    acceptance = read(acceptance_path) if acceptance_path.exists() else None
    accepted = bool(acceptance and acceptance.get('verdict') == 'DONE'
                    and acceptance.get('explicit_final_acceptance') is True)
    historical = OLD / 'arms/full-v5/analysis/DELIVERY_RESULT.json'
    write(out / 'DELIVERY_RESULT.json', dict(schema='verified_cap180_full_v6_comparison_v1',
        epoch=time.time(), method_results=records, Full_relative_to_Strong=relative,
        all_four_present=len(records)==4, report_role='phase' if args.phase else 'four-arm measurements',
        analysis_final_acceptance_received=accepted, overall_task_ongoing=not accepted,
        final_analysis_acceptance=acceptance, Full_performance_gate=full['gate'],
        uniform_capacity_GiB=dict(cap=180,high=140,low=96), wire_sha256=WIRE,
        historical_Full_v5=dict(result_path=str(historical), result_sha256=digest(historical),
            original_failed_gate_preserved=True, included_as_current_method=False),
        limits=['One combined run per method; no replicated significance or isolated causal ablation.',
            'Fixed output-token replay measures serving performance, not text or model accuracy.',
            'Makespan includes arrival and dependency/tool waits; SSE gaps are not individual token/kernel timings.',
            'Deleted bytes are native removed-file logical sizes, not physical SSD write volume.',
            'Host token-slot reservation ratios are not exact process-RSS caps.',
            'ReadyHold is off in Full-v6; planner probes are not checkpoint writes.',
            'Old CAP76/CAP56/0.55x results are historical and excluded from current same-budget comparison.']))
    write(out / 'actual_configurations_full.json', configs)
    write(out / 'local_data_index.json', dict(measured=index, input_freeze=read(
        ROOT / 'inputs-v10-tight220-cap180-20261205/FREEZE_RECEIPT.json'),
        candidate_publication=read(NEW / 'CANDIDATE_PUBLISHED.json'), analysis_authority=authority,
        historical_Full_v5_result=str(historical), final_analysis_acceptance=acceptance))
    write(out / 'MECHANISM_VALIDATION.json', mechanisms)
    for name in ['summary_metrics.csv', 'per_request_metrics.csv', 'branch_join_metrics.csv']:
        combine_csv([SOURCES[a] / 'arms' / a / 'analysis' / name for a in records], out / name)
    names=['DELIVERY_RESULT.json','actual_configurations_full.json','local_data_index.json',
           'MECHANISM_VALIDATION.json','summary_metrics.csv','per_request_metrics.csv','branch_join_metrics.csv']
    write(HERE / 'REPORT_INPUTS_READY.json',dict(epoch=time.time(), output=str(out), arms=list(records),
        final_acceptance=accepted, all_originals_rehashed=True, files={n:digest(out/n) for n in names}))
    print(json.dumps(dict(output=str(out), arms=list(records), final_acceptance=accepted)))


if __name__ == '__main__':
    main()
