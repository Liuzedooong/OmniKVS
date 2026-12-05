"""Prepare report inputs from completed, SHA-verified CAP180 measurements.

This does not start experiments, change an experiment gate, or publish a report.
This final assembly requires all four actual results and their published originals.
"""
import argparse
import csv
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re
import shutil
import statistics
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROJECT = ROOT.parents[1]
OLD = ROOT / 'full-v5-tight220-cap180'
NEW = ROOT / 'full-v9-tight220-cap180'
WIRE = 'f39d9ccec0ac1ad47dd8b6eb06d3af0255d0a5db206820f08fdf3f594ba856bd'
BASELINES = ROOT / 'final-baselines-tight220-cap180-20261206'
SOURCES = {'raw': BASELINES, 'naive': BASELINES, 'strong-gg': OLD, 'full-v9': NEW}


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
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    authority = read(NEW / 'ANALYSIS_FULL_V9_DECISION.json')
    locked = authority['baseline_Strong_reused']
    for name, expected in locked['files'].items():
        assert digest(Path(locked['folder']) / name) == expected, name

    available = [a for a, source in SOURCES.items()
                 if (source / 'arms' / a / 'analysis/DELIVERY_RESULT.json').exists()]
    assert 'full-v9' in available, 'Full-v9 has not completed independent local QC'
    assert len(available) == 4, 'Final report requires all four real local results'
    request = read(BASELINES / 'REQUEST.json')
    assert request['analysis_commit'] == '3dcf66fe3e65a38c4c60b54b5738955c474d5c30'
    assert request['final_PDF_authorized_before_DONE'] is True
    report_authorization = dict(approved=True, analysis_commit=request['analysis_commit'],
        request_path=str(BASELINES / 'REQUEST.json'), request_sha256=digest(BASELINES / 'REQUEST.json'),
        source_instruction_sha256=digest(BASELINES / 'ANALYSIS_ROUND18.txt'),
        scope='Generate and publish complete four-arm report for final review, then await explicit DONE.',
        Full_original_gate_preserved=True)
    out = args.output or PROJECT / 'outputs/omnikvs-h20-tight220-cap180-four-arm-final-20261206'
    records, configs, index, mechanisms, observations = {}, {}, [], {}, {}
    spec = importlib.util.spec_from_file_location('v9_light_projection', NEW / 'publish_arm_light.py')
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)

    # Establish that all selected results are terminal before emitting outputs.
    for arm in available:
        folder = SOURCES[arm] / 'arms' / arm
        assert read(folder / 'DATA_PUBLISHED.json')['complete_original_receipts'] is True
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
        observations[arm]=dict(source=str(analysis/'full-analysis.json'),
            source_sha256=digest(analysis/'full-analysis.json'),
            retained_log_health_flags=full.get('health_flags'),
            observed_frontier_debt_lost_rows=full.get('frontier_debt_lost',[]),
            observed_frontier_debt_lost_row_count=len(full.get('frontier_debt_lost',[])),
            units='Retained original log rows across ranks; not independent requests or isolated causal time savings.',
            original_gate_unchanged=result['gate'])
        dest = out / 'per_arm' / arm
        dest.mkdir(parents=True, exist_ok=True)
        exporter.lightweight_mechanism(analysis, result, dest)
        mechanisms[arm] = read(dest / 'MECHANISM_VALIDATION.json')
        for name in ['summary_metrics.csv', 'per_request_metrics.csv', 'branch_join_metrics.csv',
                     'DELIVERY_RESULT.json', 'GATE_RESULT.json', 'SSD_CLEANER_SUMMARY.json',
                     'full-v9-mechanisms.json', 'full-v5-mechanisms.json',
                     'full_v5_mechanism_counters.csv', 'logical-four-component-ACK.json']:
            if (analysis / name).exists():
                shutil.copyfile(analysis / name, dest / name)
        server = (lane / 'server.log').read_text(errors='replace')
        configs[arm] = dict(command=read(lane / 'command.json'), profile=result['profile'],
            actual_ready=read(lane / 'ready.json'), capacity=read(lane / 'TIGHT220_CAPACITY.json'),
            actual_host_context=read(receipt / 'runs' / result['run'] / 'ACTUAL_HOST_CONTEXT.json'),
            prices=read(lane / 'prices.json') if (lane / 'prices.json').exists() else None,
            observed_log_max_running_request_values=sorted(set(map(int,re.findall(r'max_running_requests=(\d+)',server)))),
            actual_engine_running_request_caps=sorted({state['effective_max_running_requests_per_dp']
                for state in read(lane/'ready.json')['server']['internal_states']}),
            actual_engine_cap_source='ready.json:server.internal_states[].effective_max_running_requests_per_dp',
            compiler_cache=ready['compiler_cache'], source_archive_sha256=ready['source_archive_sha256'],
            source_manifest=ready['source_manifest'], ready=ready,
            physical_drain=read(lane / 'physical-drain.json'),
            real_rank_exit=read(lane / 'rank-process-exit.json'))
        for key in ['internal_Full_scheduler', 'CLI_schedule_policy', 'aged_spf_alpha',
                    'scheduler_same_as_baselines']:
            if key in result['actual_configuration']:
                configs[arm][key] = result['actual_configuration'][key]
        configs[arm]['effective_prefetch_policy'] = configs[arm]['command']['env'].get('OSDI_PREFETCH_TIMING')
        manifest = configs[arm]['command']['env'].get('OSDI_PREFETCH_TIMING_MANIFEST')
        configs[arm]['effective_prefetch_manifest'] = json.loads(manifest) if manifest else None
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

    strong, full = records['strong-gg'], records['full-v9']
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
    histories = []
    for version, path in [
            ('Full-v5', historical),
            ('Full-v6', ROOT / 'full-v6-tight220-cap180/arms/full-v6/analysis/DELIVERY_RESULT.json'),
            ('Full-v7', ROOT / 'full-v7-tight220-cap180/validation-r2/analysis/DELIVERY_RESULT.json'),
            ('Full-v8', ROOT / 'full-v8-tight220-cap180/arms/full-v8/analysis/DELIVERY_RESULT.json')]:
        measured = read(path)
        assert measured['wire_sha256'] == WIRE and measured['profile']['ssd_gib'] == 180
        item = dict(method=version, result_path=str(path), result_sha256=digest(path),
            elapsed_s=measured['elapsed_ns']/1e9,
            output_tok_s=measured['metrics']['output_tokens_per_makespan_s'],
            retractions=measured['retractions'], SSD_deleted_bytes=measured['SSD_deleted_bytes'],
            original_archive_sha256=measured['original_archive']['sha256'],
            original_performance_gate=measured['gate']['pass_for_next_arm'],
            included_as_current_method=False)
        if version == 'Full-v7':
            proof = ROOT / 'full-v7-tight220-cap180/validation-r2/R1_VS_R2.json'
            correction = read(proof)
            assert correction['r2_source_binding'] and correction['r2_mechanisms_pass']
            assert correction['additional_GPU_runs'] == 0
            item['validation_correction'] = dict(path=str(proof), sha256=digest(proof),
                publication=read(proof.parent / 'PUBLISHED.json'),
                original_r1_preserved=True, unchanged_measurements=True)
        histories.append(item)
    write(out / 'DELIVERY_RESULT.json', dict(schema='verified_cap180_full_v9_comparison_v1',
        epoch=time.time(), method_results=records, Full_relative_to_Strong=relative,
        all_four_present=len(records)==4, report_role='four-arm measurements',
        analysis_final_acceptance_received=accepted, overall_task_ongoing=not accepted,
        final_analysis_acceptance=acceptance, Full_performance_gate=full['gate'],
        final_report_authorization=report_authorization,
        uniform_capacity_GiB=dict(cap=180,high=140,low=96), wire_sha256=WIRE,
        historical_Full_v5=dict(result_path=str(historical), result_sha256=digest(historical),
            original_failed_gate_preserved=True, included_as_current_method=False),
        historical_same_budget_Full_versions=histories,
        limits=['One combined run per method; no replicated significance or isolated causal ablation.',
            'Fixed output-token replay measures serving performance, not text or model accuracy.',
            'Makespan includes arrival and dependency/tool waits; SSE gaps are not individual token/kernel timings.',
            'Deleted bytes are native removed-file logical sizes, not physical SSD write volume.',
            'Host token-slot reservation ratios are not exact process-RSS caps.',
            'ReadyHold is off in Full-v9; planner probes are not checkpoint writes.',
            'Old CAP76/CAP56/0.55x results are historical and excluded from current same-budget comparison.',
            'Advisor prefill decomposition and projected recoverable time are estimates, not isolated measured causal savings.',
            'A unique-page byte estimate is conditional on its retention/write-through assumptions; it does not itself prove a universal cleaner deletion lower bound.']))
    environment_path = NEW / 'RUNTIME_ENVIRONMENT_224.json'
    captured_during = 'full-v9'
    if not environment_path.exists():
        environment_path = ROOT / 'full-v7-tight220-cap180/RUNTIME_ENVIRONMENT_224.json'
        captured_during = 'full-v7'
    environment = read(environment_path)
    write(out / 'RUNTIME_ENVIRONMENT_224.json', environment)
    identity_note = dict(
        original_authority_record=str(NEW/'ANALYSIS_FULL_V9_DECISION.json'),
        original_authority_record_sha256=digest(NEW/'ANALYSIS_FULL_V9_DECISION.json'),
        historical_display_field=authority.get('new_Full_source_version'),
        historical_display_field_is_stale=True,
        actual_Full_source_version='v14 / Full-v9',
        actual_Full_source_archive_sha256=configs['full-v9']['source_archive_sha256'],
        actual_Full_candidate_publication=read(NEW/'CANDIDATE_PUBLISHED.json'),
        explanation='The old decision JSON retains a copied v13/Full-v8 display field. Actual READY, source archive, CPU publication and mounted-source validation bind v14/Full-v9. The original metadata and measurement/QC records are unchanged.',
        additional_GPU_runs=0)
    assert identity_note['actual_Full_source_archive_sha256']=='0aab6840411280d1ed5001d3cc1eb71d096439761305ede69751ca5797c026d8'
    write(out/'SOURCE_METADATA_NOTE.json',identity_note)
    for cfg in configs.values():
        cfg['software_version_reference'] = dict(
            file='RUNTIME_ENVIRONMENT_224.json', captured_during=captured_during,
            same_isolated_image=cfg['actual_host_context']['image_id']==environment['image_id'],
            same_runtime_env=cfg['actual_host_context']['runtime_env']==environment['runtime_env'],
            note='Version snapshot is identified by its real capture run; each method actual image/runtime and overlay identity are recorded separately.')
    write(out / 'actual_configurations_full.json', configs)
    operational=[]
    for label,source in [
        ('raw_query_recovery',ROOT/'connectivity-diagnostics/RAW_QUERY_RECOVERY_20261206T050322/RECOVERY_RECEIPT.json'),
        ('node224_return',ROOT/'NODE224_RETURN_READY_20261206.json')]:
        if source.exists():
            target=out/'operational_receipts'/(label+'.json');target.parent.mkdir(exist_ok=True)
            shutil.copyfile(source,target)
            operational.append(dict(label=label,source=str(source),report_relative_path=str(target.relative_to(out)),
                sha256=digest(source),supplementary_metadata_not_an_original_archive_payload=True))
    write(out / 'local_data_index.json', dict(measured=index, input_freeze=read(
        ROOT / 'inputs-v10-tight220-cap180-20261205/FREEZE_RECEIPT.json'),
        candidate_publication=read(NEW / 'CANDIDATE_PUBLISHED.json'), analysis_authority=authority,
        final_baseline_authority=request, source_metadata_note=identity_note,
        supplementary_operational_receipts=operational,
        historical_same_budget_Full_versions=histories,
        runtime_version_snapshot=dict(source=str(environment_path), sha256=digest(environment_path),
            captured_during=captured_during),
        historical_Full_v5_result=str(historical), final_analysis_acceptance=acceptance))
    write(out / 'HISTORICAL_FULL_VERSIONS.json', histories)
    write(out / 'FINAL_REPORT_AUTHORIZATION.json', report_authorization)
    write(out / 'COUNTER_SCOPE_NOTE.json', read(NEW / 'COUNTER_SCOPE_NOTE.json'))
    write(out / 'MECHANISM_VALIDATION.json', mechanisms)
    write(out/'ORIGINAL_LOG_HEALTH_OBSERVATIONS.json',observations)
    for name in ['summary_metrics.csv', 'per_request_metrics.csv', 'branch_join_metrics.csv']:
        combine_csv([SOURCES[a] / 'arms' / a / 'analysis' / name for a in records], out / name)
    per_request={}
    for arm in records:
        with (SOURCES[arm]/'arms'/arm/'analysis/per_request_metrics.csv').open(newline='') as stream:
            rows=list(csv.DictReader(stream))
        assert len(rows)==220
        per_request[arm]={row['rid']:row for row in rows}
        assert len(per_request[arm])==220
    full_rows=per_request['full-v9'];paired=[];paired_summary={}
    for baseline in ['raw','naive','strong-gg']:
        base_rows=per_request[baseline];assert set(base_rows)==set(full_rows)
        summaries={}
        for rid,fr in full_rows.items():
            br=base_rows[rid]
            assert (fr['prompt_tokens'],fr['output_tokens'])==(br['prompt_tokens'],br['output_tokens'])
            paired.append(dict(baseline=baseline,rid=rid,prompt_tokens=int(fr['prompt_tokens']),
                output_tokens=int(fr['output_tokens']),baseline_ttft_s=float(br['ttft_s']),
                full_ttft_s=float(fr['ttft_s']),ttft_change_s=float(fr['ttft_s'])-float(br['ttft_s']),
                baseline_jct_s=float(br['jct_s']),full_jct_s=float(fr['jct_s']),
                jct_change_s=float(fr['jct_s'])-float(br['jct_s'])))
        subset=[row for row in paired if row['baseline']==baseline]
        for metric in ['ttft','jct']:
            delta=[row[metric+'_change_s'] for row in subset]
            summaries[metric]=dict(requests=220,Full_faster=sum(x<0 for x in delta),
                Full_slower=sum(x>0 for x in delta),equal=sum(x==0 for x in delta),
                mean_change_s=statistics.mean(delta),median_change_s=statistics.median(delta),
                worst_Full_regression_s=max(delta),best_Full_improvement_s=min(delta))
        summaries['worst_Full_JCT_regressions']=[row for row in sorted(subset,key=lambda r:r['jct_change_s'],reverse=True) if row['jct_change_s']>0][:5]
        paired_summary[baseline]=summaries
    with (out/'full_vs_baselines_per_request.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(paired[0]));writer.writeheader();writer.writerows(paired)
    write(out/'paired_request_summary.json',dict(baselines=paired_summary,
        definition='Same frozen request identity compared once per implementation. Negative delta means Full is faster. Quantiles of paired changes differ from differences of population quantiles.',
        limits='Descriptive comparisons within one dependent replay per method, not independent repeated trials or significance tests.'))
    comparisons = []
    for treatment, baseline in [('naive','raw'), ('strong-gg','naive'), ('full-v9','strong-gg'),
                                ('full-v9','naive'), ('full-v9','raw')]:
        t, b = records[treatment], records[baseline]
        row = dict(treatment=treatment, baseline=baseline,
            throughput_change_percent=100*(t['metrics']['output_tokens_per_makespan_s']/b['metrics']['output_tokens_per_makespan_s']-1),
            makespan_change_s=(t['elapsed_ns']-b['elapsed_ns'])/1e9,
            makespan_change_percent=100*(t['elapsed_ns']/b['elapsed_ns']-1),
            SSD_deleted_logical_bytes_change=t['SSD_deleted_bytes']-b['SSD_deleted_bytes'])
        for metric in ['ttft','jct']:
            for quantile in ['p50_s','p95_s']:
                row[metric+'_'+quantile+'_change_percent'] = 100*(t['metrics'][metric][quantile]/b['metrics'][metric][quantile]-1)
        comparisons.append(row)
    with (out/'method_comparisons.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(comparisons[0]));writer.writeheader();writer.writerows(comparisons)
    write(out/'METHOD_CONFIGURATION_SUMMARY.json', {arm:dict(
        source_archive_sha256=configs[arm]['source_archive_sha256'],
        effective_prefetch_policy=configs[arm]['effective_prefetch_policy'],
        prefetch_window=(configs[arm]['effective_prefetch_manifest'] or {}).get('window'),
        internal_scheduler=configs[arm].get('internal_Full_scheduler', 'original baseline FCFS'),
        CLI_schedule_policy=configs[arm]['actual_ready']['server']['schedule_policy'],
        GG_slab_MiB=configs[arm]['command']['env'].get('OSDI_TP_STORAGE_GG_SLAB_MIB'),
        original_baseline_runtime_source_modified=False if arm!='full-v9' else None)
        for arm in records})
    names=['DELIVERY_RESULT.json','actual_configurations_full.json','local_data_index.json',
           'MECHANISM_VALIDATION.json','summary_metrics.csv','per_request_metrics.csv','branch_join_metrics.csv',
           'RUNTIME_ENVIRONMENT_224.json','HISTORICAL_FULL_VERSIONS.json',
           'FINAL_REPORT_AUTHORIZATION.json','COUNTER_SCOPE_NOTE.json',
           'method_comparisons.csv','METHOD_CONFIGURATION_SUMMARY.json','SOURCE_METADATA_NOTE.json',
           'ORIGINAL_LOG_HEALTH_OBSERVATIONS.json','full_vs_baselines_per_request.csv','paired_request_summary.json']
    write(HERE / 'REPORT_INPUTS_READY.json',dict(epoch=time.time(), output=str(out), arms=list(records),
        final_acceptance=accepted, all_originals_rehashed=True, files={n:digest(out/n) for n in names}))
    print(json.dumps(dict(output=str(out), arms=list(records), final_acceptance=accepted)))


if __name__ == '__main__':
    main()
