"""Small actual results first, after original archive and payload verification."""
import csv
from hashlib import sha256
import json
import re
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def read(p):
    return json.loads(Path(p).read_text())


def write(p, value):
    Path(p).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    out = HERE / 'analysis'
    ready = read(HERE / 'bound-v01/READY.json')
    plan, step = ready['plan'], ready['plan']['steps'][0]
    receipt = ROOT / 'receipts' / (plan['run'] + '--' + step['archive_snapshot'])
    lane = receipt / 'runs' / plan['run'] / 'full-replay'
    verified = read(receipt / 'verified.json')
    assert verified['payload_verified'] is True
    qc = read(out / 'LOCAL_QC.json')
    assert qc['whole_archive_and_payloads_verified'] is True
    data = read(out / 'full-v4-replay.json')
    locked = read(HERE / 'LOCKED_INPUTS_AND_BASELINES.json')
    analyses = {arm: read(row['analysis']) for arm, row in locked['baselines'].items()}
    analyses['full-v2'] = read(ROOT / 'full-v2-formal/analysis/full-v2-replay.json')
    analyses['full-v3'] = read(ROOT / 'full-v3-formal/analysis/full-v3-replay.json')
    analyses['full-v4'] = data
    keys = ['requests', 'output_tokens', 'makespan_s', 'output_tokens_per_makespan_s',
            'ttft', 'jct', 'token_bearing_SSE_chunk_gaps']
    metrics = {a: {k: d['timings'][k] for k in keys} for a,d in analyses.items()}
    counters = read(out / 'mechanism-and-log-counters.json')
    ack = read(out / 'logical-four-component-ACK.json')
    mechanism = {g: {k:v for k,v in d.items() if k in ['events', 'all_rank_exact_total',
                 'exact_coverage_complete', 'observed_unique_RIDs', 'observed_unique_RID_count']}
                 for g,d in counters['groups'].items()}
    ack_compact = {rank: {k:v for k,v in d.items() if k in ['count','partial_count','closed_tickets',
                   'frame_count','owner_count','native_final_acks','matched_final_acks','problems','pass_']}
                   for rank,d in ack['per_rank'].items()}
    relative = {}
    for arm,m in metrics.items():
        if arm == 'full-v4': continue
        new=metrics['full-v4']
        relative[arm] = dict(throughput_percent=100*(new['output_tokens_per_makespan_s']/m['output_tokens_per_makespan_s']-1),
                             makespan_percent=100*(new['makespan_s']/m['makespan_s']-1),
                             ttft_p95_percent=100*(new['ttft']['p95_s']/m['ttft']['p95_s']-1),
                             jct_p95_percent=100*(new['jct']['p95_s']/m['jct']['p95_s']-1))
    mech_validation = read(out/'MECHANISM_VALIDATION.json')
    summary = dict(schema='Full_v4_single_frozen220_v1',epoch=time.time(),node='224',
                   source_archive_sha256=ready['source_archive_sha256'], wire_sha256=ready['workload_sha256'],
                   run=plan['run'],stage=step['label'],metrics=metrics,relative_to=relative,
                   branch_joins={a:d['timings']['joins'] for a,d in analyses.items()},
                   retractions=data['retractions'],ACK_pass=ack['pass_'],ACK_by_rank=ack_compact,
                   health_flags=data['health_flags'],census_problems=counters['summary_problems'],
                   mechanism=mechanism,original_archive=verified,
                   mechanism_validation_pass=mech_validation['validation_pass'],
                   mechanism_validation_problems=mech_validation['problems'],
                   final_tick_coverage_complete=mech_validation['final_tick_coverage_complete'],
                   zero_named_frontier_debt_lost=mech_validation['zero_frontier_debt_lost_emissions'],
                   zero_terminal_debt=mech_validation['zero_terminal_debt'],
                   cache_by_arm={a:{k:d.get(k) for k in ['cache_tokens','ssd_peak_bytes','ssd_errors','retractions']} for a,d in analyses.items()},
                   log_file_bytes={a:{n:(Path(d['run'])/n).stat().st_size for n in ['host-compression.jsonl','prefetch-timing.jsonl','server.log']} for a,d in analyses.items() if a in ['full-v2','full-v3','full-v4']},
                   scientific_goals=read(out/'LOCKED_BASELINE_COMPARISON.json')['goals'],
                   baseline_GPU_runs_added=0,full_v4_GPU_runs_added=1,GPU_short_runs_added=0,
                   limitations=['Single-run comparison; no significance claim.',
                     'No quality claim for deterministic mock token workload.',
                     'Client token-bearing SSE intervals are not GPU token timings.',
                     'The combined four changes do not isolate individual causal contributions.',
                     'Unknown event coverage is retained as unknown; no target-driven rerun.'])
    write(out/'DELIVERY_RESULT.json',summary)
    fields=['method','requests','output_tokens','throughput_tok_s','makespan_s','ttft_mean_s','ttft_p50_s',
            'ttft_p95_s','jct_mean_s','jct_p50_s','jct_p95_s','max_SSE_gap_s','retractions','GPU_result_reused']
    with (out/'summary_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for arm,m in metrics.items():
            w.writerow(dict(method=arm,requests=m['requests'],output_tokens=m['output_tokens'],
              throughput_tok_s=m['output_tokens_per_makespan_s'],makespan_s=m['makespan_s'],
              ttft_mean_s=m['ttft']['mean_s'],ttft_p50_s=m['ttft']['p50_s'],ttft_p95_s=m['ttft']['p95_s'],
              jct_mean_s=m['jct']['mean_s'],jct_p50_s=m['jct']['p50_s'],jct_p95_s=m['jct']['p95_s'],
              max_SSE_gap_s=m['token_bearing_SSE_chunk_gaps']['max_s'],retractions=analyses[arm]['retractions'],
              GPU_result_reused=arm!='full-v4'))
    per_request=[];branches=[]
    for arm,d in analyses.items():
        observed=read(Path(d['run'])/'outputs.json')
        contracts=read(Path(d['run'])/'requests.json')
        origin=min(v['start_mono_ns'] for v in observed.values())
        for rid,row in d['timings']['per_request'].items():
            output=observed[rid];contract=contracts[rid];cache=output['cache_tokens']
            missing_tier=0 if cache.get('total')==0 else None
            flat={k:v for k,v in row.items() if k!='chunk_gaps'}
            flat.update(input_tokens=contract['prompt_tokens'],max_new_tokens=contract['max_new_tokens'],
                output_tokens=len(output['tokens']),decode_span_s=row['jct_s']-row['ttft_s'],
                start_mono_ns=output['start_mono_ns'],first_mono_ns=output['first_mono_ns'],ended_mono_ns=output['ended_mono_ns'],
                request_start_offset_s=(output['start_mono_ns']-origin)/1e9,
                server_queue_s=output['meta'].get('queue_time'),num_retractions=output['meta'].get('num_retractions'),
                cache_device_tokens=cache.get('device',missing_tier),cache_host_tokens=cache.get('host',missing_tier),
                cache_ssd_tokens=cache.get('storage',missing_tier),SSE_sha256=output['sse_sha256'])
            flat.update({'chunk_gaps_'+k:v for k,v in (row.get('chunk_gaps') or {}).items()})
            per_request.append(dict(method=arm,rid=rid,**flat))
        for rid,row in d['timings']['joins'].items():branches.append(dict(method=arm,rid=rid,**{k:v for k,v in row.items() if k!='dependencies'}))
    for name,rows in [('per_request_metrics.csv',per_request),('branch_join_metrics.csv',branches)]:
        columns=list(dict.fromkeys(k for row in rows for k in row))
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)
    server=(lane/'server.log').read_text(errors='replace')
    actual_caps=sorted(set(map(int,re.findall(r'max_running_requests=(\d+)',server))))
    write(out/'actual_configurations_full.json',dict(ready=ready,actual_engine_running_request_caps=actual_caps,command=read(lane/'command.json'),
          profile=read(lane/'profile.json'),prices=read(lane/'prices.json'),
          actual_host_context=read(receipt/'runs'/plan['run']/'ACTUAL_HOST_CONTEXT.json'),
          baseline_reuse=locked,CPU_contract_224=read(HERE/'CPU_CONTRACT_224.json')))
    previous_index=ROOT.parents[1]/'outputs/omnikvs-h20-full-v3-review-20261205/local_data_index.json'
    index=read(previous_index)
    manifest=read(receipt/'manifest.json')
    index['schema']='omnikvs_h20_full_v4_review_local_index_v1'
    index['epoch']=time.time()
    index['archives'].append(dict(snapshot=plan['run']+'--'+step['archive_snapshot'],node='224',
        archive_sha256=verified['sha256'],archive_bytes=verified['bytes'],remote_archive=verified['path'],
        local_receipts=str(receipt),payload_files=len(manifest['files']),
        payload_total_bytes=sum(r['bytes'] for r in manifest['files']),
        payload_manifest_sha256=sha256((receipt/'manifest.json').read_bytes()).hexdigest(),
        immutable_payload_manifest=manifest['files']))
    index['current_main_table']={'raw':locked['baselines']['raw'],'naive':locked['baselines']['naive'],
        'strong-gg':locked['baselines']['strong-gg'],'full-v4':{'analysis':str(out/'full-v4-replay.json'),
        'archive_sha256':verified['sha256'],'new_GPU_runs':1}}
    index['history_only']=['full-v1','full-v2','full-v3']
    index['note']='Full-v4 is one complete observation; actual health and goals are separately reported. All previous archives remain historical evidence, not newly rerun comparisons.'
    index['source_and_input']['source_manifest']=ready['source_manifest']
    index['source_and_input']['source_archive']=str(ROOT/'source-h20-v09-full-v4.tar.gz')
    index['source_and_input']['source_sha256']=ready['source_archive_sha256']
    write(out/'local_data_index.json',index)
    cfg=read(out/'actual_configurations_full.json')
    old_cfg=read(ROOT.parents[1]/'outputs/omnikvs-h20-full-v3-review-20261205/actual_configurations_full.json')
    cfg['all_method_actual_configurations']=old_cfg['all_method_actual_configurations']
    cfg['all_method_actual_configurations']['full-v4']={k:v for k,v in cfg.items() if k!='all_method_actual_configurations'}
    cfg['comparison_roles']={'raw':'locked_reused','naive':'locked_reused','strong-gg':'locked_reused',
        'full-v4':'one_new_formal','full-v3':'history','full-v2':'history','full-v1':'history'}
    write(out/'actual_configurations_full.json',cfg)
    print(json.dumps(dict(metrics=metrics['full-v4'],retractions=data['retractions'],ACK_pass=ack['pass_'],
                          lightweight_results=str(out)),ensure_ascii=False))


if __name__ == '__main__':
    main()
