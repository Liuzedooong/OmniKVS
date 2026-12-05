"""Gate only a complete local original archive; never schedules another run."""
import argparse
import csv
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(HERE))


def read(p):return json.loads(Path(p).read_text())
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--ready',type=Path,required=True);a=parser.parse_args()
    ready=read(a.ready);arm=ready['arm'];plan=ready['plan'];step=plan['steps'][0]
    receipt=ROOT/'receipts'/(plan['run']+'--'+step['archive_snapshot']);verified=read(receipt/'verified.json')
    archive=ROOT/'downloads'/Path(verified['path']).name
    assert verified['payload_verified'] and sha256(archive.read_bytes()).hexdigest()==verified['sha256']
    lane=receipt/'runs'/plan['run']/ready['lane'];out=a.ready.parent.parent/'analysis';out.mkdir(exist_ok=True)
    spec=importlib.util.spec_from_file_location('tight_original_analysis',HERE/'analyze_local_lane.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    data=module.analyze(receipt.resolve(),lane.resolve(),Path(ready['workload_local']).resolve(),Path(ready['source_local_directory']).resolve())
    assert data['requests']==220 and data['timings']['output_tokens']==120009 and data['wire_sha256']==ready['workload_sha256']
    profile=read(ROOT/'inputs-v10-tight220-cap180-20261205/profile.json');assert data['profile']==profile
    command=read(lane/'command.json');env=command['env']
    assert [env.get(k) for k in ['OSDI_SSD_CAP_GIB','OSDI_SSD_HIGH_GIB','OSDI_SSD_LOW_GIB']]==['180','140','96']
    actual=read(lane/'ready.json');outputs=read(lane/'outputs.json');drain=read(lane/'physical-drain.json')
    exits=read(lane/'rank-process-exit.json');assert set(exits['ranks'])==set(map(str,range(8))) and all(type(v.get('pid')) is int and v['pid']==actual['ranks'][r]['pid'] and v.get('live') is False for r,v in exits['ranks'].items())
    stage=read(receipt/'stages'/step['label']/'stage-status.json');assert stage['phase']=='complete' and stage['holder_restored']
    assert all(v['budget_pass'] and v['host_total_cap_bytes']==profile['host_cap_mib_per_rank']*1024**2 for v in actual['host'].values())
    pid0=actual['ranks']['0']['pid'];deletes=[];measure=[];errors=[];cleaner=[]
    for line in (lane/'rev18-ssd.jsonl').open():
        row=json.loads(line)
        if row.get('pid')!=pid0:continue
        if row.get('event')=='rev18_ssd_cleaner_deleted':deletes.extend(row['files'])
        if row.get('event')=='rev18_ssd_measure':measure.append(row)
        if row.get('event') in {'rev18_ssd_breach','rev18_ssd_measurement_error'}:errors.append(row)
        if row.get('event')=='rev18_ssd_cleaner_ready':cleaner.append(row)
    assert cleaner and all(r['high_bytes']==140*1024**3 and r['low_bytes']==96*1024**3 and r['ceiling_bytes']==180*1024**3 for r in cleaner)
    deleted=sum(r['bytes'] for r in deletes);ret_known=all('num_retractions' in r['meta'] for r in outputs.values())
    elapsed_ns=max(r['ended_mono_ns'] for r in outputs.values())-min(r['start_mono_ns'] for r in outputs.values())
    mechanism=dict(arm=arm,Full_only_ACK_and_census='not applicable' if arm!='full-v9' else 'pending',
        cleaner_owner_rank=0,cleaner_PIDs=[r['pid'] for r in cleaner],SSD_deleted_bytes=deleted,
        SSD_deleted_GB=deleted/1e9,SSD_deleted_files=len(deletes),SSD_deletion_records=deletes,
        SSD_peak_allocated_bytes=max((r['allocated_bytes'] for r in measure),default=None),SSD_errors=errors)
    server=(lane/'server.log').read_text(errors='replace')
    oom_lines=[line for line in server.splitlines() if 'cuda out of memory' in line.lower() or 'torch.OutOfMemoryError:' in line]
    mechanism['CUDA_OOM_witnesses']=oom_lines
    health=not errors and not data.get('ssd_errors') and not oom_lines
    if arm=='full-v9':
        from counter_report import report as counters
        from logical_ack_report import report as acks
        from full_v5_mechanism_report import report as v5_report, final_tick_report
        handoff=read(ready['ownership_handoff_receipt']);contract=read(handoff['observability_contract'])
        cr=counters(lane,contract);ack=acks(lane,Path(ready['source_local_directory']),actual,handoff['logical_event_reader'])
        write(out/'mechanism-and-log-counters.json',cr);write(out/'logical-four-component-ACK.json',ack)
        v5=v5_report(lane,Path(ready['source_local_directory']),actual,contract,read(ready['source_manifest']))
        from full_v9_timing_report import report as v6_timing_report
        v6=v6_timing_report(lane/'prefetch-timing.jsonl',actual)
        v5['full_v9_timing']=v6
        v5['validation_pass']=v5['validation_pass'] and v6['validation_pass']
        v5['summary']['validation_pass']=v5['validation_pass']
        v5['summary']['Full_v9_timing']=v6
        write(out/'full-v9-mechanisms.json',v5)
        end=max(r['ended_mono_ns'] for r in outputs.values());debt_pass=True
        tick=final_tick_report(lane/'prefetch-timing.jsonl',actual,drain,end)
        ticks=tick['by_rank'];tick_pass=tick['pass_']
        for rank in ticks:
            census=read(lane/f"full-v2-summary-{actual['ranks'][rank]['pid']}.json")
            valid=census['reason']=='quiescence_snapshot' and census['monotonic_ns']>=end and census['write_errors']==0 and census['compact_phase_records_pending']==0
            terminal=drain['ranks'][rank]['components']['serial_publication_debt']
            debt_pass&=valid and census['event_counts'].get('osdi_frontier_debt_lost',0)==0 and terminal['known'] and terminal['count']==0
        mechanism.update(Full_only_ACK_and_census='pass' if ack['pass_'] and not cr['summary_problems'] and tick_pass else 'fail',
            ACK_pass=ack['pass_'],census_problems=cr['summary_problems'],final_tick_by_rank=ticks,
            final_tick_coverage_complete=tick_pass,named_and_terminal_debt_zero=debt_pass,
            Full_v5_source_backed_mechanism_pass=v5['validation_pass'],Full_v5_summary=v5['summary'],
            groups=cr['groups'],limits=contract.get('limits',[]))
        health=health and ack['pass_'] and not cr['summary_problems'] and tick_pass and debt_pass
    metrics=data['timings'];next_arm=None
    conditions=dict(complete_local_archive_verified=True,original_SSE_clocks_DAG_and_exit_verified=True,physical_SSD_budget_healthy=health)
    if arm=='strong-gg':conditions.update(zero_retractions=ret_known and data['retractions']==0,actual_cleaner_deleted_positive=deleted>0)
    if arm=='full-v9':
        from experiment import locked_strong
        strong=locked_strong()
        assert strong['profile']==profile and strong['wire_sha256']==ready['workload_sha256']
        assert strong['gate']['pass_for_next_arm'] and strong['gate']['next_arm']=='full-v5'
        improvement=100*(metrics['output_tokens_per_makespan_s']/strong['metrics']['output_tokens_per_makespan_s']-1)
        conditions.update(zero_retractions=ret_known and data['retractions']==0,
            Full_original_ACK_and_complete_census=mechanism['Full_only_ACK_and_census']=='pass',
            Full_v5_source_backed_mechanisms=mechanism['Full_v5_source_backed_mechanism_pass'],
            named_and_terminal_debt_zero=mechanism['named_and_terminal_debt_zero'],
            final_tick_coverage_complete=tick_pass)
        mechanism['throughput_over_tight_Strong_percent']=improvement
        mechanism['SSD_vs_tight_Strong_reduction_percent']=100*(1-deleted/strong['SSD_deleted_bytes'])
        mechanism['latency_targets']={f'{key}_{quantile}':metrics[key][quantile]<strong['metrics'][key][quantile] for key in ['ttft','jct'] for quantile in ['p50_s','p95_s']}
    from cap180_gate import conditions as path2_conditions
    measurement=dict(retractions=data['retractions'] if ret_known else None,elapsed_ns=elapsed_ns,
        SSD_deleted_bytes=deleted,SSD_peak_bytes=mechanism['SSD_peak_allocated_bytes'],
        metrics=metrics,profile=profile,wire_sha256=ready['workload_sha256'])
    conditions=path2_conditions(arm,conditions,measurement,strong if arm=='full-v9' else None)
    if arm=='full-v9':
        mechanism['throughput_goal_at_least20percent_not_hard_gate']=elapsed_ns*6<=strong['elapsed_ns']*5
        mechanism['path2_hard_gate_definition']=dict(throughput='Full_ns*23<=Strong_ns*20',
            deletion='Full_delete<=2147483648 and Full_delete*10<=Strong_delete',
            latency='all TTFT/JCT P50/P95 strictly lower',peak='<=180GiB')
    gate=dict(experiment='full-v9-tight220-cap180',uniform_capacity=dict(cap=180,high=140,low=96),arm=arm,next_arm=next_arm,pass_for_next_arm=all(conditions.values()),conditions=conditions,
        wire_sha256=ready['workload_sha256'],elapsed_ns=elapsed_ns,SSD_deleted_bytes=deleted,
        stage_completed_even_if_performance_gate_failed=True,no_automatic_GPU_retry=True,
        automatic_next_arm_authorized=False,analysis_decision_required=True,epoch=time.time())
    result=dict(schema='tight220_one_arm_delivery_v1',arm=arm,run=plan['run'],node='224',
        wire_sha256=ready['workload_sha256'],profile=profile,metrics=metrics,elapsed_ns=elapsed_ns,
        retractions=data['retractions'] if ret_known else None,SSD_deleted_bytes=deleted,SSD_deleted_GB=deleted/1e9,
        SSD_peak_bytes=mechanism['SSD_peak_allocated_bytes'],original_archive=verified,gate=gate,
        actual_configuration=dict(command=command,ready=actual,capacity=read(lane/'TIGHT220_CAPACITY.json'),internal_Full_scheduler='AGED-SPF',CLI_schedule_policy='fcfs',aged_spf_alpha=int(env['OSDI_AGED_SPF_ALPHA']),scheduler_same_as_baselines=False),
        cache_tokens=data['cache_tokens'],queue_s=data['queue_s'],
        new_GPU_runs=1,output_tokens=120009,requests=220,epoch=time.time())
    write(out/'full-analysis.json',data);write(out/'MECHANISM_VALIDATION.json',mechanism);write(out/'GATE_RESULT.json',gate);write(out/'DELIVERY_RESULT.json',result)
    rows=[dict(method=arm,throughput_tok_s=metrics['output_tokens_per_makespan_s'],makespan_s=metrics['makespan_s'],
        ttft_p50_s=metrics['ttft']['p50_s'],ttft_p95_s=metrics['ttft']['p95_s'],jct_p50_s=metrics['jct']['p50_s'],jct_p95_s=metrics['jct']['p95_s'],
        retractions=result['retractions'],SSD_deleted_bytes=deleted,SSD_peak_bytes=mechanism['SSD_peak_allocated_bytes'],
        queue_mean_s=data['queue_s']['mean'],cache_device_tokens=data['cache_tokens']['device'],
        cache_host_tokens=data['cache_tokens']['host'],cache_SSD_tokens=data['cache_tokens']['storage'])]
    per=[]
    for rid,row in metrics['per_request'].items():
        output=outputs[rid];meta=output['meta'];cache=output.get('cache_tokens',{})
        # Missing tier metadata stays unknown rather than becoming a zero hit.
        per.append(dict(method=arm,rid=rid,**{k:v for k,v in row.items() if k!='chunk_gaps'},
            prompt_tokens=meta.get('prompt_tokens'),output_tokens=len(output['tokens']),
            queue_s=meta.get('queue_time'),retractions=meta.get('num_retractions'),
            cache_device_tokens=cache.get('device'),cache_host_tokens=cache.get('host'),cache_SSD_tokens=cache.get('storage'),
            SSE_sha256=output['sse_sha256'],**{'chunk_gaps_'+k:v for k,v in (row.get('chunk_gaps') or {}).items()}))
    branches=[dict(method=arm,rid=rid,**{k:v for k,v in row.items() if k!='dependencies'}) for rid,row in metrics['joins'].items()]
    for name,values in [('summary_metrics.csv',rows),('per_request_metrics.csv',per),('branch_join_metrics.csv',branches)]:
        with (out/name).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in values for k in row)));writer.writeheader();writer.writerows(values)
    print(json.dumps(dict(arm=arm,gate=gate,throughput=metrics['output_tokens_per_makespan_s'],SSD_deleted_GB=deleted/1e9),ensure_ascii=False))
    return 0 if gate['pass_for_next_arm'] else 2


if __name__=='__main__':raise SystemExit(main())
