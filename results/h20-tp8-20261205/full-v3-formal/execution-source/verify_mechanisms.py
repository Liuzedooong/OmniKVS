"""Independent final ownership and diagnostic compression accounting."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def read(p):return json.loads(Path(p).read_text())


def main():
    ready=read(HERE/'bound-v01/READY.json');p=ready['plan'];s=p['steps'][0]
    receipt=ROOT/'receipts'/(p['run']+'--'+s['archive_snapshot']);lane=receipt/'runs'/p['run']/'full-replay'
    verified=read(receipt/'verified.json');assert verified['payload_verified']
    ranks=read(lane/'ready.json')['ranks'];pid_rank={int(v['pid']):str(k) for k,v in ranks.items()}
    drain=read(lane/'physical-drain.json');qc=read(HERE/'analysis/LOCAL_QC.json')
    assert qc['whole_archive_and_payloads_verified'] and not qc['log_counter_problems']
    inventory=defaultdict(lambda:defaultdict(Counter));times=defaultdict(lambda:defaultdict(dict))
    selected={'missing_suffix_admitted','missing_suffix_bound','missing_suffix_released','missing_suffix_promoted',
              'missing_suffix_finish_private','full_v2_restore_credit_parked','full_v2_restore_credit_reacquired','rev9_restore_abandoned'}
    for name in ['residency.jsonl','host-compression.jsonl']:
        for line in (lane/name).open():
            row=json.loads(line);rank=pid_rank.get(row.get('pid'));event=row.get('event')
            if rank is None or event not in selected:continue
            rid=row.get('rid');inventory[rank][event][rid]+=1
            if name=='residency.jsonl':times[rank][rid][event]=row.get('wall_ns')
    lifecycle=[];credits=[];debt=[]
    for rank in map(str,range(8)):
        inv=inventory[rank];a=inv['missing_suffix_admitted'];b=inv['missing_suffix_bound']
        r=inv['missing_suffix_released'];pr=inv['missing_suffix_promoted'];f=inv['missing_suffix_finish_private']
        lives=[]
        for rid in a:
            ts=times[rank][rid];begin=ts.get('missing_suffix_admitted');end=ts.get('missing_suffix_released') or ts.get('missing_suffix_promoted')
            lives.append(dict(rid=rid,seconds=(end-begin)/1e9 if begin and end else None,
                              natural_released=r[rid]==1,promoted=pr[rid]))
        lifecycle.append(dict(rank=int(rank),admitted=sum(a.values()),bound=sum(b.values()),released=sum(r.values()),
             promoted=sum(pr.values()),natural_policy=sum(f.values()),unique_RIDs=sorted(a),lifecycles=lives,
             identity_conserved=a==b==r+pr,no_short_promotion=sum(pr.values())==0,
             each_natural_release_once=all(v==1 for v in r.values())))
        parked=inv['full_v2_restore_credit_parked'];reacquired=inv['full_v2_restore_credit_reacquired'];abandoned=inv['rev9_restore_abandoned']
        credits.append(dict(rank=int(rank),parked=sum(parked.values()),reacquired=sum(reacquired.values()),
             abandoned=sum(abandoned.values()),differences={str(k):parked[k]-reacquired[k] for k in parked.keys()|reacquired.keys() if parked[k]!=reacquired[k]},
             difference_equals_recorded_cancellations=all(parked[k]-reacquired[k]==abandoned[k] for k in parked.keys()|reacquired.keys()|abandoned.keys())))
        pid=ranks[rank]['pid'];census=read(lane/f'full-v2-summary-{pid}.json');dc=drain['ranks'][rank]
        complete=(census['reason']=='quiescence_snapshot' and census['write_errors']==0 and census['compact_phase_records_pending']==0
                  and census['monotonic_ns']>=max(v['ended_mono_ns'] for v in read(lane/'outputs.json').values()))
        assert complete and 'rev15_observability' in census['scope']
        debt.append(dict(rank=int(rank),complete_Host_writer_census=True,
             osdi_frontier_debt_lost_emissions=census['event_counts'].get('osdi_frontier_debt_lost',0),
             terminal_serial_publication_debt=dc['components']['serial_publication_debt'],
             terminal_restore=dc['detail']['restore_memory'],terminal_gpu_slab=dc['detail']['pipeline_snapshot']['gpu_temp']))
    # Bind the unchanged source emitter and trace hook to the original audited scope.
    old_manifest=read(ROOT/'SOURCE_V07_FULL_V2_MANIFEST.json');new_manifest=read(ROOT/'SOURCE_V08_FULL_V3_MANIFEST.json')
    relevant=[name for name in old_manifest['files'] if name.endswith(('frontier.py','rev15_observability.py','full_v2_trace.py','full_v2_trace_format.py'))]
    unchanged={name:old_manifest['files'][name]==new_manifest['files'].get(name) for name in relevant}
    assert relevant and all(unchanged.values())
    ticks={rank:dict(raw=Counter(),suppressed=Counter(),final_census=None,last_census=None,summary_count=0) for rank in map(str,range(8))}
    events={'timing_adder_break','timing_head_bypass_opportunity'}
    for line in (lane/'prefetch-timing.jsonl').open():
        row=json.loads(line);rank=pid_rank.get(row.get('pid'));event=row.get('event')
        if rank is None:continue
        if event in events:ticks[rank]['raw'][event]+=1
        elif event=='timing_tick_repeats':ticks[rank]['suppressed'][row['source_event']]+=row['suppressed_count']
        elif event=='timing_tick_census':
            ticks[rank]['summary_count']+=1;ticks[rank]['last_census']=row
            if row.get('complete'):ticks[rank]['final_census']=row
    for row in ticks.values():
        row['raw']=dict(row['raw']);row['suppressed']=dict(row['suppressed'])
        row['observed_prefix_counts']={e:row['raw'].get(e,0)+row['suppressed'].get(e,0) for e in events}
        final=row['final_census'];row['complete']=bool(final and final['pending_suppressed']==0 and final['write_errors']==0
             and final['observed_counts']==row['observed_prefix_counts'])
        row['unknown_tail_after_last_census']=not row['complete']
    result=dict(schema='Full_v3_ownership_and_tick_accounting_v1',source_archive_sha256=ready['source_archive_sha256'],
       original_archive_sha256=verified['sha256'],rolling_by_rank=lifecycle,credits_by_rank=credits,
       debt_by_rank=debt,debt_emitter_and_hook_unchanged_from_audited_v2=unchanged,
       zero_frontier_debt_lost_emissions=all(d['osdi_frontier_debt_lost_emissions']==0 for d in debt),
       zero_terminal_debt=all(d['terminal_serial_publication_debt']['known'] and d['terminal_serial_publication_debt']['count']==0 for d in debt),
       tick_diagnostics_by_rank=ticks,
       limits=['Zero debt_lost is a named-emitter and terminal-debt claim, not zero debt creation.',
               'Generic fallback has no universal counter and is not asserted zero.',
               'Diagnostic compressed count has an unknown tail without complete final census.',
               'Lifecycle and credit differences are per PID/RID; do not infer a leak from subtraction alone.'])
    (HERE/'analysis/MECHANISM_VALIDATION.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['zero_frontier_debt_lost_emissions','zero_terminal_debt']}))
    print(json.dumps(lifecycle,ensure_ascii=False))


if __name__=='__main__':main()
