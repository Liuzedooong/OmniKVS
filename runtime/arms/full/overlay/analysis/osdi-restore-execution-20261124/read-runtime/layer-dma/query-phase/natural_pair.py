"""Audit natural query workspace retirement and complete compact-source use against n4."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from natural_preflight import HERE, matched, read

EXPERIMENT = HERE.parents[2]
SOURCE = EXPERIMENT.parent/'osdi-natural-agent-critical-path-20261124'
sys.path[:0] = [str(EXPERIMENT/'full-budget'),str(HERE.parent/'natural'),str(HERE.parent/'service'),str(SOURCE)]
from complete_turns import inspect as complete_turns
from promotion_service import AUDITED, distributions, document, require, verified_path
from paired_service import request
from transport_intervals import matched_peer
from capacity_survey import optional_fit
from layer_dma_plan import FRAME_BYTES, LAYERS, align, debit_bytes, payload_bytes


AUTH='missing_suffix_authenticated'
TERMINAL='missing_suffix_slab_released'
TRIM='missing_suffix_prefill_workspace_returned'
GG_FULL='missing_suffix_gg_full_'
DMA='missing_suffix_dma_'
GRAPH='missing_suffix_decode_graph_replay'
PROMOTE='missing_suffix_promoted'
PROMOTE_AVOID='missing_suffix_promotion_avoided_eviction'
SECOND=10**9
DUMMY='startup-dummy-layer-dma'
NATIVE=SOURCE/'grid-natural-native-union-v2-audit.json'
FIXTURE=EXPERIMENT/'full-budget/window-next-turn.json'


def same_trace(run,audit_path):
    raw=audit_path.read_bytes()
    audit=json.loads(raw)
    require(audit['status'] in AUDITED and audit['arm']=='frontier' and (run/'arm-drained').exists(),
            'expected fully audited natural service')
    rows=audit['requests']
    require(sorted(rows)==audit['clock']['completed_target_keys'],'missing drained request records')
    sessions={k:document(run,audit,f'sessions/{k}.json') for k in rows}
    require(all(rows[k]['rid']==s['rid'] and rows[k]['output_sha256']==s['output_sha256'] and s['sse_done']
                and rows[k]['gpu']['gpu_prefill_steps']>0 and rows[k]['gpu']['request_inclusive_gpu_prefill_ms']>0
                for k,s in sessions.items()),'missing actual prefill CUDA, request ID or complete SSE')
    by_rid={r['rid']:k for k,r in rows.items()}
    require(len(by_rid)==len(rows),'reused request id')
    events=defaultdict(list)
    warm=[]
    with verified_path(run,audit,'residency.jsonl').open() as fd:
        for line in fd:
            e=json.loads(line)
            if e.get('rid')==DUMMY:
                if e['event']==DMA+'startup_prewarmer':
                    warm.append(e)
                continue
            if e.get('rid') in by_rid:
                events[by_rid[e['rid']]].append(e)
    startup=read(run/'dma-startup-budget.json')
    require(warm==[startup['startup']] and startup['graph_bytes']+startup['additional_device_bytes_at_fences']
            <=startup['common_graph_and_warm_limit_bytes'] and warm[0]['host_pointer_returned_bytes']==4096
            and warm[0]['returned_host_bytes']==warm[0]['host_loan_bytes']
            and warm[0]['returned_gg_bytes']==warm[0]['gg_work_bytes']+warm[0]['gg_staging_bytes']
            and warm[0]['native_pages_added']==0,'different physical startup or unreturned loan')
    return dict(run=run,audit=audit,sessions=sessions,events=events,startup=startup,sha=sha256(raw).hexdigest(),
                turns=complete_turns(run,SOURCE,audit_path))


def group(events,event):
    return [e for e in events if e['event']==event]


def episode_metrics(auth,end,events,episode):
    proof=episode['proof']
    rid=auth['rid']
    require(auth['slab_lease_id']==end['lease_id'] and auth['no_extra_full_slots']
            and proof['verified'] and proof['tier']=='MappedMissingSuffix'
            and proof['digest']==sha256(auth['anchor_hash'].encode()).hexdigest()
            and proof['slab_lease_bytes']==auth['slab_lease_bytes']
            and proof['mapped_host_tokens']==auth['missing_tokens']
            and end['slab']['quarantined_leases']==0,'not a verified primary owner '+rid)
    prefill=episode['first_launch_wall_ns']
    require(auth['wall_ns']<=prefill<end['wall_ns'],'owner did not cover real prefill')
    main=auth['slab_lease_bytes']
    regular=auth['gg_frame_bound_bytes']
    pages=auth['missing_pages']
    cap=auth['slab']['capacity_bytes']
    require(pages>0 and pages*256==auth['missing_tokens'] and cap==448*2**20,'workspace geometry drift')
    trim=group(events,TRIM)
    require(len(trim)<=1,'more than one trim for a primary owner')
    if trim:
        t,=trim
        wanted=align(auth['partial_output_bytes'])+align(auth['merge_lse_bytes'])-40960
        require(t['lease_id']==auth['slab_lease_id'] and t['previous_gg_bytes']==main
                and t['freed_gg_bytes']==wanted>0 and t['decode_gg_bytes']==main-wanted
                and t['one_query_bytes']==40960 and prefill<t['wall_ns']<end['wall_ns'],
                'phase return is outside the verified owner')
    steps=proof['actual_attention_calls']['decode']
    require(steps%LAYERS==0,'missing-suffix graph did not use the full attention stack')
    steps//=LAYERS
    samples=group(events,GRAPH)
    for e in samples:
        require(e['layer_calls']==LAYERS and e['missing_tokens']==pages*256
                and e['unchanged_gdn_graph'] and 0<e['batch_size']<=e['graph_batch_size']
                and e['step']<=steps,'decode sample does not match the actual owner')
    full,rolling=group(events,GG_FULL+'leased'),group(events,DMA+'leased')
    require(len(full)+len(rolling)<=1,'overlapping full/double source')
    charge_full=2*pages*FRAME_BYTES+align(2*pages*8)
    charge_double=debit_bytes(pages)
    resident_steps=0
    path='mapped'
    transport=None
    if full or rolling:
        loan,=full or rolling
        path='full' if full else 'double'
        returned,=group(events,(GG_FULL if full else DMA)+'released')
        charge=charge_full if full else charge_double
        require(loan['lease_id']==returned['lease_id']
                and loan['primary_lease_id']==returned['primary_lease_id']==auth['slab_lease_id']
                and loan['staging_bytes']==charge and loan['native_pages_added']==0
                and loan['host_pointer_lease_id'] is not None and loan['host_pointer_charged_bytes']==4096
                and loan['slab']['capacity_bytes']==cap and loan['slab']['largest_free_block']>=regular
                and prefill<=loan['wall_ns']<=returned['wall_ns']<=end['wall_ns']
                and (not trim or trim[0]['wall_ns']<=loan['wall_ns'])
                and returned['last_copy_seen'] and 0<returned['steps']<=steps and returned['layers']==LAYERS*returned['steps']
                and any(s['wall_ns']>=loan['wall_ns'] for s in samples),'unverified actual transport or physical loan')
        if full:
            require(loan['frame_bytes']==returned['copy_bytes_once']==2*pages*FRAME_BYTES
                    and returned['returned_host_pointer_bytes']==4096,'whole source was not restored once')
            copied=returned['copy_bytes_once']
        else:
            require(loan['ordinary_frame_bytes']==regular and loan['host_pointer_lease_id']==returned['host_pointer_lease_id']
                    and returned['host_pointer_returned_bytes']==4096
                    and loan['copy_payload_per_layer']==payload_bytes(pages)
                    and returned['payload_bytes']==returned['layers']*payload_bytes(pages),'rolling source byte/lifetime drift')
            copied=returned['payload_bytes']
        resident_steps=returned['steps']
        transport=dict(loan=loan,returned=returned,copied_bytes=copied)
    promoted=group(events,PROMOTE)
    for e in promoted:
        require(e['free_before_promotion']>=e['restored_tokens']+e['observed_native_growth_reserve_tokens']
                and e['restored_tokens']==proof['promoted_native_full_tokens'],'promotion used more than true free FULL')
    after=trim[0]['decode_gg_bytes'] if trim else main
    room=dict(cap=cap,primary=main,decode_primary=after,regular=regular,
              double_charge=charge_double,full_charge=charge_full,
              old_double_arithmetic_fits=main+regular+charge_double<=cap,
              old_double_fits_at_auth=optional_fit(auth['slab'],charge_double,regular),
              old_full_arithmetic_fits=main+regular+charge_full<=cap,
              old_full_fits_at_auth=optional_fit(auth['slab'],charge_full,regular),
              new_full_arithmetic_fits=after+regular+charge_full<=cap)
    category=('full_was_feasible_at_auth' if room['old_full_fits_at_auth'] is True else
              'full_requires_return_by_bytes' if not room['old_full_arithmetic_fits'] else
              'full_fit_before_return_unproven') if full else (
              'double_requires_return_by_bytes' if rolling and not room['old_double_arithmetic_fits'] else path)
    return dict(lease=auth['slab_lease_id'],attempt=episode['attempt'],signed_source=proof['digest'],
                prefill_start=episode['cached_start'],route=path,eligibility_category=category,phase='trimmed' if trim else 'fixed',
                gg=room,trim=trim,transport=transport,authenticated=auth,release=end,
                after_trim_regular_wait=proof['same_slab_GG_wait'],
                actual_decode_steps=steps,actual_full_source_steps=resident_steps if full else 0,
                actual_double_slot_steps=resident_steps if rolling else 0,unassigned_mapped_or_eager_steps=steps-resident_steps,
                graph_samples=samples,fallback=group(events,GG_FULL+'deferred')+group(events,DMA+'mapped_fallback'),
                native_promotion=promoted,native_promotion_deferred=group(events,PROMOTE_AVOID),
                native_retreat=proof['head_retreat'])


def owners(arm,candidate):
    out={}
    for key,events in arm['events'].items():
        proof=[ep for ep in arm['audit']['requests'][key]['gpu']['prefill_source_by_attempt']
               if ep['proof']['tier']=='MappedMissingSuffix']
        opens=group(events,AUTH)
        closes={e['lease_id']:e for e in group(events,TERMINAL)}
        require(len(opens)==len(closes)==len(proof),'unmatched GPU owner '+key)
        for a,ep in zip(opens,proof,strict=True):
            z=closes[a['slab_lease_id']]
            window=[e for e in events if a['wall_ns']<=e['wall_ns']<=z['wall_ns']]
            # Promotion is reported after source release, in the same synchronous call.
            window.extend(e for e in group(events,PROMOTE) if z['wall_ns']<=e['wall_ns']
                          and e['wall_ns']-e['promotion_host_elapsed_ns']<=z['wall_ns'])
            row=episode_metrics(a,z,window,ep)
            require(candidate or row['phase']=='fixed' and row['route']!='full','n4 unexpectedly changed phase')
            out.setdefault(key,[]).append(row)
    return out


def observations(arm,episodes):
    by_rid={r['rid']:k for k,r in arm['sessions'].items()}
    pid=document(arm['run'],arm['audit'],'ready.json')['wave']['pid']
    keys={arm['sessions'][k]['rid'].encode() for k in episodes}
    cohorts=defaultdict(list)
    native_free=[]
    with verified_path(arm['run'],arm['audit'],'host-compression.jsonl').open('rb') as fd:
        for line in fd:
            if b'"hq_allocator_free"' in line or b'"hq_native_evict_for_alloc"' in line:
                e=json.loads(line)
                if e['pid']==pid:
                    native_free.append(e)
                continue
            if b'"osdi_weka_native_snapshot"' not in line or not any(r in line for r in keys):
                continue
            e=json.loads(line)
            if e['pid']!=pid or e['sample_kind']!='launch' or e['forward_mode']!='2':
                continue
            issued={by_rid[v['rid']]:v['output_done'] for v in e['issued'] if v['rid'] in by_rid}
            wall=round(e['time_unix']*SECOND)
            for k in issued.keys()&episodes.keys():
                cohorts[k].append(dict(wall=wall,issued=issued))
    host_eviction=[]
    with verified_path(arm['run'],arm['audit'],'placement-policy.jsonl').open('rb') as fd:
        for line in fd:
            if b'"osdi_placement_native_host_eviction"' in line:
                e=json.loads(line)
                if e['pid']==pid:
                    host_eviction.append(e)
    for key,grouped in episodes.items():
        for q in grouped:
            lo,hi=q['authenticated']['wall_ns'],q['release']['wall_ns']
            q['actual_decode_batches_sampled']=[s for s in cohorts[key] if lo<=s['wall']<=hi]
            frees=[s for s in native_free if lo<=round(s['time_unix']*SECOND)<=hi]
            outside_gg_contemporaneous_host=[s for s in host_eviction if lo<=s['time_unix_ns']<=hi]
            q['contemporaneous_ordinary_returns'] = dict(
                device_full_tokens=sum(s['returned'] for s in frees
                    if s['event']=='hq_allocator_free' and s['component']=='full'),
                device_allocator_reclaim_calls=sum(s['event']=='hq_native_evict_for_alloc' for s in frees),
                host_eviction_calls=len(outside_gg_contemporaneous_host),
                reported_host_freed_by_component=dict(sum_counts(outside_gg_contemporaneous_host)))
            q['native_retreat_device_victims']=arm['audit']['requests'][key].get('retreated_edge_physical_evictions',[])


def sum_counts(evictions):
    totals=Counter()
    for event in evictions:
        totals[str(event['component'])]+=event['freed_count']
    return totals


def time_window(episode):
    if episode['transport']:
        t=episode['transport']
        return t['loan']['wall_ns'],t['returned']['wall_ns'],episode
    s=episode['graph_samples']
    lo=s[0]['wall_ns'] if s else episode['authenticated']['wall_ns']
    return lo,episode['release']['wall_ns'],episode


def flow_pairs(key, a,b,ep_a,ep_b):
    """Only use peers actually issued with the target in both observations."""
    result=[]
    for x,y in zip(ep_a,ep_b):
        if x['signed_source']!=y['signed_source'] or x['prefill_start']!=y['prefill_start']:
            continue
        cohort=lambda ep:{tuple(sorted(set(s['issued'])-{key})) for s in ep['actual_decode_batches_sampled']
                          if len(s['issued'])==3 and key in s['issued']}
        for peers in sorted(cohort(x)&cohort(y)):
            all_keys=(key,*peers)
            full_flow_finish=[]
            for arm in (a,b):
                r=arm['sessions']
                focal=r[key]
                wire=focal['wire_monotonic_ns']
                latest=max(r[p]['token_progress'][-1][1] for p in all_keys)
                full_flow_finish.append((latest-wire)/SECOND)
            progress=[]
            for p in peers:
                raw=[g['sessions'][p] for g in (a,b)]
                if raw[0]['output_ids']==raw[1]['output_ids']:
                    pair=matched_peer(raw,[time_window(x),time_window(y)],p)
                    if pair:
                        progress.append(pair)
            result.append(dict(peers=peers,episodes=[x['attempt'],y['attempt']],
                first_observed_issued_ordinals=[next(s['issued'] for s in ep['actual_decode_batches_sampled']
                    if set(s['issued'])==set(all_keys)) for ep in (x,y)],
                last_token_from_focal_wire_s=full_flow_finish,matched_peer_ordinals=progress,
                output_id_matches_by_request={p:a['sessions'][p]['output_ids']==b['sessions'][p]['output_ids'] for p in all_keys}))
    return result


def summarize(a,b):
    """Reuse the frozen full native serving reference and existing strict request summaries."""
    raw=NATIVE.read_bytes()
    contract=read(FIXTURE)
    require(sha256(raw).hexdigest()==contract['source_native_audit_sha256'],
            'frozen native reference changed')
    strong=json.loads(raw)['requests']
    old,new=(g['audit']['requests'] for g in (a,b))
    keys=sorted(old.keys()&new.keys())
    require(keys,'empty paired requests')
    pairs={}
    for k in keys:
        rt,ct=(g['sessions'][k] for g in (a,b))
        n=strong[k]
        require(all(rt[f]==ct[f] for f in ('rid','input_sha256','payload_sha256'))
                and len(rt['output_ids'])==len(ct['output_ids'])==n['output_tokens'],'wire/output-budget drift')
        pairs[k]=dict(n4_and_candidate=[request(old[k],rt),request(new[k],ct)],ids_exact=rt['output_ids']==ct['output_ids'],
                      same_native_work=[r['baseline_prefill_equal'] for r in (old[k],new[k])],
                      strong_native=dict(identical_output=[q['relative_output_equal'] for q in (old[k],new[k])],
                        ttft_s=n['ttft_ns']/SECOND,jct_s=n['jct_ns']/SECOND,prefill_tokens=n['actual_prefill_tokens'],
                        sse_p95_s=n['full_flow_p95_gap_s'],sse_max_s=n['full_flow_max_gap_s'],endpoint=n['first_endpoint']))
    common_turns={}
    at,bt=(x['turns']['complete_turns'] for x in (a,b))
    for k in sorted(at.keys()&bt.keys()):
        ov,nv=at[k],bt[k]
        require(ov['last']==nv['last'] and ov['native_jct_s']==nv['native_jct_s'],'turn denominator changed')
        common_turns[k]=dict(strong_native_s=ov['native_jct_s'],n4_s=ov['current_jct_s'],candidate_s=nv['current_jct_s'],
                             inference_calls=[ov['inference_calls'],nv['inference_calls']])
    exact=[k for k in keys if pairs[k]['ids_exact']]
    native_distributions = {k:strong[k]|dict(flow_p95_gap_s=strong[k]['full_flow_p95_gap_s'],
                                             flow_max_gap_s=strong[k]['full_flow_max_gap_s']) for k in keys}
    return dict(shared=len(keys),ids_exact=len(exact),requests=pairs,unique=[sorted(set(r)-set(keys)) for r in (old,new)],
                distributions=[distributions(r,keys) for r in (old,new)],
                strong_native_distributions=distributions(native_distributions,keys),
                equal_output_distributions=[distributions(r,exact) if exact else None for r in (old,new)],
                complete_common_turns=common_turns,complete_roots=[g['turns']['complete_roots_s'] for g in (a,b)],
                common_prefill=[sum(r[k]['gpu']['observed_prefill_tokens'] for k in keys) for r in (old,new)])


def compare(a,b,cpu):
    live=matched(a['run'],b['run'])
    require(live['source_sha256']==cpu['source_sha256'] and live['candidate_adapter_sha256']==cpu['candidate_adapter_sha256']
            and a['audit']['runtime']==b['audit']['runtime']
            and a['audit']['window_contract_sha256']==b['audit']['window_contract_sha256'],
            'live worker or replay differs from CPU acceptance')
    fields=('original_bytes','allocated_gg_bytes','charged_graph_growth','graph_limit_bytes')
    budgets=[{k:g['audit']['graph_physical_budget'][k] for k in fields} for g in (a,b)]
    require(budgets[0]==budgets[1],'observed graph, GG or total HBM differ')
    old,new=owners(a,False),owners(b,True)
    observations(a,old)
    observations(b,new)
    old_runs,new_runs=[sorted(x,key=lambda k:g['sessions'][k]['wire_monotonic_ns']) for x,g in ((old,a),(new,b))]
    flows={k:flow_pairs(k,a,b,old[k],new[k]) for k in old.keys()&new.keys()}
    actual=Counter((q['phase'],q['route'],q['eligibility_category']) for e in new.values() for q in e)
    return dict(status='QUERY_PHASE_NATURAL_ACCOUNTED',strict_audit_sha256=[a['sha'],b['sha']],
                budgets=budgets[0],n4_owners=old,candidate_owners=new,
                actual_routes=[dict(phase=t[0],route=t[1],eligibility=t[2],count=n) for t,n in sorted(actual.items())],
                n4_owning_requests=old_runs,candidate_owning_requests=new_runs,
                actual_common_three_flow=flows,service=summarize(a,b),
                scope='Whole native history is an already audited reference. Contemporaneous evictions alone establish no causal debit.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n4',type=Path)
    parser.add_argument('n4_audit',type=Path)
    parser.add_argument('--candidate',type=Path)
    parser.add_argument('--candidate-audit',type=Path)
    parser.add_argument('--cpu-preflight',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    n4=same_trace(args.n4,args.n4_audit)
    if args.candidate:
        result=compare(n4,same_trace(args.candidate,args.candidate_audit),read(args.cpu_preflight))
    else:
        led=owners(n4,False)
        observations(n4,led)
        result=dict(status='N4_QUERY_PHASE_AUDITOR_CPU_PASS',n4=led,strict_audit_sha256=n4['sha'])
    result['analysis_sha256']=sha256(Path(__file__).read_bytes()).hexdigest()
    with args.out.open('x') as fd:
        json.dump(result,fd,indent=2)
        fd.write('\n')
    print(result['status'])
