"""Source-backed Full-v9 window/rearm observations; raw rows are not SSD hits."""
from collections import Counter
import json


def report(path, actual):
    pids={int(v['pid']):str(rank) for rank,v in actual['ranks'].items()}
    selected={r:[] for r in pids.values()};problems=[]
    events={'timing_startup','timing_window_skip','timing_candidate_outcome','timing_noop_rearmed','timing_issue','timing_tick_census'}
    with path.open() as f:
        for line in f:
            row=json.loads(line)
            if row.get('pid') in pids and row.get('event') in events:
                selected[pids[row['pid']]].append(row)
    summary={};identities={}
    for rank,rows in selected.items():
        counts=Counter(r['event'] for r in rows)
        startups=[r for r in rows if r['event']=='timing_startup']
        outcomes=[r for r in rows if r['event']=='timing_candidate_outcome']
        if not startups or any(r.get('policy')!='late' or r.get('window')!=2 for r in startups):
            problems.append(dict(rank=rank,reason='late_window_startup_missing_or_invalid'))
        for row in rows:
            event=row['event']
            if event=='timing_window_skip' and not (row.get('position',-1)>=2 and row.get('issued') is False):
                problems.append(dict(rank=rank,reason='invalid_deep_window_skip',row=row))
            if event in {'timing_candidate_outcome','timing_noop_rearmed'} and row.get('position') not in (0,1):
                problems.append(dict(rank=rank,reason='candidate_L3_outside_two_entry_window',row=row))
            if event=='timing_issue' and row.get('where')!='candidate':
                problems.append(dict(rank=rank,reason='unexpected_timing_policy_issue_site',row=row))
            if event=='timing_noop_rearmed' and row.get('previous_epochs')==row.get('current_epochs'):
                problems.append(dict(rank=rank,reason='rearm_without_local_epoch_change',row=row))
        if counts['timing_issue']!=len(outcomes):
            problems.append(dict(rank=rank,reason='issue_outcome_trace_incomplete'))
        identities[rank]=[(r['event'],r.get('rid'),r.get('attempt_id'),r.get('enqueue_epoch'),r.get('position'),r.get('noop'))
            for r in rows if r['event'] in {'timing_candidate_outcome','timing_noop_rearmed'}]
        censuses=[r for r in rows if r['event']=='timing_tick_census']
        aged=censuses[-1].get('aged_spf') if censuses else None
        numeric=['enqueue_calls','new_enqueues','retracted_enqueues','seq_now','reorder_calls','order_changes','tier0_observations','max_tier0','max_waiting']
        if not (isinstance(aged,dict) and aged.get('policy')=='AGED-SPF' and aged.get('alpha')==2048
                and all(type(aged.get(k)) is int and aged[k]>=0 for k in numeric)
                and aged['seq_now']==aged['new_enqueues']):
            problems.append(dict(rank=rank,reason='missing_or_invalid_aged_spf_census'))
        summary[rank]=dict(aged_spf=aged,current_pid=int(actual['ranks'][rank]['pid']),
            observed_policy_issues=counts['timing_issue'],observed_window_skips=counts['timing_window_skip'],
            observed_noop_outcomes=sum(r.get('noop') is True for r in outcomes),
            observed_epoch_rearms=counts['timing_noop_rearmed'])
    agreement=(set(selected)==set(map(str,range(8))) and len({json.dumps(v) for v in identities.values()})==1)
    if not agreement:problems.append(dict(reason='rank_window_rearm_identity_sequence_disagrees'))
    aged_agreement=len({json.dumps(v['aged_spf'],sort_keys=True) for v in summary.values()})==1
    if not aged_agreement:problems.append(dict(reason='replicated_aged_spf_counters_disagree'))
    return dict(aged_spf_counter_agreement=aged_agreement,schema='full_v9_timing_observation_v1',validation_pass=not problems,problems=problems,
        rank_agreement=agreement,summary=summary,ready_hold_enabled=False,
        units='Observed lifecycle rows per rank, not independent requests or physical SSD reads/hits/saved bytes.',
        limits=['Final tick/Host census completeness is separately mandatory in original QC.',
                'Only policy candidate issue sites are window observations; original native retry/ownership paths remain native-owned.',
                'AGED-SPF counters are per rank; summed Tier0 observations are not unique pinned requests or runtime saved. No wall-clock wait guarantee.',
                'Zero observed rearms is not evidence that an epoch-change opportunity occurred. No positive event quota is required.'])
