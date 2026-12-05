"""Exact current-PID Full-v8 lifecycle observations, not inferred SSD benefits."""
from collections import Counter
import json


def report(path, actual):
    pids={int(v['pid']):str(rank) for rank,v in actual['ranks'].items()}
    selected={r:[] for r in pids.values()};problems=[]
    events={'timing_startup','timing_window_skip','timing_window_boundary','timing_candidate_skip',
            'timing_candidate_outcome','timing_noop_rearmed','timing_issue','timing_outside_gpu_fit',
            'timing_hard_sweep_set','timing_hard_sweep_reopened','timing_shadow_eligible','timing_backfill_admitted'}
    with path.open() as f:
        for line in f:
            row=json.loads(line)
            if row.get('pid') in pids and row.get('event') in events:selected[pids[row['pid']]].append(row)
    summary={};identities={}
    for rank,rows in selected.items():
        counts=Counter(r['event'] for r in rows);startups=[r for r in rows if r['event']=='timing_startup']
        outcomes=[r for r in rows if r['event']=='timing_candidate_outcome']
        if not startups or any(r.get('policy')!='late' or r.get('window')!=4 or r.get('outside_limit')!=2 for r in startups):
            problems.append(dict(rank=rank,reason='late_window4_outside2_startup_missing_or_invalid'))
        for row in rows:
            event=row['event'];position=row.get('position',-1);valid=True
            if event=='timing_window_skip':valid=position>=4 and row.get('window')==4 and row.get('reason')=='window_skip'
            elif event=='timing_window_boundary':valid=position>=4 and row.get('window')==4 and row.get('reason')=='nonbackfill'
            elif event=='timing_candidate_skip':valid=position>=4 and row.get('reason') in {'gpu_fit_skip','outside_limit_skip'} and row.get('soft_wait') is False
            elif event=='timing_candidate_outcome':
                valid=isinstance(position,int) and position>=0
                if position>=4:
                    valid=valid and row.get('outside') is True and row.get('backfill') is True and row.get('chunked_active') is False and 0<=row.get('outside_owned',-1)<=2 and 0<row.get('gpu_need_tokens',0)<=row.get('gpu_room_tokens',-1)
            elif event=='timing_noop_rearmed':valid=position in range(4) and row.get('previous_epochs')!=row.get('current_epochs')
            elif event=='timing_issue':valid=row.get('where')=='candidate'
            elif event=='timing_outside_gpu_fit':
                valid=position>=4 and row.get('backfill') is True and row.get('chunked_active') is False
                if row.get('allowed') is True:valid=valid and 0<row.get('gpu_need_tokens',0)<=row.get('gpu_room_tokens',-1)
            elif event=='timing_hard_sweep_set':valid=row.get('soft_wait') is False and row.get('hard_wait') is True and row.get('window')==4
            elif event=='timing_shadow_eligible':
                valid=row.get('deterministic_output') is True and row.get('chunked_active') is False and 0<row.get('remaining_output',0)<=int(row.get('shadow_steps',0)*.8) and 0<row.get('gpu_need_tokens',0)<=row.get('gpu_room_tokens',-1)
            elif event=='timing_backfill_admitted' and row.get('shadow') is True:
                valid=0<row.get('remaining_output',0)<=int(row.get('shadow_steps',0)*.8)
            if not valid:problems.append(dict(rank=rank,reason='invalid_'+event,row=row))
        if counts['timing_issue']!=len(outcomes):problems.append(dict(rank=rank,reason='issue_outcome_trace_incomplete'))
        identities[rank]=[(r['event'],r.get('rid'),r.get('attempt_id'),r.get('enqueue_epoch'),r.get('position'),r.get('noop'),r.get('shadow'))
            for r in rows if r['event'] in {'timing_candidate_outcome','timing_noop_rearmed','timing_backfill_admitted'}]
        admitted=[r for r in rows if r['event']=='timing_backfill_admitted']
        summary[rank]=dict(current_pid=int(actual['ranks'][rank]['pid']),exact_observed_event_rows=dict(counts),
            observed_policy_issues=counts['timing_issue'],observed_window_skips=counts['timing_window_skip'],
            observed_noop_outcomes=sum(r.get('noop') is True for r in outcomes),observed_epoch_rearms=counts['timing_noop_rearmed'],
            skip_reasons=dict(Counter(r.get('reason') for r in rows if r['event'] in {'timing_candidate_skip','timing_window_skip','timing_window_boundary'})),
            outside_gpu_fit_passes=sum(r.get('allowed') is True for r in rows if r['event']=='timing_outside_gpu_fit'),
            outside_gpu_fit_rejections=sum(r.get('allowed') is False for r in rows if r['event']=='timing_outside_gpu_fit'),
            max_observed_outside_owned=max([r.get('outside_owned',0) for r in outcomes]+[0]),
            observed_outside_admissions=sum(r.get('position',-1)>=4 for r in admitted),
            observed_shadow_admissions=sum(r.get('shadow') is True for r in admitted),
            distinct_shadow_request_attempts=len({(r.get('rid'),r.get('attempt_id')) for r in admitted if r.get('shadow') is True}))
    agreement=set(selected)==set(map(str,range(8))) and len({json.dumps(v) for v in identities.values()})==1
    if not agreement:problems.append(dict(reason='rank_candidate_rearm_admission_identity_sequence_disagrees'))
    return dict(schema='full_v8_timing_observation_v1',validation_pass=not problems,problems=problems,
        rank_agreement=agreement,summary=summary,ready_hold_enabled=False,
        units='Per-rank exact observed lifecycle rows. TP8 repetitions are never added as independent requests or SSD hits/savings.',
        limits=['Final tick/Host census completeness is separately mandatory in original QC.',
                'A source/CPU reachable branch is not proof of triggering in this measurement; zero observed events impose no positive quota.',
                'Window skip rows are first-skip lifecycle marks; GPU-fit/active-limit decisions and hard-sweep marks are exact emitted decisions.',
                'Shadow eligibility is distinct from native admission; neither establishes causal runtime savings or zero head delay.'])
