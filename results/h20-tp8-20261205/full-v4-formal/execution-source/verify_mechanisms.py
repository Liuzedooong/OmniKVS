"""Independent accounting on the complete, verified original Full-v4 payload."""
import ast
from collections import Counter, defaultdict
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TICK_EVENTS = {'timing_adder_break', 'timing_head_bypass_opportunity'}


def read(p):
    return json.loads(Path(p).read_text())


def function_ast(p, name):
    nodes = [n for n in ast.parse(p.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(nodes) == 1
    return ast.dump(nodes[0], include_attributes=False)


def main():
    ready = read(HERE/'bound-v01/READY.json'); plan = ready['plan']; step = plan['steps'][0]
    receipt = ROOT/'receipts'/(plan['run']+'--'+step['archive_snapshot'])
    lane = receipt/'runs'/plan['run']/'full-replay'
    verified = read(receipt/'verified.json'); qc = read(HERE/'analysis/LOCAL_QC.json')
    assert verified['payload_verified'] and qc['whole_archive_and_payloads_verified']
    assert not qc['log_counter_problems']
    ranks = read(lane/'ready.json')['ranks']; pid_rank = {int(v['pid']): str(k) for k,v in ranks.items()}
    assert set(ranks) == set(map(str, range(8)))
    drain = read(lane/'physical-drain.json')
    outputs = read(lane/'outputs.json'); end = max(v['ended_mono_ns'] for v in outputs.values())
    inventory = defaultdict(lambda: defaultdict(Counter))
    times = defaultdict(lambda: defaultdict(dict))
    selected = {'missing_suffix_admitted', 'missing_suffix_bound', 'missing_suffix_released',
        'missing_suffix_promoted', 'missing_suffix_finish_private', 'full_v2_restore_credit_parked',
        'full_v2_restore_credit_reacquired', 'rev9_restore_abandoned'}
    ticks = {r: dict(raw=Counter(), suppressed=Counter(), last_census=None, summary_count=0,
                       maximum_trace_sequence=0, last_non_census_monotonic_ns=0) for r in ranks}
    rolling = defaultdict(list); drains = defaultdict(list); bypass = defaultdict(list)
    excluded_followers = defaultdict(list); mixed_batches = defaultdict(Counter)
    graph_rejects = defaultdict(list); startups = defaultdict(list)
    timing_events = defaultdict(Counter); issue_sites = defaultdict(Counter); rolling_reasons = defaultdict(Counter)
    for name in ['residency.jsonl', 'host-compression.jsonl', 'prefetch-timing.jsonl']:
        with (lane/name).open() as stream:
            for line in stream:
                row = json.loads(line); rank = pid_rank.get(row.get('pid')); event = row.get('event')
                if rank is None:
                    continue
                rid = row.get('rid')
                if event in selected:
                    inventory[rank][event][rid] += 1
                    if name == 'residency.jsonl':
                        times[rank][rid][event] = row.get('wall_ns')
                if name == 'residency.jsonl':
                    if event == 'full_v2_rolling_shape_eligible': rolling[rank].append(row)
                    if event == 'mixed_page_decode_step': mixed_batches[rank][row['rows']] += 1
                    if row.get('reason') == 'full_v2_eager_graph_break_cost': graph_rejects[rank].append(row)
                    if event == 'missing_suffix_ceiling_deferred': rolling_reasons[rank][row.get('reason')] += 1
                if name != 'prefetch-timing.jsonl':
                    continue
                tick = ticks[rank]
                timing_events[rank][event] += 1
                if event == 'timing_issue': issue_sites[rank][row.get('where')] += 1
                tick['maximum_trace_sequence'] = max(tick['maximum_trace_sequence'], row.get('trace_sequence', 0))
                if event == 'timing_tick_census':
                    tick['summary_count'] += 1; tick['last_census'] = row
                else:
                    tick['last_non_census_monotonic_ns'] = max(tick['last_non_census_monotonic_ns'], row.get('monotonic_ns', 0))
                if event in TICK_EVENTS: tick['raw'][event] += 1
                if event == 'timing_tick_repeats': tick['suppressed'][row['source_event']] += row['suppressed_count']
                if event == 'full_v2_drain_for_head': drains[rank].append(row)
                if event == 'full_v2_backfill_counted': bypass[rank].append(row)
                if event == 'full_v4_follower_limits_deferred': excluded_followers[rank].append(row)
                if event == 'timing_startup': startups[rank].append(row)
    lifecycle = []; credits = []; debt = []; problems = []
    for rank in map(str, range(8)):
        inv = inventory[rank]; a = inv['missing_suffix_admitted']; b = inv['missing_suffix_bound']
        r = inv['missing_suffix_released']; pr = inv['missing_suffix_promoted']; f = inv['missing_suffix_finish_private']
        lives = []
        for rid in a:
            ts = times[rank][rid]; begin = ts.get('missing_suffix_admitted')
            finish = ts.get('missing_suffix_released') or ts.get('missing_suffix_promoted')
            lives.append(dict(rid=rid, seconds=(finish-begin)/1e9 if begin and finish else None,
                              natural_released=r[rid] == 1, promoted=pr[rid]))
        life = dict(rank=int(rank), admitted=sum(a.values()), bound=sum(b.values()), released=sum(r.values()),
                    promoted=sum(pr.values()), natural_policy=sum(f.values()), unique_RIDs=sorted(a), lifecycles=lives,
                    identity_conserved=a == b == r+pr, no_short_promotion=not pr,
                    each_natural_release_once=all(v == 1 for v in r.values()))
        lifecycle.append(life)
        if not life['identity_conserved'] or not life['no_short_promotion']: problems.append(f'rolling_lifecycle:{rank}')
        parked = inv['full_v2_restore_credit_parked']; reacquired = inv['full_v2_restore_credit_reacquired']
        abandoned = inv['rev9_restore_abandoned']; keys = parked.keys() | reacquired.keys() | abandoned.keys()
        credits.append(dict(rank=int(rank), parked=sum(parked.values()), reacquired=sum(reacquired.values()),
            abandoned=sum(abandoned.values()), differences={str(k):parked[k]-reacquired[k] for k in keys if parked[k] != reacquired[k]},
            difference_equals_recorded_cancellations=all(parked[k]-reacquired[k] == abandoned[k] for k in keys)))
        census = read(lane/f"full-v2-summary-{ranks[rank]['pid']}.json"); dc = drain['ranks'][rank]
        complete = (census['reason'] == 'quiescence_snapshot' and census['write_errors'] == 0
                    and census['compact_phase_records_pending'] == 0 and census['monotonic_ns'] >= end
                    and 'rev15_observability' in census['scope'])
        if not complete: problems.append(f'Host_final_census:{rank}')
        debt.append(dict(rank=int(rank), complete_Host_writer_census=complete,
            osdi_frontier_debt_lost_emissions=census['event_counts'].get('osdi_frontier_debt_lost', 0) if complete else None,
            terminal_serial_publication_debt=dc['components']['serial_publication_debt'],
            terminal_restore=dc['detail']['restore_memory'], terminal_gpu_slab=dc['detail']['pipeline_snapshot']['gpu_temp']))
        tick = ticks[rank]; final = tick['last_census']; clean = dc.get('full_v4_timing_clean_drain') is True
        observed = {e: tick['raw'][e]+tick['suppressed'][e] for e in TICK_EVENTS}
        def eq_counts(left, right):
            return all(left.get(e,0) == right.get(e,0) for e in TICK_EVENTS) and not (set(left)-TICK_EVENTS)
        checks = dict(latest_census_present=final is not None, actual_clean_drain=clean)
        if final is not None:
            checks.update(complete=final.get('complete') is True, shutdown=final.get('reason') == 'shutdown',
                durable_close=final.get('buffer_commit') == 'flush+fsync+close', pending_zero=final['pending_suppressed'] == 0,
                write_errors_zero=final['write_errors'] == 0,
                observed_matches_raw_plus_repeats=eq_counts(final['observed_counts'], observed),
                raw_counter_matches_rows=eq_counts(final['raw_written_counts'], tick['raw']),
                suppressed_counter_matches_repeats=eq_counts(final['suppressed_counts'], tick['suppressed']),
                all_suppressed_reported=eq_counts(final['reported_suppressed_counts'], tick['suppressed']),
                sequence_covers_latest=final['trace_sequence'] == tick['maximum_trace_sequence'],
                event_time_covers_latest=final['coverage_through_monotonic_ns'] >= max(
                    final.get('last_event_monotonic_ns') or 0, tick['last_non_census_monotonic_ns']),
                after_outputs=final['coverage_through_monotonic_ns'] >= end)
        tick.update(raw=dict(tick['raw']), suppressed=dict(tick['suppressed']), observed_prefix_counts=observed,
                    final_census=final, checks=checks, complete=all(checks.values()), unknown_tail_after_last_census=not all(checks.values()))
        if not tick['complete']: problems.append(f'timing_final_census:{rank}')
        if not startups[rank] or any(row['policy'] != 'late' for row in startups[rank]): problems.append(f'late_prefetch_startup:{rank}')
    old = ROOT/'source-h20-v08-full-v3'; new = ROOT/'source-h20-v09-full-v4'
    om = read(ROOT/'SOURCE_V08_FULL_V3_MANIFEST.json'); nm = read(ROOT/'SOURCE_V09_FULL_V4_MANIFEST.json')
    emitter_names = [n for n in om['files'] if n.endswith(('publish_frontier.py', 'helper/tp2_storage.py', 'rev15_observability.py', 'full_v2_trace_format.py'))]
    unchanged = {n:om['files'][n] == nm['files'].get(n) for n in emitter_names}
    trace_rel = Path('runtime/arms/full/overlay/worker/launch-sources/full_v2_trace.py')
    record_unchanged = function_ast(old/trace_rel, 'record') == function_ast(new/trace_rel, 'record')
    if not unchanged or not all(unchanged.values()) or not record_unchanged: problems.append('audited_debt_emitter_or_count_hook_changed')
    graph_checks = []
    for rank, rows in rolling.items():
        for row in rows:
            graph = row['candidate_batch_size'] in row['graph_batches']
            ok = (row['candidate_batch_size'] == row['running_bs']+1 and graph == row['graph_preserved']
                  and row['remaining_output_tokens'] <= 256 and row['missing_tokens'] <= row['cap_tokens']
                  and (row['estimated_extra_s'] <= 6 if graph else row['wall_extra_s'] <= 1.5 and row['batch_extra_s'] <= 2.5))
            graph_checks.append(dict(rank=int(rank), rid=row['rid'], passed=ok, receipt=row))
            if not ok: problems.append(f'rolling_admission_cost:{rank}:{row["rid"]}')
    hot = {rank:[row for row in rows if row.get('hot') and row.get('waiting_gpu_kv') and not row.get('io_pending')] for rank, rows in drains.items()}
    zero_lost = all(d['osdi_frontier_debt_lost_emissions'] == 0 for d in debt)
    zero_terminal = all(d['terminal_serial_publication_debt']['known'] and d['terminal_serial_publication_debt']['count'] == 0 for d in debt)
    if not zero_lost or not zero_terminal: problems.append('frontier_debt_lost_or_nonzero_terminal')
    def distribution(values):
        values = sorted(values)
        def at(q):
            index = (len(values)-1)*q; lower = int(index); part = index-lower
            return values[lower]*(1-part)+values[min(lower+1,len(values)-1)]*part
        return dict(count=len(values), total_s=sum(values), p50_s=at(.5), p95_s=at(.95), max_s=values[-1]) if values else None
    backups = {}
    for rank, info in ranks.items():
        values = []; failures = 0; trace = lane/f"h20-timing-{info['pid']}.jsonl"
        if trace.exists():
            for line in trace.open():
                row = json.loads(line)
                if row.get('event') == 'h20_control_timing' and row.get('stage') == 'backup_action':
                    values.append(row['elapsed_ns']/1e9); failures += int(row['failed'])
        backups[rank] = dict(observed=trace.exists(), durations=distribution(values), failed=failures)
    # Count timings per rank, never add their overlapping times as global delay.
    signatures = {r:Counter(json.dumps({k:row[k] for k in ['rid','missing_tokens','remaining_output_tokens',
                     'running_bs','candidate_batch_size','graph_preserved','wall_extra_s','batch_extra_s']}, sort_keys=True)
                  for row in rolling[r]) for r in ranks}
    rank_consistent = all(c == signatures['0'] for c in signatures.values())
    if not rank_consistent: problems.append('rolling_admission_rank_receipt_disagreement')
    exact = read(HERE/'analysis/mechanism-and-log-counters.json')['exact_counters_by_rank']
    prefetch_names = ['rev15_ssd_prefetch_attempt', 'rev15_ssd_prefetch_removed', 'rev15_ssd_prefetch_result',
        'rev15_ssd_prefetch_admission', 'rev15_storage_write_deferred', 'osdi_backup_mamba_pressure',
        'tp2_native_restore_attempt', 'tp2_native_restore_queued']
    result = dict(schema='Full_v4_ownership_policy_and_closed_tick_accounting_v1',
        source_archive_sha256=ready['source_archive_sha256'], original_archive_sha256=verified['sha256'],
        validation_pass=not problems, problems=problems, rolling_by_rank=lifecycle, credits_by_rank=credits,
        debt_by_rank=debt, debt_emitter_unchanged_from_audited_v3=unchanged,
        debt_record_function_AST_unchanged=record_unchanged, zero_frontier_debt_lost_emissions=zero_lost,
        zero_terminal_debt=zero_terminal, tick_diagnostics_by_rank=ticks,
        final_tick_coverage_complete=all(t['complete'] for t in ticks.values()),
        graph_aware_rolling_admission_checks=graph_checks,
        admission_receipts_rank_consistent=rank_consistent,
        backup_action_timing_by_rank=backups,
        eager_graph_cost_rejections_by_rank=dict(graph_rejects),
        actual_mixed_decode_batch_sizes_by_rank={r:dict(v) for r,v in mixed_batches.items()},
        rolling_rejection_reason_counts_by_rank={r:dict(v) for r,v in rolling_reasons.items()},
        prefetch_and_restore_exact_events_by_rank={r:{n:exact.get(r,{}).get(n) for n in prefetch_names} for r in ranks},
        prefetch_issue_sites_by_rank={r:dict(v) for r,v in issue_sites.items()},
        raw_timing_event_rows_by_rank={r:dict(v) for r,v in timing_events.items()},
        hot_GPU_KV_head_drain_by_rank=hot, all_head_drain_by_rank=dict(drains),
        counted_bypass_by_rank=dict(bypass), follower_limit_rejections_by_rank=dict(excluded_followers),
        late_prefetch_startup_by_rank=dict(startups),
        follower_success_uncached_runtime_witness='not separately recorded; actual pre-add call and three limits covered by CPU contracts',
        limits=['Admission-time graph fit does not prohibit later native arrivals increasing the mixed batch.',
                'Mixed-step rows disclose batch size; they are not an individual CUDA graph replay flag.',
                'A prior allowed I/O bypass can precede a later hot/KV drain; retain that history.',
                'rev15_ssd_prefetch_removed denotes removal from ongoing_prefetch, including normal completion; it is not by itself a wasted/cancelled prefetch count.',
                'Zero named frontier debt_lost and terminal debt do not assert zero debt creation or universal fallback.',
                'Per-rank events are not independent requests or additive global wall time.',
                'Credit cancellations are matched per PID/RID; subtraction alone is not a leak test.'])
    (HERE/'analysis/MECHANISM_VALIDATION.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(dict(validation_pass=result['validation_pass'], problems=problems,
                         final_tick_coverage_complete=result['final_tick_coverage_complete'])))
    return 0 if not problems else 1


if __name__ == '__main__':
    raise SystemExit(main())
