"""Screen one preregistered FreeInference day on H200 CPU."""
import argparse
from collections import Counter
from datetime import date, datetime, time, timedelta, timezone
import json
from pathlib import Path
import subprocess

from freeze_natural import PREVIOUS, TARGET, file_sha, require, write_json
from freeze import CAP, LIMIT, LONG, PAGE, item, native_and_packed, steps
from deployed_budget import classify

SHA = '19c2eaecd028ad1e5ee0009998a657e82ea798e91e6e87cd97f99a32cf0daf20'
PREREG = 'b16e367c7993df830be72c82e097b7225a6fe2b54b81c45ea757989136b32362'
REVISION = 'bb26cf72c9c20f2b05f765d88548156a74d3c253'
DAY = '2026-07-15'
URI = ('https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace/resolve/'
       f'{REVISION}/release/2026-07-12_2026-07-18/traces/{DAY}.jsonl.zst')
FIRST_MS = int(datetime.combine(date.fromisoformat(DAY), time.min, timezone.utc).timestamp()) * 1000
NEXT_MS = FIRST_MS + int(timedelta(days=1).total_seconds()) * 1000


def gather(shard):
    require(file_sha(shard) == SHA, 'holdout source SHA changed')
    roots = {}
    events = []
    census = Counter()
    with subprocess.Popen(['zstd', '-dc', shard], stdout=subprocess.PIPE) as proc:
        for line in proc.stdout:
            root = json.loads(line)
            rid = root['session_id']
            q = root['requests']
            require(rid not in roots and root['day'] == DAY and q
                    and FIRST_MS <= root['start_ms'] < NEXT_MS
                    and root['start_ms'] == min(r['start_ms'] for r in q)
                    and root['end_ms'] == max(r['end_ms'] for r in q), 'day membership or root boundary changed')
            turns = [r['turn_index'] for r in q]
            require(turns == sorted(turns), 'source turn regression')
            roots[rid] = dict(root=rid, harness=root['harness'], start_ms=root['start_ms'], end_ms=root['end_ms'],
                              span_ms=root['end_ms'] - root['start_ms'], steps=len(q),
                              user_turns=turns[-1] + 1, last_turn=turns[-1])
            census['root_sessions'] += 1
            census['all_top_level_requests'] += len(q)
            census['all_top_level_requests_on_after_day_end'] += sum(r['start_ms'] >= NEXT_MS for r in q)
            census['root_sessions_ending_on_after_day_end'] += root['end_ms'] >= NEXT_MS
            for step, request in zip(steps(root), q, strict=True):
                census['explicit_nested_launches_excluded_from_top_level_geometry'] += sum(
                    tool.get('subagent') is not None for tool in request['tool_calls'])
                if step['group'] != TARGET:
                    continue
                census['target_top_level_requests'] += 1
                if not step['eligible']:
                    continue
                census['target_eligible_top_level_requests'] += 1
                census['target_eligible_top_level_requests_on_after_day_end'] += step['start'] >= NEXT_MS
                events.append(dict(step, turn_index=request['turn_index'], final_user_turn=turns[-1] == request['turn_index']))
        require(proc.wait() == 0, 'holdout source decompression failed')
    return roots, events, census


def source_item(event):
    return dict(item(event), turn_index=event['turn_index'], last_user_turn=event['final_user_turn'])


def concentration(windows, roots):
    triggers = Counter()
    participants = Counter()
    groups = Counter()
    for origin, peers in windows:
        combo = tuple(sorted({origin['id'], *(p['id'] for p in peers)}))
        triggers[origin['id']] += 1
        participants.update(combo)
        groups[combo] += 1
    n = len(windows)
    def ranked(counts):
        return sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    def ranked_roots(counts):
        return [dict(roots[rid], windows=count, fraction=count/n) for rid, count in ranked(counts)]
    group_rows = [dict(roots=list(group), windows=count, fraction=count/n) for group, count in ranked(groups)]
    return dict(windows=n, distinct_trigger_roots=len(triggers), distinct_participant_roots=len(participants),
                distinct_root_combinations=len(groups), single_window_combinations=sum(v == 1 for v in groups.values()),
                first_combination_fraction=group_rows[0]['fraction'] if group_rows else None,
                first_two_combinations_fraction=sum(row['fraction'] for row in group_rows[:2]),
                first_trigger_root_fraction=max(triggers.values(), default=0)/n if n else None,
                first_participant_root_fraction=max(participants.values(), default=0)/n if n else None,
                trigger_roots=ranked_roots(triggers), participant_roots=ranked_roots(participants),
                root_combinations=group_rows,
                trigger_last_user_turn=sum(origin['final_user_turn'] for origin, _ in windows),
                peer_request_instances=sum(len(peers) for _, peers in windows),
                peer_request_instances_last_user_turn=sum(p['final_user_turn'] for _, peers in windows for p in peers),
                all_peers_last_user_turn=sum(all(p['final_user_turn'] for p in peers) for _, peers in windows),
                trigger_and_all_peers_last_user_turn=sum(
                    origin['final_user_turn'] and all(p['final_user_turn'] for p in peers) for origin, peers in windows),
                overlapping_windows_on_after_day_end=sum(o['start'] >= NEXT_MS for o, _ in windows),
                windows_with_origin_root_spanning_day_end=sum(roots[o['id']]['end_ms'] >= NEXT_MS for o, _ in windows))


def screen(shard, prereg):
    require(file_sha(prereg) == PREREG, 'holdout preregistration changed')
    budget_file = PREVIOUS / 'deployed-budget.json'
    budget = json.loads(budget_file.read_bytes())
    require(budget['physical_cap_tokens'] == CAP == 393216
            and budget['max_prefix_tokens'] == 172032 and budget['charged_tokens'] == 56320
            and LIMIT == 196608 and LONG == 32768 and PAGE == 256, 'prior cutoff drift')
    roots, events, counts = gather(shard)
    active, overlapping, dynamic, fixed_cases = [], [], [], []
    fixed_receipts = []
    remaining = Counter()
    for origin in sorted(events, key=lambda e: (e['start'], e['end'], e['id'], e['idx'])):
        active = [p for p in active if p['end'] > origin['start']]
        peers = [p for p in active if p['id'] != origin['id'] and p['start'] < origin['start']]
        active.append(origin)
        if origin['reuse'] * PAGE < LONG:
            continue
        require(origin['tool'], 'long reuse without source tool result')
        counts['complete_long_tool_returns'] += 1
        counts['complete_long_tool_returns_on_after_day_end'] += origin['start'] >= NEXT_MS
        remaining[origin['id']] += 1
        if not peers:
            continue
        overlapping.append((origin, peers))
        low, high, packed = native_and_packed(origin, peers)
        counts['with_other_root_inflight'] += 1
        counts['native_prompt_lower_exceeds_cap'] += low > CAP
        counts['native_upper_exceeds_cap'] += high > CAP
        if not (low > CAP and packed <= CAP):
            continue
        dynamic.append((origin, peers))
        geometry = classify(origin, peers, budget['charged_tokens'])
        if not geometry['fits']:
            continue
        fixed_cases.append((origin, peers))
        fixed_receipts.append(dict(target=source_item(origin), peers=[source_item(p) for p in peers],
                                   native_prompt_only_lower_tokens=low,
                                   prior_dynamic_packed_upper_equiv_tokens=packed,
                                   concurrent_source_gateway_ms=min(r['end'] for r in [origin, *peers]) - origin['start'],
                                   **geometry))

    return dict(schema='freeinference_holdout_source_opportunity_v1', day=DAY, utc_first_ms=FIRST_MS, utc_next_ms=NEXT_MS,
                shard_uri=URI, shard_sha256=file_sha(shard), revision=REVISION, preregistration_sha256=file_sha(prereg),
                analyzer_sha256=file_sha(Path(__file__)), prior_budget_sha256=file_sha(budget_file),
                freeze_helpers_sha256=file_sha(PREVIOUS / 'freeze.py'),
                geometry_helpers_sha256=file_sha(PREVIOUS / 'deployed_budget.py'),
                route=dict(model=TARGET[0], provider=TARGET[1]), prompt_and_output_limit_tokens=LIMIT,
                native_budget_tokens=CAP, page_tokens=PAGE, long_return_min_tokens=LONG,
                arena_charge_tokens=budget['charged_tokens'], max_packed_prefix_tokens=budget['max_prefix_tokens'],
                counts=dict(counts, roots_with_long_tool_returns=len(remaining), dynamic_geometry=len(dynamic),
                            fixed_arena_geometry=len(fixed_cases)),
                time_coverage=dict(first_root_start_ms=min(x['start_ms'] for x in roots.values()),
                                   last_root_start_ms=max(x['start_ms'] for x in roots.values()),
                                   last_root_end_ms=max(x['end_ms'] for x in roots.values()),
                                   previous_day_roots_already_active_at_start=None,
                                   next_day_roots_arriving_while_this_shard_roots_continue=None),
                with_same_route_peer=concentration(overlapping, roots),
                dynamic_geometry=concentration(dynamic, roots), fixed_arena_geometry=concentration(fixed_cases, roots),
                fixed_arena_windows=fixed_receipts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shard', type=Path)
    parser.add_argument('preregistration', type=Path)
    parser.add_argument('receipt', type=Path)
    args = parser.parse_args()
    result = screen(args.shard, args.preregistration)
    write_json(args.receipt, result)
    print(json.dumps(result['counts']))
