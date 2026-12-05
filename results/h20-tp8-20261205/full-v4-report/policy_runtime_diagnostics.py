"""Explain the retained run without changing measurements or GPU policy."""
from collections import Counter
import json
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(p): return json.loads(Path(p).read_text())


def main():
    mechanism = read(HERE/'analysis/MECHANISM_VALIDATION.json')
    assert mechanism['validation_pass'] and mechanism['final_tick_coverage_complete']
    ranks = list(map(str,range(8))); rows = mechanism['eager_graph_cost_rejections_by_rank']
    keys = ['rid','head_tokens','missing_tokens','remaining_output_tokens','running_bs',
            'candidate_batch_size','graph_batches','graph_preserved','mapped_extra_s_per_token',
            'eager_fixed_s','wall_extra_s','batch_extra_s','max_eager_wall_s','max_batch_extra_s']
    signatures = {rank:Counter(json.dumps({k:r[k] for k in keys},sort_keys=True) for r in rows.get(rank,[])) for rank in ranks}
    agreement = all(v == signatures['0'] for v in signatures.values())
    assert agreement
    checks = []
    for rank in ranks:
        for r in rows.get(rank,[]):
            wall = r['remaining_output_tokens']*(r['eager_fixed_s']+r['missing_tokens']*r['mapped_extra_s_per_token'])
            batch = wall*max(1,r['running_bs']+1)
            valid = (r['candidate_batch_size'] == r['running_bs']+1
                and r['candidate_batch_size'] not in r['graph_batches'] and r['graph_preserved'] is False
                and r['missing_tokens'] <= r['cap_tokens'] and r['remaining_output_tokens'] <= r['max_remaining_output_tokens']
                and isclose(wall,r['wall_extra_s'],rel_tol=1e-12)
                and isclose(batch,r['batch_extra_s'],rel_tol=1e-12)
                and (wall > r['max_eager_wall_s'] or batch > r['max_batch_extra_s']))
            assert valid, (rank,r)
            checks.append(dict(rank=int(rank),rid=r['rid'],recomputed_wall_extra_s=wall,
                              recomputed_batch_extra_s=batch,check_passed=valid))
    hot = {r:mechanism['hot_GPU_KV_head_drain_by_rank'].get(r,[]) for r in ranks}
    result = dict(schema='Full_v4_retained_policy_runtime_diagnostics_v1',
        source_archive_sha256=mechanism['source_archive_sha256'],
        original_archive_sha256=mechanism['original_archive_sha256'],new_GPU_runs=0,
        graph_rejection_receipts_rank_consistent=agreement,
        graph_rejection_counts_by_rank={r:len(rows.get(r,[])) for r in ranks},
        unique_graph_rejected_RIDs_by_rank={r:sorted({v['rid'] for v in rows.get(r,[])}) for r in ranks},
        graph_rejection_cost_checks=checks,
        representative_graph_cost_rejection=rows.get('0',[None])[0],
        rolling_admitted_by_rank={str(r['rank']):r['admitted'] for r in mechanism['rolling_by_rank']},
        qualified_hot_drain_observations_by_rank={r:len(v) for r,v in hot.items()},
        qualified_hot_drain_zero_prior_bypasses_by_rank={r:all(row['admitted_bypasses']==0 for row in v) for r,v in hot.items()},
        late_issue_sites_by_rank=mechanism['prefetch_issue_sites_by_rank'],
        native_prefetch_counts_by_rank=mechanism['prefetch_and_restore_exact_events_by_rank'],
        backup_action_observed_timing_by_rank=mechanism['backup_action_timing_by_rank'],
        limits=['Zero rolling admission means no measured private-rolling execution benefit in this run.',
                'The rejection formulas are estimates using the configured75ms value; this audit does not independently calibrate that value.',
                'Zero bypass at a hot drain does not mean zero waiting for existing GPU work.',
                'Late timing_issue call sites do not bound internal native storage retries.',
                'prefetch_removed records ongoing_prefetch dictionary removal, including successful completion, not an intrinsic failure or waste count.',
                'The four combined changes cannot be individually assigned causal time savings from this one comparison.'])
    (HERE/'analysis/POLICY_RUNTIME_DIAGNOSTICS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['graph_rejection_receipts_rank_consistent','graph_rejection_counts_by_rank',
                                          'qualified_hot_drain_observations_by_rank','qualified_hot_drain_zero_prior_bypasses_by_rank']}))


if __name__=='__main__':main()
