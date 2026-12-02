"""Fail-closed audit of one Raw cold reference and one GG restored continuation."""
import json
from pathlib import Path
from quality import token_comparison
from metrics import audit_run, cache_evidence


def load(path):
    return json.loads(Path(path).read_text())


def cold_cache(raw, cold):
    p = raw/'rev16-metrics.jsonl'
    telemetry = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    terminal = {'cached_tokens_details': cold.get('cached_tokens_details')}
    proof = cache_evidence(cold.get('rid'), terminal, telemetry, [])
    return proof


def target(audit, rid):
    rows = [r for r in audit['requests'] if r['rid'] == rid and r['fixed_target']]
    return rows[0] if len(rows) == 1 else None


def audit(raw, gg):
    raw, gg = Path(raw), Path(gg)
    doc = {'schema': 'osdi_quality_audit_v1', 'status': 'INCONCLUSIVE', 'checks': {},
           'scope': 'One real frozen long-context prompt, greedy continuation, per tier. Not general task quality; repeated restoration not validated.',
           'threshold': 'Conservative screen only: exact greedy token sequence; divergence is observed, not an automatic correctness or task-quality failure.',
           'raw_dir': str(raw.resolve()), 'gg_dir': str(gg.resolve())}
    try:
        rp, gp = load(raw/'quality-plan.json'), load(gg/'quality-plan.json')
        cold, raw_revisit, restored = (load(raw/'quality-cold.json'), load(raw/'quality-revisit.json'),
                                        load(gg/'quality-revisit.json'))
        rm, gm = load(raw/'manifest.json'), load(gg/'manifest.json')
        ra, ga = audit_run(raw), audit_run(gg)
        flush = load(raw/'quality-flush.json')
        cp = cold_cache(raw, cold)
        rt, gt = target(ra, raw_revisit['rid']), target(ga, restored['rid'])
        tiers = (gt or {}).get('cache', {}).get('adopted_tokens')
        expected_tier = load(gg/'short-plan.json')['config']['coverage_tier']
        tier_key = {'host': 'host', 'ssd': 'storage'}[expected_tier]
        shared_fields = ('host_total_mb', 'hbm_tokens', 'context_length', 'mamba_cache', 'max_running', 'raw_pool_mb', 'restore_mb')
        checks = {
            'modes_and_valid_execution': rp['mode'] == ra['mode'] == 'NATIVE_RAW' and gp['mode'] == ga['mode'] == 'GG' and ra['execution_validity']['status'] == ga['execution_validity']['status'] == 'PASS',
            'same_image_model_bundle_and_sources': rm['image'] == gm['image'] and rm['model'] == gm['model'] and rm['bundle'] == gm['bundle'] and rm['source_sha256'] == gm['source_sha256'],
            'same_declared_shared_resources': all(k in rm['config'] and k in gm['config'] and rm['config'][k] == gm['config'][k] for k in shared_fields),
            'same_frozen_prompt_and_settings': rp['pair_id'] == gp['pair_id'] and rp['profile'] == gp['profile'] and rp['input_sha256'] == gp['input_sha256'] and rp['source_payload_sha256'] == gp['source_payload_sha256'] and cold['payload_sha256'] == raw_revisit['payload_sha256'] == restored['payload_sha256'] and cold['usage']['prompt_tokens'] == raw_revisit['usage']['prompt_tokens'] == restored['usage']['prompt_tokens'],
            'prompt_token_count_positive': type(cold['usage']['prompt_tokens']) is int and cold['usage']['prompt_tokens'] > 0,
            'isolated_cold_cache_namespace': cold['cache_salt'] == 'osdi-quality-cold:' + rp['pair_id'] and raw_revisit['cache_salt'] is None and restored['cache_salt'] is None,
            'complete_token_logprobs': all(x['complete'] and len(x['tokens']) >= 128 for x in (cold, raw_revisit, restored)),
            'cold_reference_no_cache': cp['adopted_tokens'] == {'device': 0, 'host': 0, 'storage': 0},
            'raw_reference_flush_succeeded': flush['http_status'] == 200 and flush['response'].startswith('Cache flushed.'),
            'gg_target_succeeded': bool(gt and gt['status'] == 'success'),
            'gg_expected_tier_adopted': bool(tiers and tiers.get(tier_key, 0) > 0),
            'gg_restore_identity_verified': bool(gt and gt['cache']['restore_identity_verified'] is True),
        }
        doc.update(checks=checks, expected_tier=expected_tier, cold_cache=cp,
                   raw_revisit_cache=(rt or {}).get('cache'), gg_revisit_cache=(gt or {}).get('cache'),
                   raw_revisit_vs_cold=token_comparison(cold, raw_revisit),
                   gg_revisit_vs_cold=token_comparison(cold, restored),
                   input_sha256=rp['input_sha256'], quality_payload_sha256=cold['payload_sha256'],
                   responses={k: {'response_sha256': v['response_sha256'], 'output_tokens_sha256': v['output_tokens_sha256'],
                                  'wire_payload_sha256': v['wire_payload_sha256']}
                              for k, v in [('cold', cold), ('raw_revisit', raw_revisit), ('gg_revisit', restored)]})
        if all(checks.values()):
            doc['status'] = 'PASS' if doc['gg_revisit_vs_cold']['exact_sequence_match'] else 'DIVERGENCE_OBSERVED'
        doc['raw_lower_tier_restore_proven'] = bool(rt and rt['cache']['adopted_tokens'] and
            (rt['cache']['adopted_tokens']['host'] > 0 or rt['cache']['adopted_tokens']['storage'] > 0))
        doc['attribution'] = ('Raw revisit also diverges from cold: GG divergence cannot be attributed to INT4.'
                              if not doc['raw_revisit_vs_cold']['exact_sequence_match'] else
                              'Raw revisit matches cold; this control does not by itself isolate codec causality across separate GPU arms.')
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        doc['error'] = f'{type(exc).__name__}: {exc}'
    return doc
