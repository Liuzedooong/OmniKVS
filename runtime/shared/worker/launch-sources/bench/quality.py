#!/usr/bin/env python3
"""Bounded restored-continuation diagnostic using the frozen short wire workload.

Called by replay.py only for quality=true. Auditing is separate and fail-closed.
"""
import asyncio
import hashlib
import json
import math
import time
from pathlib import Path


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def quality_payload(payload, rid):
    p = dict(payload)
    p.update(rid=rid, logprobs=True, top_logprobs=0)
    if p.get('stream') is not True or p.get('temperature') != 0 or p.get('max_tokens', 0) < 128:
        raise ValueError('quality requires streaming greedy continuation with >=128 output tokens')
    return p


def prompt_hash(payload):
    # cache_salt affects lookup namespace, not messages, model, or sampling.
    return digest(canonical({k: v for k, v in payload.items() if k not in ('rid', 'cache_salt')}))


def parse_quality(raw, http, payload):
    events, tokens, contents, ids, finish, usage, tiers = 0, [], [], set(), [], None, None
    done = False
    for line in raw.decode('utf-8').splitlines():
        if not line.startswith('data:'):
            continue
        value = line[5:].strip()
        if value == '[DONE]':
            done = True
            continue
        e = json.loads(value); events += 1
        if e.get('error'):
            raise ValueError('server stream error: ' + str(e['error']))
        if e.get('id'): ids.add(e['id'])
        if isinstance(e.get('usage'), dict): usage = e['usage']
        ext = e.get('sglext') or {}
        if isinstance(ext.get('cached_tokens_details'), dict): tiers = ext['cached_tokens_details']
        for c in e.get('choices', []):
            if c.get('index', 0) != 0: raise ValueError('multiple choices unsupported')
            if c.get('finish_reason'): finish.append(c['finish_reason'])
            delta = c.get('delta') or {}
            contents.append({k: delta[k] for k in ('content', 'reasoning_content') if delta.get(k)})
            for t in (c.get('logprobs') or {}).get('content', []):
                lp = t.get('logprob'); bs = t.get('bytes'); token = t.get('token')
                if not isinstance(token, str) or not isinstance(bs, list) or any(type(x) is not int or not 0 <= x <= 255 for x in bs) or type(lp) not in (float, int) or not math.isfinite(lp):
                    raise ValueError('invalid token logprob')
                tokens.append({'token': token, 'bytes': bs, 'logprob': lp})
    count = usage.get('completion_tokens') if isinstance(usage, dict) else None
    complete = (http == 200 and done and len(ids) == 1 and (not payload.get('rid') or ids == {payload['rid']}) and len(finish) == 1
                and finish[0] == 'length' and count == payload['max_tokens'] and len(tokens) == count)
    return {'http_status': http, 'rid': next(iter(ids)) if len(ids) == 1 else None,
            'payload_sha256': prompt_hash(payload), 'wire_payload_sha256': digest(canonical(payload)),
            'cache_salt': payload.get('cache_salt'), 'response_sha256': digest(raw),
            'usage': usage, 'cached_tokens_details': tiers, 'finish_reasons': finish,
            'done': done, 'events': events, 'tokens': tokens, 'content_deltas': contents,
            'complete': complete, 'output_tokens_sha256': digest(canonical([
                {'token': t['token'], 'bytes': t['bytes']} for t in tokens])),
            'output_token_logprobs_sha256': digest(canonical(tokens))}


def write(path, doc):
    Path(path).write_text(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


async def run(url, out, config):
    import short_replay as short
    start = time.monotonic(); out = Path(out)
    items, input_sha = short.load(config)
    item = items[-1]
    from audit import read_trace
    modes = [e['mode'] for e in read_trace(out/'host-compression.jsonl', live=True)
             if e.get('event') == 'rev15_runtime_verified']
    if len(modes) != 1 or modes[0] not in ('GG', 'NATIVE_RAW'):
        raise ValueError('quality supports exactly GG or NATIVE_RAW')
    mode = modes[0]; host, port = short.url_target(url)
    original_exchange = short.exchange
    header = {'schema': 'osdi_quality_run_v1', 'mode': mode, 'input_sha256': input_sha,
              'pair_id': config['pair_id'], 'profile': config['profile'],
              'source_payload_sha256': item['payload_sha256'], 'output_budget': item['payload']['max_tokens'],
              'restore_rounds': 'one intended; repeated restoration not established',
              'metric_scope': 'greedy token sequence and output logprob through common prefix, not task accuracy or teacher-forced NLL'}
    write(out/'quality-plan.json', header)
    try:
        async def capture(h, p, path, body=None, on_sent=None):
            is_target = bool(body and body.get('rid') == 'osdi-short-revisit')
            if is_target:
                # short_replay subsequently hashes the sent payload for the audit.
                body.update(quality_payload(body, body['rid']))
            status, response = await original_exchange(h, p, path, body, on_sent)
            if is_target:
                row = parse_quality(response, status, body); row['kind'] = 'revisit'
                write(out/'quality-revisit.json', row)
                if not row['complete']: raise RuntimeError('revisit token/logprob output incomplete')
            return status, response
        short.exchange = capture
        # Reserve time for a cold reference only after the real recovery workload.
        # A reference made first could populate persistent SSD and contaminate seed.
        reserve = config['quality_reference_timeout_s'] + config['seal_wait_s'] + 10 if mode == 'NATIVE_RAW' else 0
        remaining = config['total_s'] - reserve
        if remaining <= config['final_wait_s'] + config['request_timeout_s']:
            raise TimeoutError('insufficient short-workload budget')
        rc = await short.run(url, out, {**config, 'total_s': remaining})
        if rc != 0: return rc
        if mode == 'NATIVE_RAW':
            drain = await short.wait_drained(out, mode, time.time_ns(), config['seal_wait_s'], start + config['total_s'])
            write(out/'quality-preflush-drain.json', drain)
            if drain['status'] != 'PASS': raise RuntimeError('pre-flush drain not observed')
            http, body = await asyncio.wait_for(original_exchange(host, port, '/flush_cache'), 10)
            write(out/'quality-flush.json', {'http_status': http, 'response': body.decode('utf-8', errors='replace')})
            if http != 200 or not body.startswith(b'Cache flushed.'):
                raise RuntimeError('cache flush failed')
            payload = quality_payload(item['payload'], 'osdi-quality-cold')
            payload['cache_salt'] = 'osdi-quality-cold:' + config['pair_id']
            remaining = start + config['total_s'] - time.monotonic()
            if remaining <= 0: raise TimeoutError('no time left for cold reference')
            http, body = await asyncio.wait_for(original_exchange(host, port, '/v1/chat/completions', payload), min(remaining, config['quality_reference_timeout_s']))
            cold = parse_quality(body, http, payload); cold['kind'] = 'post_flush_cold_reference'
            write(out/'quality-cold.json', cold)
            if not cold['complete']: raise RuntimeError('cold output incomplete')
        return 0
    except Exception as exc:
        write(out/'quality-error.json', {'error': f'{type(exc).__name__}: {exc}'})
        raise
    finally:
        short.exchange = original_exchange


def token_comparison(reference, candidate):
    a, b = reference['tokens'], candidate['tokens']
    keys = lambda t: (t['token'], tuple(t['bytes']))
    prefix = 0
    for x, y in zip(a, b):
        if keys(x) != keys(y): break
        prefix += 1
    # Token logprobs at the first divergent token refer to the same history,
    # but to different output tokens; their difference is not a likelihood delta.
    diffs = [b[i]['logprob'] - a[i]['logprob'] for i in range(prefix)]
    return {'reference_tokens': len(a), 'candidate_tokens': len(b),
            'exact_sequence_match': len(a) == len(b) == prefix,
            'common_prefix_tokens': prefix,
            'first_divergent_token_index_0based': prefix if prefix < min(len(a), len(b)) else None,
            'mean_logprob_delta_on_common_tokens': sum(diffs)/len(diffs) if diffs else None,
            'max_abs_logprob_delta_on_common_tokens': max(map(abs, diffs)) if diffs else None,
            'scope': 'Greedy paths only; logprob deltas after divergence are not comparable. Not teacher-forced NLL.'}


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw', type=Path); p.add_argument('gg', type=Path)
    a = p.parse_args()
    from quality_audit import audit
    doc = audit(a.raw, a.gg)
    print(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False))
    return 0 if doc['status'] == 'PASS' else 2

if __name__ == '__main__':
    raise SystemExit(main())
