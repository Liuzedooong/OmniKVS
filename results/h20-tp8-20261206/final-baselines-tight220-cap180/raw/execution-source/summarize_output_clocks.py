"""Read-only client timing analysis after complete local receipt verification."""
from pathlib import Path
import argparse
import json
import math


def quantile(values, q):
    if not values:
        return None
    values = sorted(values)
    p = (len(values) - 1) * q
    lo, hi = math.floor(p), math.ceil(p)
    return values[lo] + (values[hi] - values[lo]) * (p - lo)


def distribution(values):
    return dict(samples=len(values), mean_s=sum(values) / len(values) if values else None,
                p50_s=quantile(values, .5), p95_s=quantile(values, .95),
                max_s=max(values) if values else None)


def analyze(run, wire):
    outputs = json.loads((run / 'outputs.json').read_text())
    contracts = json.loads((run / 'requests.json').read_text())
    rows = json.loads(wire.read_text())
    assert set(outputs) == set(contracts) == {r['id'] for r in rows}
    per_request, gaps, ttft, jct = {}, [], [], []
    for name, output in outputs.items():
        clocks = [json.loads(line) for line in
                  (run / 'sse-clocks' / (name + '.jsonl')).read_text().splitlines()]
        raw_events, offset = {}, 0
        with (run / 'sse' / (name + '.sse')).open('rb') as source:
            for line in source:
                offset += len(line)
                if line.startswith(b'data:'):
                    value = line[5:].strip()
                    raw_events[offset] = '[DONE]' if value == b'[DONE]' else json.loads(value)
        assert len(clocks) == len(raw_events) and clocks[-1].get('done') is True
        assert [r['sse_end_offset'] for r in clocks] == list(raw_events)
        count, previous_time, token_times = 0, output['start_mono_ns'], []
        for record in clocks:
            stamp = record['received_mono_ns']
            assert previous_time <= stamp <= output['ended_mono_ns']
            previous_time = stamp
            event = raw_events[record['sse_end_offset']]
            if record.get('done'):
                assert event == '[DONE]'
                continue
            assert event['meta_info']['id'] == contracts[name]['rid']
            assert event['meta_info']['completion_tokens'] == record['completion_tokens']
            assert record['new_tokens'] == record['completion_tokens'] - count >= 0
            count = record['completion_tokens']
            if record['new_tokens'] > 0:
                token_times.append(stamp)
        assert count == len(output['tokens']) == contracts[name]['max_new_tokens']
        request_gaps = [(b - a) / 1e9 for a, b in zip(token_times, token_times[1:])]
        first = (output['first_mono_ns'] - output['start_mono_ns']) / 1e9
        total = (output['ended_mono_ns'] - output['start_mono_ns']) / 1e9
        ttft.append(first); jct.append(total); gaps.extend(request_gaps)
        per_request[name] = dict(ttft_s=first, jct_s=total,
                                 output_chunks=len(token_times), chunk_gaps=distribution(request_gaps))
    joins = {}
    for row in rows:
        if not row.get('join'):
            continue
        dependencies = row.get('after', [])
        end_dependencies = [d for d in dependencies if d['at'] == 'end']
        result = dict(ttft_s=per_request[row['id']]['ttft_s'],
                      jct_s=per_request[row['id']]['jct_s'],
                      dependencies=dependencies)
        if len(end_dependencies) >= 2 and len(end_dependencies) == len(dependencies):
            ready = max(outputs[d['id']]['ended_mono_ns'] + d.get('delay_s', 0) * 1e9
                        for d in end_dependencies)
            branch_start = min(outputs[d['id']]['start_mono_ns'] for d in end_dependencies)
            output = outputs[row['id']]
            result.update(last_dependency_ready_to_first_s=(output['first_mono_ns'] - ready) / 1e9,
                          branch_start_to_join_end_s=(output['ended_mono_ns'] - branch_start) / 1e9)
        joins[row['id']] = result
    first_start = min(row['start_mono_ns'] for row in outputs.values())
    last_end = max(row['ended_mono_ns'] for row in outputs.values())
    makespan = (last_end - first_start) / 1e9
    tokens = sum(len(row['tokens']) for row in outputs.values())
    return dict(requests=len(outputs), output_tokens=tokens, makespan_s=makespan,
                output_tokens_per_makespan_s=tokens / makespan,
                ttft=distribution(ttft), jct=distribution(jct),
                token_bearing_SSE_chunk_gaps=distribution(gaps),
                per_request=per_request, joins=joins,
                definitions=dict(gaps='client receive intervals between successive token-bearing SSE chunks; first-token wait and DONE excluded; not individual token or GPU kernel timing',
                                 makespan='first actual request start to last successful DONE, including workload and dependency waits',
                                 joins='ready time includes the original dependency delays; join request service time and full branch-group time are separate'),
                formal_qualification='This timing analysis does not replace rank, cache-state, physical-budget, output, or archive verification.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--wire', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.run, args.wire)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('per_request', 'joins')}))
