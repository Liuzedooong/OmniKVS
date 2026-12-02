"""Freeze and independently validate causal FreeInference GPU replay inputs."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'osdi-agent-resident-service-20261123' / 'freeinference'
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PREVIOUS))
sys.path.insert(0, str(PROJECT / 'bench'))

from deployed_budget import classify
from freeze import PIN, item, steps
from joint_endpoints.build_workload import replay_block
from placement_workload.workload import canonical, token_sha

TARGET = ('glm-5.1', 'B')
CONTEXT = 262144
SCHEMA = 'freeinference_natural_causal_v1'
SOURCE = 'https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace/resolve/bb26cf72/release/2026-07-05_2026-07-11/traces/2026-07-08.jsonl.zst'
EXPORT = 'https://github.com/HarvardMadSys/freeinference_agentic_trace/blob/main/export'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def file_sha(path):
    sha = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def write_json(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def load_roots(shard, selected):
    require(file_sha(shard) == PIN, 'unexpected source shard fingerprint')
    result = {}
    with subprocess.Popen(['zstd', '-dc', shard], stdout=subprocess.PIPE) as stream:
        for line in stream.stdout:
            root = json.loads(line)
            if root['session_id'] in selected:
                require(root['session_id'] not in result, 'duplicate source root')
                result[root['session_id']] = root
        require(stream.wait() == 0, 'source shard decompression failed')
    require(result.keys() == selected, 'missing selected source root')
    return result


def selected_cases():
    closure_raw = (PREVIOUS / 'closure.json').read_bytes()
    budget_raw = (PREVIOUS / 'deployed-budget.json').read_bytes()
    closure = json.loads(closure_raw)
    budget = json.loads(budget_raw)
    require(budget['source_sha256'] == PIN, 'prior source fingerprint drift')
    require(closure['analyzer_sha256'] == file_sha(PREVIOUS / 'natural_closure.py')
            and budget['analyzer_sha256'] == file_sha(PREVIOUS / 'deployed_budget.py'),
            'prior analyzer fingerprint drift')
    cases = [(c, b) for c, b in zip(closure['cases'], budget['cases'], strict=True)
             if b['fits']]
    require(len(cases) == budget['fitting_fixed_arena'] == 9, 'geometry selection drift')
    signatures = Counter(tuple(sorted(c['roots'])) for c, _ in cases)
    groups = {name: signature for name, (signature, count) in
              zip(('A', 'B'), signatures.most_common(), strict=True)}
    require(sorted(signatures.values()) == [1, 8]
            and all(len(group) == 3 for group in groups.values())
            and len(set(groups['A']) & set(groups['B'])) == 1, 'unexpected cohort membership')
    return cases, groups, budget, {'closure_sha256': digest(closure_raw),
                                    'deployed_budget_sha256': digest(budget_raw)}


def edge(node, start_ms, reason):
    lag = start_ms - node['source_end_ms']
    require(lag >= 0, f"negative source gap from {node['id']}")
    return {'id': node['id'], 'lag_ms': lag, 'reason': reason}


def make_node(session_id, request, deps):
    step = request['step']
    key = f'{session_id}-{step}'
    ids = request['block_ids']
    provider_tokens = request.get('provider_tokens') or {}
    output = provider_tokens.get('completion')
    input_tokens = len(ids) * 16
    start, end = request['start_ms'], request['end_ms']
    require(end >= start, f'negative request duration {key}')
    target = (request['model'], request['provider']) == TARGET
    if target:
        require(input_tokens > 0 and isinstance(output, int) and output > 0
                and input_tokens + output <= CONTEXT and end > start,
                f'target request is not executable at context {CONTEXT}: {key}')
    return dict(id=key, key=key, kind='target' if target else 'external', deps=deps,
                session_id=session_id, source_step=step, source_start_ms=start, source_end_ms=end,
                provider=request['provider'], model=request['model'], input=input_tokens, output=output,
                provider_prompt_tokens=provider_tokens.get('prompt'),
                provider_cached_tokens=provider_tokens.get('cached'),
                source_ttft_ms=request['ttft_ms'], source_stream=request['stream'],
                turn_index=request['turn_index'], step_trigger=request['step_trigger'],
                link_reason=request['link_reason'],
                source_mutation=(request.get('mutation') or {}).get('transition'),
                source_finish_reason=request['finish_reason'],
                source_block_sha256=digest(canonical(ids)),
                source_tool_count=len(request['tool_calls']))


def source_gap_reason(request, previous):
    if (request['step_trigger'], request['link_reason']) == ('tool', 'tool_call_id'):
        require(previous['tool_calls'], 'tool continuation without a preceding tool')
        return 'tool_result_gap'
    if (request['step_trigger'], request['link_reason']) == ('user', 'assistant_message'):
        return 'user_turn_gap'
    return 'observed_chain_gap'


def build_root(root, payload_requests):
    nodes = []
    sessions = []
    handoffs = []
    turns = []

    def walk(session, entry_edge=None):
        sid = session['session_id']
        requests = session['requests']
        require(requests and requests[0]['start_ms'] == session['start_ms']
                and requests[-1]['end_ms'] == session['end_ms'],
                f'incomplete source session endpoint {sid}')
        require(all(i == q['step'] for i, q in enumerate(requests))
                and all(p['end_ms'] <= q['start_ms'] for p, q in zip(requests, requests[1:])),
                f'non-serial or unordered source session {sid}')
        sessions.append(dict(id=sid, harness=session['harness'], source_start_ms=session['start_ms'],
                             source_end_ms=session['end_ms'], first_id=f'{sid}-0',
                             last_id=f'{sid}-{len(requests)-1}', requests=len(requests)))
        pending = None
        for i, request in enumerate(requests):
            is_root_user = sid == root['session_id'] and request['step_trigger'] == 'user'
            if not i:
                deps = [entry_edge] if entry_edge else []
            elif pending:
                require(not is_root_user, f'child joined across user turns: {sid}-{i}')
                deps = [edge(pending, request['start_ms'], 'nested_result_handoff')]
                pending = None
            else:
                deps = [edge(last, request['start_ms'], source_gap_reason(request, requests[i-1]))]
                if is_root_user:
                    require(deps[0]['reason'] == 'user_turn_gap', f'unknown new user-turn link: {sid}-{i}')
                    deps[0]['shadow_lag_ms'] = deps[0]['lag_ms']
                    deps[0]['lag_ms'] = 0
            last = make_node(sid, request, deps)
            if is_root_user:
                turn_index = request['turn_index']
                require(turn_index == len(turns), f'nonconsecutive user turns: {sid}-{i}')
                last['absolute_floor_ms'] = request['start_ms']
                turns.append(dict(turn_index=turn_index, first_id=last['id'], last_id=last['id'],
                                  source_start_ms=request['start_ms'], source_end_ms=request['end_ms']))
            if sid == root['session_id']:
                require(turns and turns[-1]['turn_index'] == request['turn_index'],
                        f'unresolved user turn: {sid}-{i}')
                turns[-1].update(last_id=last['id'], source_end_ms=request['end_ms'])
            nodes.append(last)
            if last['kind'] == 'target':
                require(last['id'] not in payload_requests, f"duplicate target {last['id']}")
                payload_requests[last['id']] = request
            nested = [tool for tool in request['tool_calls'] if tool.get('subagent') is not None]
            if not nested:
                continue
            require(len(nested) == 1 and i+1 < len(requests),
                    f"unresolved child dispatch at {last['id']}")
            tool = nested[0]
            child = tool['subagent']
            following = requests[i+1]
            gap = following['start_ms'] - request['end_ms']
            require(child['user_id'] == session['user_id'] and tool['outcome'] == 'ok'
                    and isinstance(tool['result_tokens'], int) and tool['result_tokens'] > 0
                    and tool['latency_ms'] == gap
                    and request['end_ms'] <= child['start_ms'] <= child['end_ms'] <= following['start_ms']
                    and source_gap_reason(following, request) == 'tool_result_gap'
                    and request['turn_index'] == following['turn_index'],
                    f"unresolved child result handoff at {last['id']}")
            spawn = edge(last, child['start_ms'], 'nested_spawn')
            pending = walk(child, spawn)
            handoffs.append(dict(parent_id=last['id'], child_session_id=child['session_id'],
                                 child_first_id=f"{child['session_id']}-0", child_last_id=pending['id'],
                                 continuation_id=f'{sid}-{i+1}', tool_name=tool['name'],
                                 tool_call_index=tool['call_index'], tool_result_tokens=tool['result_tokens'],
                                 tool_outcome=tool['outcome'], enclosing_gateway_gap_ms=gap,
                                 pre_child_ms=spawn['lag_ms'],
                                 child_source_span_ms=child['end_ms'] - child['start_ms'],
                                 post_child_ms=following['start_ms'] - child['end_ms'],
                                 sibling_tools=[{k: sibling[k] for k in
                                                 ('call_index', 'name', 'outcome', 'latency_ms', 'result_tokens')}
                                                for sibling in request['tool_calls'] if sibling is not tool]))
        require(not pending, f'unjoined child at source endpoint {sid}')
        return last

    last = walk(root)
    rid = root['session_id']
    end = root['end_ms']
    terminal = f'{rid}-terminal'
    nodes.append(dict(id=terminal, key=terminal, kind='root_terminal', session_id=rid,
                      source_start_ms=end, source_end_ms=end, deps=[edge(last, end, 'root_terminal')]))
    return dict(root=rid, harness=root['harness'], source_start_ms=root['start_ms'], source_end_ms=end,
                source_span_ms=end - root['start_ms'], terminal_id=terminal,
                sessions=sessions, turns=turns, nested_handoffs=handoffs, nodes=nodes)


def release_spec(roots):
    origin = min(root['source_start_ms'] for root in roots.values())
    return dict(source_origin_ms=origin,
                root_release_offsets_ms={rid: root['source_start_ms'] - origin for rid, root in roots.items()})


def source_windows(cases, roots, raw_roots, budget):
    source_steps = {rid: steps(raw) for rid, raw in raw_roots.items()}
    all_nodes = [node for root in roots.values() for node in root['nodes'] if node['kind'] != 'root_terminal']
    by_id = {node['id']: node for node in all_nodes}
    window_rows = {}
    for case, budget_case in cases:
        def lookup(row):
            step = source_steps[row['session']][row['step']]
            require(row == item(step) and step['eligible'] and step['group'] == TARGET, 'source item drift')
            return step

        origin, *peers = map(lookup, [case['target'], *case['peers']])
        require(case['group'] == list(TARGET) and budget_case['target'] == case['target']
                and {s['id'] for s in [origin, *peers]} == set(case['roots']),
                'candidate cohort/source route drift')
        require(classify(origin, peers, budget['charged_tokens']) ==
                {k: v for k, v in budget_case.items() if k != 'target'}, 'geometry no longer matches')
        require(origin['tool'] and origin['reuse'] > 0 and origin['idx'] > 0,
                'window is not a same-route tool return')
        require(all(peer['start'] < origin['start'] < peer['end'] for peer in peers),
                'window gateway overlap drift')
        at = origin['start']
        key = f"{origin['id']}-{origin['idx']}"
        peer_ids = [f"{row['id']}-{row['idx']}" for row in peers]
        inflight = sorted(node['id'] for node in all_nodes
                          if node['source_start_ms'] <= at < node['source_end_ms'])
        require(key in inflight and all(peer in inflight for peer in peer_ids),
                'window contributors are not in the frozen graph')
        window_rows[key] = dict(id=key, target=key, donor=f"{origin['id']}-{origin['idx']-1}", peers=peer_ids,
                                source_start_ms=at, source_end_ms=origin['end'],
                                source_overlap_end_ms=min(row['end'] for row in [origin, *peers]),
                                source_union_inflight=inflight,
                                source_union_target_inflight=[key for key in inflight
                                                              if by_id[key]['kind'] == 'target'],
                                **{k: v for k, v in budget_case.items() if k not in ('target', 'fits')})
    return window_rows


def freeze(shard, out):
    cases, groups, budget, marked = selected_cases()
    raw_roots = load_roots(shard, set().union(*groups.values()))
    payload_requests = {}
    roots = {rid: build_root(raw_roots[rid], payload_requests) for rid in sorted(raw_roots)}
    windows = source_windows(cases, roots, raw_roots, budget)
    cohorts = {}
    for name, group in groups.items():
        spec = release_spec({rid: roots[rid] for rid in group})
        spec['windows'] = [windows[f"{c['target']['session']}-{c['target']['step']}"]
                           for c, _ in cases if tuple(sorted(c['roots'])) == group]
        cohorts[name] = spec
    union = release_spec(roots)
    union['windows'] = list(windows.values())
    wire = out / 'wire'
    wire.mkdir(parents=True)
    for root in roots.values():
        for node in root['nodes']:
            if node['kind'] != 'target':
                continue
            request = payload_requests[node['id']]
            namespace = (PIN, node['provider'], node['model'])
            ids = [token for block in request['block_ids'] for token in replay_block(namespace, block)[:16]]
            key = node['key']
            require(len(ids) == node['input'], f'wrong wire input length: {key}')
            rid = 'rev18-target-' + digest(key.encode())[:32]
            payload = dict(rid=rid, input_ids=ids, stream=True,
                           sampling_params=dict(temperature=0, ignore_eos=True, max_new_tokens=node['output']))
            raw = canonical(payload)
            node.update(rid=rid, input_tokens=len(ids), input_ids_sha256=token_sha(ids),
                        payload_sha256=digest(raw))
            (wire / f'{key}.json.gz').write_bytes(gzip.compress(raw, compresslevel=1, mtime=0))
    contract = dict(schema=SCHEMA, source_sha256=PIN, source_uri=SOURCE,
                    target_model=TARGET[0], target_provider=TARGET[1], target_context_length=CONTEXT,
                    source_fingerprints=marked, freeze_script_sha256=file_sha(Path(__file__)),
                    source_block_tokens=16, source_namespace=['source_sha256', 'provider', 'model'],
                    physical_cap_tokens=budget['physical_cap_tokens'], packed_prefix_cap_tokens=budget['max_prefix_tokens'],
                    prev_fixed_arena_charge_tokens=budget['charged_tokens'],
                    cohorts=cohorts, union=union, roots=roots,
                    wire_set_sha256=wire_set_sha256(roots))
    write_json(out / 'contract.json', contract)


def wire_set_sha256(roots):
    return digest(canonical(sorted([node['key'], node['payload_sha256'], node['input_ids_sha256']]
                                   for root in roots.values() for node in root['nodes']
                                   if node['kind'] == 'target')))


def verify(out):
    raw = (out / 'contract.json').read_bytes()
    spec = json.loads(raw)
    require(spec['schema'] == SCHEMA and spec['source_sha256'] == PIN
            and spec['target_context_length'] == CONTEXT
            and spec['wire_set_sha256'] == wire_set_sha256(spec['roots']), 'frozen contract drift')
    profiles = {}
    seen = set()
    expected = set()
    for root_id, root in spec['roots'].items():
        receipts = {}
        dependents = Counter()
        kinds = Counter()
        routes = Counter()
        output_sum = 0
        counts = []
        for node in root['nodes']:
            key = node['id']
            require(key not in seen and key == node['key'], f'duplicate or drifting key: {key}')
            seen.add(key)
            starts = []
            for dependency in node['deps']:
                upstream = dependency['id']
                lag = dependency['lag_ms']
                require(upstream in receipts and lag >= 0, f'invalid dependency for {key}')
                dependents[upstream] += 1
                starts.append(receipts[upstream] + lag)
            start = max([root['source_start_ms'], node.get('absolute_floor_ms', 0), *starts])
            require(start == node['source_start_ms'] and node['source_end_ms'] >= start,
                    f'source-start round-trip differs: {key}')
            receipts[key] = start + node['source_end_ms'] - node['source_start_ms']
            kind = node['kind']
            kinds[kind] += 1
            if kind != 'root_terminal':
                routes[(node['model'], node['provider'])] += 1
            if kind != 'target':
                continue
            expected.add(f'{key}.json.gz')
            body = gzip.decompress((out / 'wire' / f'{key}.json.gz').read_bytes())
            payload = json.loads(body)
            ids = payload['input_ids']
            require(digest(body) == node['payload_sha256'] and token_sha(ids) == node['input_ids_sha256']
                    and len(ids) == node['input'] == node['input_tokens']
                    and all(10000 <= token < 99000 for token in ids)
                    and payload['rid'] == node['rid'] and payload['stream'] is True
                    and payload['sampling_params'] == dict(temperature=0, ignore_eos=True,
                                                           max_new_tokens=node['output'])
                    and 0 < len(ids) + node['output'] <= CONTEXT
                    and (node['model'], node['provider']) == TARGET,
                    f'invalid frozen wire request: {key}')
            output_sum += node['output']
            counts.append((node['input'] + node['output'], key))
        terminal = root['terminal_id']
        require(receipts[terminal] == root['source_end_ms']
                and {k for k in receipts if dependents[k] == 0} == {terminal}
                and sum(not n['deps'] for n in root['nodes']) == 1
                and root['source_span_ms'] == root['source_end_ms'] - root['source_start_ms'],
                f'incomplete root or source terminal drift: {root_id}')
        for item in root['nested_handoffs']:
            require(item['pre_child_ms'] + item['child_source_span_ms'] + item['post_child_ms']
                    == item['enclosing_gateway_gap_ms'], 'child phase double count')
        by_id = {node['id']: node for node in root['nodes']}
        for turn in root['turns']:
            first = by_id[turn['first_id']]
            require(first['absolute_floor_ms'] == turn['source_start_ms']
                    and receipts[turn['last_id']] == turn['source_end_ms'], 'turn closure drift')
            if first['deps']:
                dep, = first['deps']
                require(dep['lag_ms'] == 0
                        and receipts[dep['id']] + dep['shadow_lag_ms'] == turn['source_start_ms'],
                        'user shadow wait differs from source gap')
        last_live = max(node['source_end_ms'] for node in root['nodes'] if node['kind'] == 'target')
        profiles[root_id] = dict(kinds=kinds, routes=[{'model': m, 'provider': p, 'requests': n}
                                                     for (m, p), n in sorted(routes.items())],
                                 source_span_ms=root['source_span_ms'], target_output_tokens=output_sum,
                                 target_max_input_plus_output=max(counts),
                                 target_calls_above_old_196608=sum(n > 196608 for n, _ in counts),
                                 last_live_target_end_ms=last_live,
                                 pure_external_source_tail_ms=root['source_end_ms'] - last_live,
                                 turns=len(root['turns']),
                                 nested_handoffs=len(root['nested_handoffs']))
    require({f.name for f in (out / 'wire').iterdir()} == expected, 'extra or missing frozen wire bodies')
    for cohort in [*spec['cohorts'].values(), spec['union']]:
        origin = cohort['source_origin_ms']
        require(min(cohort['root_release_offsets_ms'].values()) == 0
                and all(origin + offset == spec['roots'][rid]['source_start_ms']
                        for rid, offset in cohort['root_release_offsets_ms'].items()),
                'cohort rewrites natural arrival clock')
    receipt = dict(status='CAUSAL_SOURCE_AND_WIRE_CPU_PASS', contract_sha256=digest(raw),
                   source_sha256=PIN, wire_set_sha256=spec['wire_set_sha256'],
                   freeze_script_sha256=file_sha(Path(__file__)),
                   root_count=len(profiles), source_session_count=sum(len(r['sessions']) for r in spec['roots'].values()),
                   windows=sum(len(c['windows']) for c in spec['cohorts'].values()),
                   target_calls=len(expected), external_calls=sum(p['kinds']['external'] for p in profiles.values()),
                   target_output_tokens=sum(p['target_output_tokens'] for p in profiles.values()),
                   compressed_wire_bytes=sum((out / 'wire' / fn).stat().st_size for fn in expected),
                   profiles=profiles)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    prep = actions.add_parser('prepare')
    prep.add_argument('shard', type=Path)
    prep.add_argument('out', type=Path)
    check = actions.add_parser('verify')
    check.add_argument('out', type=Path)
    opts = parser.parse_args()
    if opts.action == 'prepare':
        freeze(opts.shard, opts.out)
        result = verify(opts.out)
        write_json(opts.out / 'cpu-validation.json', result)
    else:
        result = verify(opts.out)
        require(result == json.loads((opts.out / 'cpu-validation.json').read_bytes()),
                'CPU verification receipt drift')
    print(json.dumps(result))
