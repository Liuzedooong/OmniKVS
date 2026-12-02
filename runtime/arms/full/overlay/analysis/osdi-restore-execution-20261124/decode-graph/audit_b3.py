"""Verify both live three-request batches, physical capture and ordered SSE parity."""
import argparse
import hashlib
import json
from pathlib import Path


RIDS = {'missing-suffix-native-peer', 'missing-suffix-native-short-peer', 'missing-suffix-target'}
OUTPUTS = {'peer': 256, 'short_peer': 96, 'target': 32}
SAMPLED_STEPS = {1, 2, 8, 16, 31}
MIN_REAL_B3_STEPS = 8
PHYSICAL_GRAPH_ALLOWANCE = 64 * 2**20


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def events(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_arm(path, route):
    require((path / 'arm-drained').is_file(), 'arm did not terminate and drain ' + str(path))
    selected = {'profile': path / 'resident-profile.json', 'client': path / 'b3-client-proof.json',
                'resident': path / 'missing-suffix-proof.json', 'trace': path / 'residency.jsonl',
                'service': path / 'host-compression.jsonl', 'timeline': path / 'client-timeline.jsonl'}
    profile = load(selected['profile'])
    graph = profile['missing_suffix_decode_graph']
    require(graph['routed'] is route and graph['capture_batch_sizes'] == [1, 2, 4]
            and graph['max_added_capture_bytes'] == PHYSICAL_GRAPH_ALLOWANCE, 'capture contract changed')
    require(profile['native_cap_tokens'] == profile['total_cap_equivalent_tokens'] == 14080
            and profile['charged_full_pages'] == 0, 'physical cache cap changed')
    require(load(selected['resident'])['status'] == 'MISSING_SUFFIX_QUALIFICATION_PASS',
            'the original native rejection or slab proof failed')
    proof = load(selected['client'])
    receipts = {row['key']: row for row in proof['receipts']}
    require(OUTPUTS.keys() == receipts.keys() and RIDS == {r['rid'] for r in receipts.values()},
            'exact three real requests required')
    for key, count in OUTPUTS.items():
        row = receipts[key]
        raw = path / (key + '.sse')
        require(row['sse_done'] and row['meta']['num_retractions'] == 0
                and len(row['output_ids']) == row['meta']['completion_tokens'] == count
                and proof['fixture'][key] == row['payload_sha256'] and row['response_sha256'] == sha(raw),
                'missing actual complete SSE provenance for ' + key)
        selected[key] = raw
    target = receipts['target']
    live, = [row for row in events(selected['timeline']) if row['event'] == 'both_peers_before_target']
    require(live['inflight']['peer'] >= 8 and live['inflight']['short_peer'] >= 1,
            'both peers must emit actual streaming progress before target offer')
    require(all(receipts[key]['first_token_monotonic_ns'] < target['wire_monotonic_ns']
                < receipts[key]['end_monotonic_ns'] for key in ('peer', 'short_peer')),
            'target wire does not overlap both emitted live flows')

    records = list(events(selected['trace']))
    captures = [row for row in records if row['event'] == 'missing_suffix_decode_graph_capture']
    require(sorted(row['batch_size'] for row in captures) == [1, 2, 4]
            and all(row['segments'] == 17 and row['attention_breaks'] == 16
                    and row['limit_bytes'] == PHYSICAL_GRAPH_ALLOWANCE
                    and row['native_engine'] == 'FullCudaGraphBackend' for row in captures),
            'required stock full and private capture shapes did not materialize')
    graph_bytes = captures[-1]['cumulative_charged_bytes']
    require(0 <= graph_bytes <= PHYSICAL_GRAPH_ALLOWANCE, 'capture exceeded budget')
    replay = [row for row in records if row['event'] == 'missing_suffix_decode_graph_replay']
    qualified = [row for row in replay if row['batch_size'] == 3 and row['graph_batch_size'] == 4]
    if route:
        require(len(qualified) >= 2 and all(row['layer_calls'] == 16 and row['rid'] == target['rid']
            and row['step'] in SAMPLED_STEPS and row['unchanged_gdn_graph'] for row in qualified),
            'no repeated true B3 decode consumption in B4 capture')
    else:
        require(not replay, 'route-off used the private graph')
    logical = [row['kv_logical_tokens'] for row in qualified]
    require(all(a < b for a, b in zip(logical, logical[1:])), 'private CSR did not advance')
    release, = [row for row in records if row['event'] == 'missing_suffix_slab_released'
                and row['rid'] == target['rid']]
    require(release['slab']['used_bytes'] == 0 and release['slab']['active_references'] == 0
            and not release['slab']['poisoned'] and release['slab']['quarantined_leases'] == 0
            and (not replay or release['wall_ns'] > replay[-1]['wall_ns']), 'private slab not cleanly released')

    timings = [row for row in events(selected['service']) if row['event'] == 'hq_cuda_interval'
               and target['rid'] in row.get('rids', ())]
    require(any(row['operation'] == 'prefill' and row['end_ns'] > row['start_ns'] for row in timings),
            'missing positive target prefill CUDA event')
    b3_batches = [row for row in timings if row['operation'] == 'decode_b3_qualification'
                  and len(row['rids']) == 3 and set(row['rids']) == RIDS]
    require(len(b3_batches) >= MIN_REAL_B3_STEPS and all(
                row['ran_graph'] is route and row['end_ns'] > row['start_ns'] for row in b3_batches),
            'insufficient real B3 batches in the requested CUDA graph or eager route')
    require(len({row['forward_iter'] for row in b3_batches}) == len(b3_batches), 'duplicate B3 batch evidence')
    return {'hashes': {name: sha(file) for name, file in selected.items()}, 'route': route,
            'profile_sources': {name: info['overlay_sha256'] for name, info in profile['source_sha256'].items()},
            'fixture': proof['fixture'], 'capture_bytes': graph_bytes, 'capture': captures,
            'positive_three_request_decode_batches': len(b3_batches), 'sampled_b3_consumer_replay': qualified,
            'release': release, 'receipts': receipts}


def compare(on_path, off_path):
    on, off = audit_arm(on_path, True), audit_arm(off_path, False)
    require(on['profile_sources'] == off['profile_sources'] and on['fixture'] == off['fixture'],
            'route-on and route-off did not use identical source and request input')
    require(on['capture_bytes'] == off['capture_bytes'], 'device capture charges differ')
    result = {}
    for key, row in on['receipts'].items():
        prior = off['receipts'][key]
        require(row['payload_sha256'] == prior['payload_sha256'] and row['output_ids'] == prior['output_ids'],
                'ordered model output diverged for ' + key)
        result[key] = dict(rid=row['rid'], length=len(row['output_ids']), output_sha256=row['output_sha256'])
    for audit in (on, off):
        del audit['receipts']
    return dict(status='MISSING_SUFFIX_B3_CORRECTNESS_PASS', output_parity=result,
                route_on=on, route_off=off)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('on', type=Path)
    parser.add_argument('off', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    rendered = json.dumps(compare(args.on, args.off), indent=2) + '\n'
    if args.out is not None:
        with args.out.open('x') as stream:
            stream.write(rendered)
    print(rendered, end='')


if __name__ == '__main__':
    main()
