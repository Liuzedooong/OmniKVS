"""Run the small native-capacity missing-suffix fixture with two real decode peers."""
import argparse
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import sys

import adapter as decode_adapter


HERE = Path(__file__).resolve().parent
QUAL = HERE.parents[1] / 'osdi-natural-agent-critical-path-20261124' / 'missing_suffix'
sys.path.insert(0, str(QUAL))
import qualify


STOCK_QUALIFICATION = qualify.Qualification
STOCK_FIXTURE = qualify.fixture
PAGE_TOKENS = 256
SMALL_CAP = qualify.CAP + PAGE_TOKENS
SHORT_PEER = 'missing-suffix-native-short-peer'
RIDS = {qualify.TARGET, qualify.PEER, SHORT_PEER}
OUTPUT_LENGTHS = {'target': 32, 'peer': 256, 'short_peer': 96}


def fixture():
    rows = STOCK_FIXTURE()
    short = qualify.make_row(rows['peer'], 'short_peer', SHORT_PEER, 129, OUTPUT_LENGTHS['short_peer'])
    short['payload']['cache_salt'] = 'missing-qualification-short-distinct-peer'
    short['payload_sha256'] = qualify.base.sha(qualify.base.canonical(short['payload']))
    rows['short_peer'] = short
    assert short['input_tokens'] + short['output'] <= PAGE_TOKENS
    return rows


def prefill_adapter():
    path = HERE.parent / 'prefill-graph/adapter.py'
    spec = importlib.util.spec_from_file_location('b3_prefill_adapter', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def trace_decode(arm, out, manifest, name):
    mounts = arm.orig_mount(manifest, out, name, out / 'unused')
    stock, = [row for row in mounts if row.endswith('/bench/natural_pressure/service_trace.py:ro')]
    original_path, target, _ = stock.rsplit(':', 2)
    original = Path(original_path)
    before = '''        if _anchor is None or not count or not batch.forward_mode.is_extend():
            return old_forward(worker, batch, *args, **kwargs)
'''
    after = '''        extend = bool(count and batch.forward_mode.is_extend())
        decode = batch.forward_mode.is_decode() and any(r.rid == 'missing-suffix-target' for r in batch.reqs)
        if _anchor is None or not (extend or decode):
            return old_forward(worker, batch, *args, **kwargs)
'''
    source = decode_adapter.once(original.read_text(), before, after)
    source = decode_adapter.once(source, '        end(event, "prefill", launch_ns=issued,',
        '        end(event, "prefill" if extend else "decode_b3_qualification", launch_ns=issued,\n'
        '            ran_graph=result.can_run_cuda_graph,')
    path = out / 'launch-sources/resident/service_trace_b3.py'
    compile(source, str(path), 'exec')
    path.write_text(source)
    original_hash, new_hash = decode_adapter.sha(original), decode_adapter.sha(path)
    arm.mappings['b3_service_trace'] = (stock, f'{path}:{target}:ro')
    server = out / 'server.sh'
    server.write_text(server.read_text().replace(original_hash, new_hash))
    profile_path = out / 'resident-profile.json'
    profile = json.loads(profile_path.read_bytes())
    profile['source_sha256']['b3_service_trace'] = dict(prior_sha256=original_hash,
            overlay_sha256=new_hash, target=target)
    profile['b3_fixture'] = dict(input_tokens_short=129, max_output_tokens_short=96,
                                extra_native_pages=1, page_tokens=PAGE_TOKENS)
    qualify.base.write(profile_path, profile)


def qualification(route):
    class B3Qualification(STOCK_QUALIFICATION):
        def prepare(self, out, manifest, direct, port):
            name = super().prepare(out, manifest, direct, port)
            prefill_adapter().attach(self, out)
            decode_adapter.attach(self, out, max_added_bytes=64 * 2**20,
                                  enable_route=route, include_batch4=True)
            trace_decode(self, out, manifest, name)
            return name
    return B3Qualification


async def replay(out, port, rows, mode):
    if mode != 'partial':
        raise ValueError('both functional arms must use identical missing-suffix admission')
    base = qualify.base
    timeline = qualify.weka.Timeline(out)
    in_flight = []

    async def send(key):
        row = rows[key]
        return await qualify.weka.send(out, port, row, base.canonical(row['payload']), timeline)

    def start(key):
        job = asyncio.create_task(send(key))
        in_flight.append(job)
        return job

    try:
        for key in ('middle', 'donor'):
            receipt = await asyncio.wait_for(send(key), 165)
            base.quiescence(out, receipt['end_wall_ns'] / 1e9, timeout=65)
        events = base.tail_lines(out / 'host-compression.jsonl', 16 * 2**20)
        node, = [e['node'] for e in events if e.get('rid') == rows['donor']['rid']
                 and e['event'] == 'osdi_finish_checkpoint_backup' and e['protected_tokens'] == 8192]
        setup = out / 'mirror-control.next'
        setup.write_text(json.dumps(['initial', node]))
        setup.replace(out / 'mirror-control')
        await qualify.condition((out / 'mirror-initial-complete').exists)
        peer = start('peer')
        await qualify.condition(lambda: timeline.inflight.get('peer', 0) >= 8)
        short = start('short_peer')
        await qualify.condition(lambda: timeline.inflight.get('short_peer', 0) >= 1)
        if peer.done() or short.done() or timeline.inflight.get('peer', 0) < 8:
            raise RuntimeError('both real SSE peers must be decoding when the target is offered')
        timeline.emit('both_peers_before_target', inflight=dict(timeline.inflight))
        target = start('target')
        completed = await asyncio.wait_for(asyncio.gather(peer, short, target), 165)
        base.quiescence(out, max(x['end_wall_ns'] for x in completed) / 1e9, timeout=65)
        # Reuse the established native-refusal, exact component and slab proof.
        qualify.verify_residency(out, rows, [completed[0], completed[-1]])
        base.write(out / 'b3-client-proof.json', dict(receipts=completed,
            fixture={key: row['payload_sha256'] for key, row in rows.items()}))
    finally:
        for job in in_flight:
            if not job.done():
                job.cancel()
        await asyncio.gather(*in_flight, return_exceptions=True)
        timeline.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument('--route', required=True, choices=('on', 'off'))
    options, rest = parser.parse_known_args()
    qualify.Qualification = qualification(options.route == 'on')
    qualify.fixture = fixture
    qualify.replay = replay
    qualify.CAP = SMALL_CAP
    default_port = 30778 if options.route == 'on' else 30779
    qualify.PORT = int(os.environ.get('RESIDENT_QUAL_PORT', default_port))
    sys.argv = [sys.argv[0], *rest]
    qualify.main()


if __name__ == '__main__':
    main()
