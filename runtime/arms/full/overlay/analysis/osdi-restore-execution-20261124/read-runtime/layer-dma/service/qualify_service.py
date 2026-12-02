"""Controlled genuine 29K Host suffix with the original three frozen input streams."""
import argparse
import asyncio
import gzip
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[4]
EXPERIMENT = HERE.parents[2]
NATURAL = EXPERIMENT.parent / 'osdi-natural-agent-critical-path-20261124'
sys.path[:0] = [str(NATURAL / 'missing_suffix'), str(NATURAL)]
import qualify
import run_natural as natural
import run_host_arm as host
import adapter


HEAD, HOST, CAP = 104448, 29184, 393216
ENDPOINT = HEAD + HOST
SOURCES = {
    'target': 'd220c10c64997b82e23fc128bad3db02-44',
    'peer': 'c4b7aa0785b3c1b60bcabe0baf5d8df2-22',
    'short_peer': '44ed8bcdf2d995db73926fe3aa076b46-149',
}
PRIME = ('middle', 'donor', 'prime_peer', 'prime_short_peer')
FULL = ('peer', 'short_peer', 'target')
SHORT_OUTPUTS = 384
NATIVE_DISABLED_RID = 'never-select-native-control'


def load_wire():
    contract, _ = natural.load(NATURAL / 'contract.json')
    nodes = {n['key']: n for root in contract['roots'].values() for n in root['nodes'] if n['kind'] == 'target'}
    rows = {}
    for alias, key in SOURCES.items():
        raw = gzip.decompress((NATURAL / 'wire' / (key + '.json.gz')).read_bytes())
        body = json.loads(raw)
        node = nodes[key]
        if (natural.sha(raw) != node['payload_sha256'] or body['rid'] != node['rid']
                or qualify.base.token_sha(body['input_ids']) != node['input_ids_sha256']):
            raise ValueError('raw-wire source contract drift ' + key)
        if len(body['input_ids']) != dict(target=135232, peer=108640, short_peer=152736)[alias]:
            raise ValueError('frozen geometry drift ' + key)
        rows[alias] = dict(body=body, raw_sha256=node['payload_sha256'], node=node)
    return rows


def fixture():
    sealed = load_wire()
    rows = {}

    def add(key, source, end=None):
        record = sealed[source]
        body = dict(record['body'])
        body['sampling_params'] = dict(body['sampling_params'])
        if end is not None:
            body['rid'] = 'rev18-target-dma-prime-' + key
            body['input_ids'] = body['input_ids'][:end]
            body['sampling_params']['max_new_tokens'] = 1
        elif key != 'target':
            body['sampling_params']['max_new_tokens'] = SHORT_OUTPUTS
        rows[key] = dict(key=key, root='natural-dma-isolated', turn=key, rid=body['rid'],
                         input_tokens=len(body['input_ids']), output=body['sampling_params']['max_new_tokens'],
                         input_ids_sha256=qualify.base.token_sha(body['input_ids']),
                         payload_sha256=qualify.base.sha(qualify.base.canonical(body)),
                         original_payload_sha256=record['raw_sha256'], payload=body)

    add('middle', 'target', HEAD + 1)
    add('donor', 'target', ENDPOINT + 1)
    add('prime_peer', 'peer', 107777)
    add('prime_short_peer', 'short_peer', 152065)
    for key in FULL:
        add(key, key)
    return rows


def prepare_fixture(arm, out, manifest, name, target, eligible_rid, *, prewarm):
    path, shell_file = out / 'resident-profile.json', out / 'server.sh'
    profile = json.loads(path.read_bytes())
    shell = shell_file.read_text()
    old_marks = []
    for key, base_path in (('scheduler', None), ('layer_dma_trace', 'bench/natural_pressure/service_trace.py')):
        if base_path is None:
            out_file = Path(arm.mappings[key][1].rsplit(':', 2)[0])
            mount_target = arm.mappings[key][1].rsplit(':', 2)[1]
        else:
            stock, = [m for m in arm.orig_mount(manifest, out, name, out / 'unused')
                      if m.endswith('/' + base_path + ':ro')]
            src, mount_target, _ = stock.rsplit(':', 2)
            out_file = out / 'launch-sources/resident/service_trace_dma.py'
            out_file.write_bytes(Path(src).read_bytes())
            arm.mappings[key] = (stock, f'{out_file}:{mount_target}:ro')
        if not out_file.is_relative_to(out / 'launch-sources'):
            raise ValueError('qualification touches a source outside the fresh arm')
        old = qualify.get_sha(out_file)
        source = out_file.read_text()
        if key == 'scheduler':
            marker = '        self.process_pending_chunked_abort()\n'
            source = adapter.once(source, marker, '        from fixture_evict import prepare_gap\n'
                                  '        prepare_gap(self, running_batch)\n' + marker)
            if prewarm:
                marker = '        pipe_writer.send(scheduler.get_init_info())\n'
                source = adapter.once(source, marker,
                                      '        from layer_dma_warmup import warm_scheduler\n'
                                      '        warm_scheduler(scheduler)\n' + marker)
        else:
            marker = '        if _anchor is None or not count or not batch.forward_mode.is_extend():\n'
            source = adapter.once(source, marker,
                '        extend = bool(count and batch.forward_mode.is_extend())\n'
                f'        decode = batch.forward_mode.is_decode() and any(r.rid == {target!r} for r in batch.reqs)\n'
                '        if _anchor is None or not (extend or decode):\n')
            source = adapter.once(source, '        end(event, "prefill", launch_ns=issued,',
                '        end(event, "prefill" if extend else "decode_layer_dma", launch_ns=issued,\n'
                '            ran_graph=result.can_run_cuda_graph,')
        compile(source, str(out_file), 'exec')
        out_file.write_text(source)
        digest = qualify.get_sha(out_file)
        old_marks.append((digest, mount_target))
        shell = shell.replace(old, digest)
        profile['source_sha256'][key] = dict(prior_sha256=old, overlay_sha256=digest, target=mount_target)
    helpers = [('dma_fixture_evict','fixture_evict.py')]
    if prewarm:
        helpers.append(('dma_boot_warmup','layer_dma_warmup.py'))
        shell = adapter.once(shell, 'export OSDI_LAYER_DMA_AUDIT_FRAMES=1\n',
                             'export OSDI_LAYER_DMA_AUDIT_FRAMES=1\nexport OSDI_LAYER_DMA_WARM=1\n')
    for key, filename in helpers:
        helper = out / 'launch-sources/layer-dma' / filename
        helper.write_bytes((HERE / filename).read_bytes())
        compile(helper.read_bytes(), str(helper), 'exec')
        path_in_worker = '/work/' + str((HERE / filename).relative_to(PROJECT))
        arm.mappings[key] = (None, f'{helper}:{path_in_worker}:ro')
        identity = qualify.get_sha(helper)
        profile['source_sha256'][key] = dict(overlay_sha256=identity, target=path_in_worker)
        old_marks.append((identity, path_in_worker))
    for mark in ('CAP', 'HIGH', 'LOW'):
        rewritten, n = re.subn(rf'^export OSDI_SSD_{mark}_GIB=[0-9]+$',
                               f'export OSDI_SSD_{mark}_GIB={dict(CAP=8,HIGH=7,LOW=6)[mark]}', shell,
                               flags=re.MULTILINE)
        if n != 1:
            raise ValueError('qualification RAM backing ceiling drift')
        shell = rewritten
    shell = adapter.once(shell, 'export MISSING_SUFFIX_TARGET_RID=\n',
                         f'export MISSING_SUFFIX_TARGET_RID={eligible_rid}\n')
    for digest, check in old_marks:
        shell = adapter.once(shell, 'export GPU_TIMING=1\n',
                             f'export GPU_TIMING=1\nprintf "%s  %s\\n" {digest} {check} | sha256sum -c -\n')
    server = out / 'server.sh'
    server.write_text(shell)
    profile.update(qualification=True, dma_fixture_scope='only source preparation uses explicit native eviction',
                   fixture_native_head=HEAD, fixture_host_suffix=HOST, fixture_cap=CAP,
                   fixture_missing_suffix_eligible_rid=eligible_rid, startup_dma_prewarm=prewarm)
    qualify.base.write(path, profile)


def qualification(mode, *, prewarm):
    def create(cap, eligible_rid):
        target = load_wire()['target']['body']['rid']
        native_only = mode == 'native'
        if cap != CAP or eligible_rid != (NATIVE_DISABLED_RID if native_only else target):
            raise ValueError('qualification runtime identity drift')
        stock = adapter.load(EXPERIMENT / 'frontier-service/adapter.py', 'dma_qual_frontier')
        arm = stock.create_arm(natural, host, qualify.base)
        before_prepare, before_install = arm.prepare, arm.install

        def prepare(out, manifest, direct, port):
            name = before_prepare(out, manifest, direct, port)
            adapter.attach(arm, out, qualify.base, mode='mapped' if native_only else mode, source_audit=True)
            prepare_fixture(arm, out, manifest, name, target, eligible_rid, prewarm=prewarm)
            return name

        def install(name):
            before_install(name)
            ready = qualify.base.ready

            def verify(out, container, port, uuid):
                ready(out, container, port, uuid)
                arm.verify_physical_budget(out)
                if prewarm and not (out / 'dma-startup-complete').is_file():
                    raise RuntimeError('worker readiness lacks completed and released DMA prewarm')

            qualify.base.ready = verify

        arm.prepare, arm.install = prepare, install
        return arm

    return create


def published_nodes(out, rows):
    base = qualify.base
    steps = base.tail_lines(out / 'host-compression.jsonl', 32 * 2**20)
    acks = base.tail_lines(out / 'placement-policy.jsonl', 32 * 2**20)
    protected = {n['node'] for e in acks if e.get('event') == 'osdi_placement_native_host_published'
                 for n in e['after']['nodes']
                 if n['full_host_indices'] > 0 and n['mamba_host_indices'] == 1
                 and n['backuped_identity_registered'] and n['endpoint_page_digest']}
    nodes = {}
    for key, depth in (('middle', HEAD), ('donor', ENDPOINT)):
        choices = set()
        for step in steps:
            if (step.get('event') == 'osdi_frontier_step'
                    and step.get('producer_rid') == rows[key]['rid']
                    and step['insert_key_tokens'] == depth):
                choices.update(node for tokens, node in zip(step['action_depths'], step['nodes'], strict=True)
                               if tokens == depth)
            if (step.get('event') == 'osdi_finish_checkpoint_backup' and step.get('rid') == rows[key]['rid']
                    and step['protected_tokens'] == depth):
                choices.add(step['node'])
        candidates = choices & protected
        if len(candidates) != 1:
            raise ValueError('missing or ambiguous exact native FULL+Mamba publication for ' + key)
        nodes[key], = candidates
    return nodes


async def replay(out, port, rows, mode):
    base = qualify.base
    timeline = qualify.weka.Timeline(out)
    active = []
    seeds = {}

    async def send(key):
        row = rows[key]
        return await qualify.weka.send(out, port, row, base.canonical(row['payload']), timeline)

    def start(key):
        proc = asyncio.create_task(send(key))
        active.append(proc)
        return proc

    try:
        for key in PRIME:
            seeds[key] = await asyncio.wait_for(send(key), 300)
            await asyncio.to_thread(base.quiescence, out, seeds[key]['end_wall_ns']/1e9, timeout=90)
            if key == 'donor':
                node = published_nodes(out, rows)
                base.write(out / 'dma-gap-source.next', dict(head_node=node['middle'], source_node=node['donor']))
                (out / 'dma-gap-source.next').rename(out / 'dma-gap-source.json')
                await qualify.condition((out / 'dma-gap-evicted.json').exists)
        first = start('peer')
        await qualify.condition(lambda: timeline.inflight.get('peer', 0) >= 8, timeout=40)
        second = start('short_peer')
        await qualify.condition(lambda: timeline.inflight.get('short_peer', 0) >= 1, timeout=40)
        if first.done() or second.done() or timeline.inflight.get('peer', 0) < 8:
            raise RuntimeError('both clients must emit actual SSE before target offer')
        timeline.emit('dma_peers_before_target', inflight=dict(timeline.inflight))
        target = start('target')
        completed = await asyncio.wait_for(asyncio.gather(first, second, target), 120)
        await asyncio.to_thread(base.quiescence, out, max(r['end_wall_ns'] for r in completed)/1e9, timeout=90)
        base.write(out / 'dma-fixture-client.json',
                   dict(inputs={k: {f: v for f, v in row.items() if f != 'payload'} for k, row in rows.items()},
                        prepared_keys=list(seeds), actual_keys=[r['key'] for r in completed]))
    finally:
        for proc in active:
            if not proc.done():
                proc.cancel()
        await asyncio.gather(*active, return_exceptions=True)
        timeline.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument('--transport', required=True, choices=('mapped', 'dma', 'native'))
    parser.add_argument('--prewarm', action='store_true')
    parsed, extra = parser.parse_known_args()
    if parsed.prewarm and parsed.transport == 'native':
        raise ValueError('this startup prewarm qualifies the mapped/DMA pair')
    rows = fixture()
    qualify.HERE = HERE
    qualify.TARGET, qualify.CAP = rows['target']['rid'], CAP
    qualify.PORT = dict(mapped=30785, dma=30786, native=30787)[parsed.transport]
    qualify.Qualification = qualification(parsed.transport, prewarm=parsed.prewarm)
    qualify.fixture, qualify.replay = lambda: rows, replay
    sys.argv = [sys.argv[0], *extra, '--mode', 'native' if parsed.transport == 'native' else 'partial']
    qualify.main()


if __name__ == '__main__':
    main()

