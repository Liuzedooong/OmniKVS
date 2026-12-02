"""Prepare or run the isolated missing-suffix qualification through native scheduling."""
import argparse
import asyncio
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from missing_suffix.overlay import MissingSuffixArm, ROOT, base, get_sha, replace
from qualify_host import PORT, make_row, weka
from qualify_mirror import condition


TARGET = 'missing-suffix-target'
PEER = 'missing-suffix-native-peer'
CAP = 13824


class Qualification(MissingSuffixArm):
    def prepare(self, out, manifest, direct, port):
        name = super().prepare(out, manifest, direct, port)
        server = out / 'server.sh'
        profile = out / 'resident-profile.json'
        data = json.loads(profile.read_bytes())
        mount = self.mappings['scheduler'][1]
        filename, _, _ = mount.rsplit(':', 2)
        path = Path(filename)
        before = get_sha(path)
        anchor = '        self.process_pending_chunked_abort()\n'
        source = replace(path.read_text(), anchor,
                         '        from mirror_qualify_hook import maybe_evict\n'
                         '        maybe_evict(self, running_batch)\n' + anchor)
        compile(source, filename, 'exec')
        path.write_text(source)
        after = get_sha(path)
        original = server.read_text().replace(before, after)
        for mark, amount in (('CAP', 8), ('HIGH', 7), ('LOW', 6)):
            original, count = re.subn(rf'^export OSDI_SSD_{mark}_GIB=[0-9]+$',
                                      f'export OSDI_SSD_{mark}_GIB={amount}', original, flags=re.MULTILINE)
            if count != 1:
                raise RuntimeError('qualification RAM backing ceiling drift')
        original = original.replace('export RESIDENT_HOST=1\n',
                                    f'export RESIDENT_HOST=1\nexport MISSING_SUFFIX_PEAK_RID={TARGET}\n')
        server.write_text(original)
        data['source_sha256']['scheduler']['overlay_sha256'] = after
        upstream = ROOT / 'analysis' / 'osdi-agent-resident-service-20261123' / 'engine' / 'mirror_qualify_hook.py'
        frozen = out / 'launch-sources' / 'resident' / upstream.name
        frozen.write_bytes(upstream.read_bytes())
        target = '/work/' + str(upstream.relative_to(ROOT))
        self.mappings['missing_qual_evict'] = (None, f'{frozen}:{target}:ro')
        data['source_sha256']['missing_qual_evict'] = dict(overlay_sha256=get_sha(frozen), target=target)
        data.update(qualification=True, pressure='ordinary FULL admission with a live native peer',
                    forced_evict_scope='private fixture only, before pressure peer and target')
        base.write(profile, data)
        return name


async def replay(out, port, rows, mode):
    timeline = weka.Timeline(out)

    async def send(key):
        row = rows[key]
        return await weka.send(out, port, row, base.canonical(row['payload']), timeline)

    try:
        for key in ('middle', 'donor'):
            complete = await asyncio.wait_for(send(key), 165)
            base.quiescence(out, complete['end_wall_ns'] / 1e9, timeout=65)
        logs = base.tail_lines(out / 'host-compression.jsonl', 16 * 2**20)
        node, = [e['node'] for e in logs if e.get('rid') == rows['donor']['rid']
                 and e['event'] == 'osdi_finish_checkpoint_backup' and e['protected_tokens'] == 8192]
        setup = out / 'mirror-control.next'
        setup.write_text(json.dumps(['initial', node]))
        setup.replace(out / 'mirror-control')
        await condition((out / 'mirror-initial-complete').exists)
        in_flight = asyncio.create_task(send('peer'))
        await condition(lambda: timeline.inflight.get('peer', 0) >= 8)
        actual = asyncio.create_task(send('target'))
        completed = await asyncio.wait_for(asyncio.gather(in_flight, actual), 165)
        base.quiescence(out, max(x['end_wall_ns'] for x in completed) / 1e9, timeout=65)
        if mode == 'partial':
            verify_residency(out, rows, completed)
        else:
            trace = [json.loads(line) for line in (out/'residency.jsonl').read_text().splitlines()]
            peak = [e for e in trace if e['event'] == 'missing_suffix_cuda_peak']
            if not peak or any(e['partial'] for e in peak):
                raise RuntimeError('missing fully-native matched allocator samples')
            base.write(out/'missing-suffix-proof.json', dict(
                status='MISSING_SUFFIX_NATIVE_CONTROL_PASS', receipts=completed, allocator_peaks=peak,
                fixture={k: r['payload_sha256'] for k, r in rows.items()}))
    finally:
        timeline.close()


def verify_residency(out, rows, completed):
    traces = [json.loads(line) for line in (out / 'residency.jsonl').read_text().splitlines()]
    selected = [e for e in traces if e.get('rid') == TARGET]
    by_event = {e['event']: e for e in selected}
    for event in ('missing_suffix_authenticated', 'missing_suffix_admitted', 'missing_suffix_bound',
                  'missing_suffix_decode', 'missing_suffix_slab_released'):
        if sum(e['event'] == event for e in selected) != 1:
            raise RuntimeError('missing or repeated qualification phase: ' + event)
    auth = by_event['missing_suffix_authenticated']
    admit = by_event['missing_suffix_admitted']
    returned = by_event['missing_suffix_slab_released']
    if (auth['head_tokens'] != auth['missing_tokens'] or auth['head_tokens'] != 4096 or
            admit['initial_tokens'] - admit['charged_tokens'] != 4096 or
            not admit['real_lock'] or not admit['native_rejected'] or
            auth['slab_lease_id'] != returned['lease_id'] or
            any(x['meta'].get('num_retractions') != 0 for x in completed)):
        raise RuntimeError('unqualified native lease, consumption or rollback')
    peak = [e for e in selected if e['event'] == 'missing_suffix_cuda_peak']
    if not peak or not any(e['partial'] for e in peak):
        raise RuntimeError('missing partial allocator peak receipt')
    first_request, target = completed
    if not (first_request['wire_monotonic_ns'] < target['wire_monotonic_ns'] <
            first_request['end_monotonic_ns']):
        raise RuntimeError('target did not overlap the real worker peer')
    base.write(out / 'missing-suffix-proof.json', dict(
        status='MISSING_SUFFIX_QUALIFICATION_PASS', source=rows['target']['payload_sha256'],
        correctness_scope='source state, request admission, native head lock and bounded slab lifecycle',
        receipts=completed, allocator_peaks=peak, residency=selected,
        fixture={k: r['payload_sha256'] for k, r in rows.items()}))


def fixture():
    wire, _ = weka.load_wire('631738ac')
    donor = wire['rows']['donor']
    rows = {
        'middle': make_row(donor, 'middle', 'missing-suffix-middle', 4097, 8),
        'donor': make_row(donor, 'donor', 'missing-suffix-donor', 8193, 8),
        'target': make_row(donor, 'target', TARGET, 8226, 32),
        'peer': make_row(wire['rows']['child-356-13'], 'peer', PEER, 8705, 256),
    }
    for key, row in rows.items():
        row['payload']['cache_salt'] = 'missing-qualification-peer' if key == 'peer' else 'missing-qualification'
        row['payload_sha256'] = base.sha(base.canonical(row['payload']))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('--gpu', type=int, choices=(0,), default=0,
                        help='validated strong native GPU index from the source manifest')
    parser.add_argument('--mode', choices=('partial', 'native'), default='partial')
    parser.add_argument('--launch', action='store_true', help='explicitly start the H200 qualification')
    args = parser.parse_args()
    if not re.fullmatch(r'grid-missing-suffix-[a-z0-9-]+', args.run):
        raise ValueError('a unique grid-missing-suffix-* run name is required')
    out = HERE / args.run
    if out.exists():
        raise ValueError('run directory already exists')
    rows = fixture()
    weka.RIDS = tuple(row['rid'] for row in rows.values())
    weka.PORT = PORT
    mode = args.mode
    arm = Qualification(CAP, TARGET if mode == 'partial' else 'never-select-native-control')
    arm.install(args.run)
    source_manifest = base.SOURCE / 'manifest.json'
    manifest = json.loads(source_manifest.read_bytes())
    cfg = manifest['config']
    if cfg['gpu_index'] != args.gpu or not manifest.get('gpu_uuid') or not all(
            cfg.get(key) for key in ('server_cpus', 'client_cpus', 'compute_cpus', 'codec_cpus')):
        raise RuntimeError('missing verified GPU UUID/affinity in the strong native manifest')
    cfg.update(ssd_root='/dev/shm', ssd_cap_gib=8, ssd_high_gib=7, ssd_low_gib=6)
    async def replay_pinned(out, port, payloads):
        previous = os.sched_getaffinity(0)
        os.sched_setaffinity(0, base.cpu_set(cfg['client_cpus']))
        try:
            await replay(out, port, payloads, mode)
        finally:
            os.sched_setaffinity(0, previous)
    weka.replay = base.replay = replay_pinned
    import runtime
    runtime.SSD_ROOT = '/dev/shm'
    if not args.launch:
        relocated = arm.prepare(out, manifest, True, PORT)
        args = arm.mounts(manifest, out, relocated, out / 'preflight-ssd-unused')
        base.write(out / 'qualification-resources.json', dict(
            mode='cpu-prepare-only', gpu_index=cfg['gpu_index'], gpu_uuid=manifest['gpu_uuid'],
            numa_node=cfg['numa_node'], server_cpus=cfg['server_cpus'], client_cpus=cfg['client_cpus'],
            compute_cpus=cfg['compute_cpus'], codec_cpus=cfg['codec_cpus'],
            model_manifest_sha256=get_sha(source_manifest), capacity_tokens=CAP,
            ram_disk='/dev/shm', gpu_started=False, arm=mode))
        if not any('/missing_suffix/execution.py:ro' in mount for mount in args):
            raise RuntimeError('missing actual CUDA runtime overlay mount')
        print(f'MISSING_SUFFIX_CPU_PREPARE_PASS {out}')
        return
    signal.signal(signal.SIGTERM, base.interrupted)
    with ExitStack() as scope:
        for path in (ROOT / 'bench/io.lock', ROOT / f"rev12/gpu{cfg['gpu_index']}.lock"):
            lock = scope.enter_context(path.open('a+'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for resource in base.lock_cpu_resources(SimpleNamespace(**cfg), ROOT):
            scope.enter_context(resource)
        base.inspect_gpu(manifest, PORT)
        observe = ['nvidia-smi', '-i', str(args.gpu), '--query-gpu=timestamp,memory.used,memory.total',
                   '--format=csv,noheader,nounits', '--loop-ms=50']
        stamp = out.with_name(out.name+'-device-memory.csv')
        base.write(out.with_name(out.name+'-launch.json'), dict(
            pid=os.getpid(), mode=mode, port=PORT, gpu_uuid=manifest['gpu_uuid'], image=manifest['image'],
            output=str(out), model_manifest_sha256=get_sha(source_manifest), observer=observe,
            command=[sys.executable, '-Bu', str(Path(__file__).resolve()), args.run, '--gpu', str(args.gpu),
                     '--mode', mode, '--launch']))
        with stamp.open('x') as stream:
            sampler = subprocess.Popen(observe, stdout=stream)
            try:
                base.serve(out, manifest, rows, True, PORT)
            finally:
                sampler.terminate()
                sampler.wait(timeout=10)
        stamp.replace(out/'device-memory.csv')
        (out / 'arm-drained').touch(exist_ok=False)


if __name__ == '__main__':
    main()
