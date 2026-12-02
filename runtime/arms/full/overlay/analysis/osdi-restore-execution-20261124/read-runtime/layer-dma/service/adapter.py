"""Optional transport overlay over the funded, source-authenticated frontier graph."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[4]
EXPERIMENT = HERE.parents[2]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def once(text, before, after):
    if text.count(before) != 1:
        raise ValueError('frozen DMA source anchor drift: ' + before)
    return text.replace(before, after)


def execution(source):
    source = once(source, '    counters_at_stage: dict\n', '    counters_at_stage: dict\n    layer_dma: object = None\n')
    source = once(source, '            done = v9.event()\n', '''            if self.layer_dma is not None:
                self.layer_dma.finish_copy()
            done = v9.event()
''')
    source = once(source, '            self.lease.quarantine(exc)\n',
                  '''            if self.layer_dma is not None:
                self.layer_dma.quarantine(exc)
            self.lease.quarantine(exc)
''')
    source = once(source, '        self.lease.release()\n',
                  '''        if self.layer_dma is not None:
            self.layer_dma.release()
        self.lease.release()
''')
    anchor = "    req.kv.cache_protected_len = shape.head\n"
    return once(source, anchor, '''    from layer_dma_runtime import handle as describe_layer_dma
    owner.layer_dma = describe_layer_dma(req.rid, banks, lease, normal, prepared)
    obj['layer_dma'] = owner.layer_dma
''' + anchor)


def consumer(source):
    return once(source, "    expand(obj['addresses'], obj['layers'].index(layer), work)\n", '''    dma = obj.get('layer_dma')
    index = obj['layers'].index(layer)
    if dma is not None and dma.active:
        dma.expand(index, work)
    else:
        expand(obj['addresses'], index, work)
''')


def replay(source):
    return once(source, '    try:\n        yield\n        if (frame.layers != owner[\'layers\']',
                '''    from layer_dma_runtime import execute_step
    try:
        with execute_step(owner):
            yield
        if (frame.layers != owner['layers']''')


def attach(arm, out, base, *, mode, source_audit=False):
    if mode not in ('mapped', 'dma'):
        raise ValueError('expected mapped or dma')
    server, profile_file = out / 'server.sh', out / 'resident-profile.json'
    shell = server.read_text()
    profile = json.loads(profile_file.read_bytes())
    budget = profile.get('gpu_scratch_and_decode_graph_cap')
    if (budget is None or budget['gg_bytes'] != 448 * 2**20
            or budget['graph_growth_limit'] != 64 * 2**20 or budget['route'] != '1'
            or profile['charged_full_pages'] != 0):
        raise ValueError('requires the 448 MiB GG and 64 MiB decode graph physical account')
    private = out / 'launch-sources'
    checks = []
    for key, transform in (('missing_execution', execution), ('missing_consumer', consumer),
                           ('missing_decode_graph', replay)):
        mounted, target, _ = arm.mappings[key][1].rsplit(':', 2)
        path = Path(mounted)
        if not path.is_relative_to(private):
            raise ValueError('DMA mount must be private to a fresh arm')
        old = sha(path.read_bytes())
        source = transform(path.read_text())
        compile(source, mounted, 'exec')
        path.write_text(source)
        new = sha(path.read_bytes())
        shell = shell.replace(old, new)
        profile['source_sha256'][key]['overlay_sha256'] = new
        checks.append((new, target))
    helper_path = private / 'layer-dma'
    helper_path.mkdir()
    for file in ('layer_dma_plan.py', 'layer_dma_runtime.py'):
        source = (HERE / file).read_bytes()
        saved = helper_path / file
        compile(source, str(saved), 'exec')
        saved.write_bytes(source)
        target = '/work/' + str((HERE / file).relative_to(PROJECT))
        arm.mappings[file] = (None, f'{saved}:{target}:ro')
        profile['source_sha256'][file] = dict(overlay_sha256=sha(source), target=target)
        checks.append((sha(source), target))
    flags = f'export OSDI_LAYER_DMA={int(mode == "dma")}\nexport OSDI_LAYER_DMA_AUDIT_FRAMES={int(source_audit)}\n'
    attest = ''.join("printf '%s  %s\\n' " + digest + ' ' + shlex.quote(path) + ' | sha256sum -c -\n'
                     for digest, path in checks)
    shell = once(shell, 'export GPU_TIMING=1\n', 'export GPU_TIMING=1\n' + flags + attest)
    shell = once(shell, 'export PYTHONPATH=',
                 'export PYTHONPATH=/work/' + str(HERE.relative_to(PROJECT)) + ':')
    profile['layer_dma'] = dict(mode=mode, source_audit=source_audit, lease='optional shared GG double slot',
                                native_pages_added=0, scope='certified missing suffix in breakable decode')
    server.write_text(shell)
    base.write(profile_file, profile)


def create_arm(native, host, base):
    stock = load(EXPERIMENT / 'frontier-service' / 'adapter.py', 'layer_dma_frontier')
    arm = stock.create_arm(native, host, base)
    prepare = arm.prepare
    mode = os.environ.get('OSDI_LAYER_DMA_MODE', 'mapped')

    def wrapped(out, manifest, direct, port):
        name = prepare(out, manifest, direct, port)
        attach(arm, out, base, mode=mode)
        return name

    arm.prepare = wrapped
    return arm

