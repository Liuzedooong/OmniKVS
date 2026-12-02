"""Isolated overlay for returning a request's prefill-only GG tail."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[4]
SOURCE = PROJECT/'rev15/backend-a3/experimental/rev15_resources.py'
SOURCE_SHA = 'ec25a6675b650214414ed0d8480622a0242018fb7a2b2a8de049dab7fe9f81a0'


def load(path,name):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


transport = load(HERE.parent/'service/adapter.py','phase_transport_adapter')


def pool_source(source):
    if hashlib.sha256(source.encode()).hexdigest()!=SOURCE_SHA:
        raise ValueError('GG offset allocator changed')
    source = transport.once(source,'from dataclasses import dataclass\n','from dataclasses import dataclass, replace\n')
    anchor = '''        self._free.append((lease.offset, lease.offset + lease.size))
        self._free.sort()
'''
    source = transport.once(source,anchor,'''        self._return_range(lease.offset,lease.offset+lease.size)

    def _return_range(self,start,end):
        self._free.append((start,end))
        self._free.sort()
''')
    anchor = '    def release(self, lease):\n'
    return transport.once(source,anchor,'''    def shrink(self,lease,requested):
        """Return an exclusive lease's now-idle trailing range."""
        if not isinstance(lease,Lease) or type(requested) is not int or not 0<requested<=lease.requested:
            raise ValueError('invalid exclusive lease shrink')
        retained = -(-requested//self.alignment)*self.alignment
        with self._lock:
            entry = self._entry(lease)
            if entry.refs!={0} or entry.quarantined or self._poison is not None:
                raise ValueError('lease is shared, quarantined or poisoned')
            updated = replace(lease,requested=requested,size=retained)
            entry.lease = updated
            if retained<lease.size:
                self._used -= lease.size-retained
                self._return_range(lease.offset+retained,lease.offset+lease.size)
            return updated

'''+anchor)


def count_returns(source):
    source = transport.once(source, '        self._generation = 0\n',
                            '        self._generation = 0\n        self._return_epoch = 0\n')
    return transport.once(source, '        self._free = merged\n        self._check()\n',
                          '        self._free = merged\n        self._return_epoch += 1\n        self._check()\n')


def mark_shared_slab_decline(source):
    before = '        lease = SharedSlabLease.try_acquire(backup, debit_bytes(self.pages), self.normal)\n'
    return transport.once(source, before + '        if lease is None:\n',
                          '        returned = backup.gpu_temp._return_epoch\n' + before
                          + '        if lease is None:\n            self.phase_gg_declined_at = returned\n')


def sources(arm,out,base,manifest,name, *, dma_shortfall_only=False):
    private = out/'launch-sources'
    shell_path,profile_path,variant_path = (out/p for p in ('server.sh','resident-profile.json','variant.json'))
    shell = shell_path.read_text()
    profile = json.loads(profile_path.read_bytes())
    variant = json.loads(variant_path.read_bytes())
    checks = []
    mount_paths = variant['short_mounted_candidate_sources']
    memory = (
        "    from query_phase import remember_dma_shortfall\n"
        "    remember_dma_shortfall(obj,lease,partial_out_offset)\n"
        if dma_shortfall_only else
        "    from query_phase import remember\n"
        "    from gg_full_source import describe\n"
        "    remember(obj,lease,partial_out_offset)\n"
        "    describe(obj,banks,lease,normal,owner)\n"
    )
    route = (
        '        from query_phase import ready_for_dma\n'
        '        with execute_step(ready_for_dma(owner)):\n'
        if dma_shortfall_only else
        '        from gg_full_source import choose\n'
        '        with execute_step(choose(owner)):\n'
    )
    execution_anchor = "    obj['layer_dma'] = owner.layer_dma\n"
    patches = {
        'missing_execution':lambda code:transport.once(code, execution_anchor, execution_anchor+memory),
        'missing_decode_graph':lambda code:transport.once(code, '        with execute_step(owner):\n', route),
    }
    if dma_shortfall_only:
        patches['layer_dma_runtime.py'] = mark_shared_slab_decline
    for key,patch in patches.items():
        loc,target,_ = arm.mappings[key][1].rsplit(':',2)
        path = Path(loc)
        if not path.is_relative_to(private):
            raise ValueError('phase patches must be private to a fresh run')
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        code = patch(path.read_text())
        compile(code,str(path),'exec')
        path.write_text(code)
        after = hashlib.sha256(path.read_bytes()).hexdigest()
        profile['source_sha256'][key]['overlay_sha256'] = after
        shell = shell.replace(before,after)
        checks.append((after,target))
    staged = private/'query-phase'
    staged.mkdir()
    available = arm.orig_mount(manifest,out,name,out/'preflight-scratch')
    resources = (lambda code: count_returns(pool_source(code))) if dma_shortfall_only else pool_source
    helper_mounts = [('phase_resources',SOURCE,resources),
                     ('query_phase',HERE/'query_phase.py',lambda code:code)]
    if not dma_shortfall_only:
        helper_mounts.append(('gg_full_source',HERE/'gg_full_source.py',lambda code:code))
    for key,local,patch in helper_mounts:
        dst = '/work/'+str(local.relative_to(PROJECT))
        existing = [m for m in available if m.endswith(':'+dst+':ro')]
        if len(existing)>1:
            raise ValueError('ambiguous runtime source mount')
        old = existing[0] if existing else None
        src = Path(old.rsplit(':',2)[0]) if old else local
        saved = staged/local.name
        code = patch(src.read_text())
        compile(code,str(saved),'exec')
        saved.write_text(code)
        digest = hashlib.sha256(saved.read_bytes()).hexdigest()
        arm.mappings[key] = (old,f'{saved}:{dst}:ro')
        profile['source_sha256'][key] = dict(target=dst,overlay_sha256=digest)
        mount_paths[key] = str(saved.relative_to(out))
        checks.append((digest,dst))
    require = '1' if dma_shortfall_only else os.environ.get('OSDI_GG_RETIRE_PREFILL_OUTPUT','1')
    full = '0' if dma_shortfall_only else os.environ.get('OSDI_GG_KEEP_FULL_COMPRESSED','0')
    if require not in ('0','1') or full not in ('0','1'):
        raise ValueError('expected binary phase return and full source toggles')
    attestation=''.join("printf '%s  %s\\n' "+h+' '+shlex.quote(t)+' | sha256sum -c -\n' for h,t in checks)
    shell = transport.once(shell,'export GPU_TIMING=1\n',
                           'export GPU_TIMING=1\n'+f'export OSDI_GG_RETIRE_PREFILL_OUTPUT={require}\n'
                           f'export OSDI_GG_KEEP_FULL_COMPRESSED={full}\n'+attestation)
    folder = '/work/'+str(HERE.relative_to(PROJECT))
    shell = transport.once(shell,'export PYTHONPATH=',f'export PYTHONPATH={folder}:')
    profile['retire_unused_prefill_outputs'] = require=='1'
    profile['keep_complete_gg_compact_source'] = full=='1'
    if dma_shortfall_only:
        profile['query_phase_requires_absolute_dma_shortfall'] = True
    shell_path.write_text(shell)
    base.write(profile_path,profile)
    base.write(variant_path,variant)


def create_arm(native,host,base):
    prior = load(HERE.parent/'natural/adapter.py','phase_natural_control')
    arm = prior.create_arm(native,host,base)
    prepare = arm.prepare

    def revised(out,manifest,direct,port):
        name = prepare(out,manifest,direct,port)
        sources(arm,out,base,manifest,name)
        return name

    arm.prepare = revised
    return arm
