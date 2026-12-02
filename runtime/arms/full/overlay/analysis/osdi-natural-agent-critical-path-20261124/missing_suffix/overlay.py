"""Prepare a read-only partial-suffix runtime overlay in a fresh arm directory."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ENGINE = ROOT / 'analysis' / 'osdi-agent-resident-service-20261123' / 'engine'
sys.path.insert(0, str(ENGINE))

from patch_engine import replace
from run_host_arm import PACKAGE, base, get_sha
from metadata_plan.overlay import attach as attach_common_metadata
from run_graph_arm import GraphArm


def policy(source):
    legacy = '\n        from host_execution import FORCE_QUALIFICATION, propose as propose_packed_host\n'
    native = '\n        with self._lock_node(req.last_node):\n            admission = self._select_prefill_admission(\n'
    a = source.index(legacy)
    b = source.index(native, a)
    source = source[:a] + source[b:]
    source = replace(source, '(not packed_delayer_approved and self.prefill_delayer_single_pass is not None)',
                     '(self.prefill_delayer_single_pass is not None)')
    call_exit = '''            if isinstance(admission, AddReqResult):
                return admission

            # A rejected candidate must not report prefillable or queue H2D.
'''
    hook = '''            if admission is AddReqResult.NO_TOKEN:
                from missing_suffix.execution import try_admission
                partial = try_admission(
                    self, req, total_tokens, mamba_gap_reserve,
                    dict(host_hit_length=req.host_hit_length,
                         swa_host_hit_length=req.swa_host_hit_length,
                         truncation_align_size=truncation_align_size,
                         has_chunked_req=has_chunked_req),
                    AddReqResult,
                )
                if partial is not None:
                    return partial
'''
    return replace(source, call_exit, hook + call_exit)


def metadata(source):
    before = '    prefix_pages = obj["frames"].shape[1]\n'
    source = replace(source, before, '''    if "shape" in obj:
        from missing_suffix.consumer import packed_tables as missing_tables
        return missing_tables(meta, obj, work, table, seq, query_len)
''' + before)
    source = replace(source, '    def run(self, args, meta, query, k, v):',
                     '    def run(self, args, meta, query, k, v, *, out=None):')
    source = replace(source, 'causal=self.causal, return_softmax_lse=self.lse, out=None)',
                     'causal=self.causal, return_softmax_lse=self.lse, out=out)')
    before = '    if work.shape[2:] != k.shape[1:]:\n'
    source = replace(source, before, """    if "shape" in obj:
        from missing_suffix.consumer import attention
        return attention(plan, meta, obj, work, layer, args, q, k, v)
""" + before)
    for statement in ('    output[row].copy_(result.view_as(output[row]))\n',
                      '        out[start:stop].copy_(value)\n'):
        indent = statement[:len(statement) - len(statement.lstrip())]
        dispatch = (indent + 'if obj is not None and "shape" in obj:\n'
                    + indent + '    from missing_suffix.consumer import record_use\n'
                    + indent + '    record_use(obj, resident.FA_WORK)\n')
        source = replace(source, statement, statement + dispatch)
    before = '    table = torch.cat((tail_pages.new_zeros(prefix//page),tail_pages)).view(1,-1)\n'
    return replace(source, before, '''    prior = tail_pages.new_zeros(prefix//page)
    if "shape" in checkpoint:
        head = checkpoint["shape"].head
        prior[:head//page].copy_(indices[start:start+head:page]//page)
    table = torch.cat((prior,tail_pages)).view(1,-1)
''')


def invariant(source):
    before = '            full_uncached += allocated_len - req.kv.cache_protected_len\n'
    return replace(source, before, '''            full_uncached += allocated_len - req.kv.cache_protected_len
            partial = getattr(req, "_osdi_host_resident", None)
            if partial is not None and partial["status"] == "compressed" and "shape" in partial:
                full_uncached -= partial["shape"].missing
''')


class MissingSuffixArm(GraphArm):
    def __init__(self, cap, target=''):
        super().__init__('keep', 8192, target, total_tokens=cap)
        self.reserved_pages = 0

    def prepare(self, out, manifest, direct, port):
        new = super().prepare(out, manifest, direct, port)
        attach_common_metadata(self, out, optimize=True)
        self.attach_missing(out)
        return new

    def attach_missing(self, out):
        server = out / 'server.sh'
        shell = server.read_text()
        profile_path = out / 'resident-profile.json'
        profile = json.loads(profile_path.read_bytes())
        for key, transform in (('schedule_policy', policy), ('packed_metadata', metadata),
                               ('base_prefix_cache', lambda source: replace(source,
                                    '        ranges = clip_ranges(kv, ranges)\n',
                                    '        from missing_suffix.execution import before_free\n'
                                    '        before_free(kv)\n        ranges = clip_ranges(kv, ranges)\n')),
                               ('host_execution', lambda _: '''from missing_suffix.execution import (
    after_batch, bind, drop, leaf_insert_allowed, packed, private_unfinished,
)
''')):
            mount = self.mappings[key][1]
            filename, target, _ = mount.rsplit(':', 2)
            parent = Path(filename)
            if not parent.is_relative_to(out / 'launch-sources'):
                raise RuntimeError('refusing to edit source outside current arm')
            old = get_sha(parent)
            text = transform(parent.read_text())
            compile(text, filename, 'exec')
            parent.write_text(text)
            digest = get_sha(parent)
            shell = shell.replace(old, digest)
            profile['source_sha256'][key]['overlay_sha256'] = digest
        dst = PACKAGE + '/managers/scheduler_components/invariant_checker.py'
        # Published production entry has no overlay for the memory invariant.
        upstream = ROOT / dst.removeprefix('/work/')
        src = out / 'launch-sources' / 'resident' / 'missing-invariant.py'
        text = invariant(upstream.read_text())
        compile(text, str(src), 'exec')
        src.write_text(text)
        self.mappings['missing_invariant'] = (None, f'{src}:{dst}:ro')
        profile['source_sha256']['missing_invariant'] = dict(prior_sha256=get_sha(upstream),
                                                           overlay_sha256=get_sha(src), target=dst)
        frozen = out / 'launch-sources' / 'resident' / 'missing_suffix'
        frozen.mkdir()
        for name in ('geometry', 'source', 'mapped', 'consumer', 'execution'):
            data = (HERE / (name + '.py')).read_bytes()
            compile(data, name + '.py', 'exec')
            src = frozen / (name + '.py')
            src.write_bytes(data)
            target = '/work/' + str((HERE / src.name).relative_to(ROOT))
            self.mappings['missing_' + name] = (None, f'{src}:{target}:ro')
            profile['source_sha256']['missing_' + name] = dict(overlay_sha256=get_sha(src), target=target)
        shell = shell.replace('export PYTHONPATH=', 'export PYTHONPATH=/work/' + str(HERE.parent.relative_to(ROOT)) + ':', 1)
        shell = shell.replace('export RESIDENT_HOST=1\n', 'export RESIDENT_HOST=1\n'
                              + f'export MISSING_SUFFIX_TARGET_RID={self.target}\n', 1)
        if profile['charged_full_pages'] != 0 or 'export MISSING_SUFFIX_TARGET_RID=' not in shell:
            raise RuntimeError('unexpected fixed carve or missing route')
        profile.update(missing_suffix=True, native_head_locked=True, workspace_backing='existing-gg-512m-slab')
        server.write_text(shell)
        base.write(profile_path, profile)
