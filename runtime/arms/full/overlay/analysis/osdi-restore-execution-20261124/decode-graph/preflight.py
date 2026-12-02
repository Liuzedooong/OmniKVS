"""Exercise mount preparation and the live replay boundary without a GPU."""
from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace

import adapter


ROOT = adapter.ROOT
STOCK = ROOT / 'sglang-v0.5.21/python/sglang/srt'


def prefill_adapter():
    path = adapter.HERE.parent / 'prefill-graph/adapter.py'
    spec = importlib.util.spec_from_file_location('missing_prefill_adapter', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stock(target, _):
    return STOCK / target.removeprefix(adapter.PACKAGE + '/')


def check_mounts(enable_route):
    source_path = STOCK / 'model_executor/model_runner.py'
    source = source_path.read_text()
    # Apply the existing private decode guard and the separately developed prefill overlay.
    source = adapter.once(source, '            can_run_graph = bool(\n                mode_check()',
        '            from graph_resident import packed_batch\n'
        '            private_execution = packed_batch(forward_batch)\n'
        '            can_run_graph = bool(\n                not private_execution and mode_check()')
    old = '                and self.prefill_cuda_graph_runner.can_run_graph(forward_batch)'
    source = adapter.once(source, old, '                and not private_execution\n' + old)
    source = prefill_adapter().update_runner(source)
    with TemporaryDirectory(prefix='missing-decode-cpu-') as td:
        out = Path(td)
        owned = out / 'launch-sources/resident'
        owned.mkdir(parents=True)
        runner = owned / 'model_runner.py'
        runner.write_text(source)
        old_hash = digest(runner)
        target = adapter.PACKAGE + '/model_executor/model_runner.py'
        source_profile = {'model_runner': {'overlay_sha256': old_hash, 'target': target}}
        profile = out / 'resident-profile.json'
        profile.write_text(json.dumps(dict(missing_suffix=True, charged_full_pages=0,
                                          source_sha256=source_profile)))
        server = out / 'server.sh'
        server.write_text('#!/bin/sh\nexport GPU_TIMING=1\nexport RESIDENT_HOST=1\n'
                          'export PYTHONPATH=/work/opt\n# old runner sha ' + old_hash + '\n')
        arm = SimpleNamespace(mappings={'model_runner': (None, f'{runner}:{target}:ro')})
        adapter.attach(arm, out, max_added_bytes=128 * 2**20, enable_route=enable_route,
                       include_batch4=True, load_stock=stock)
        checked = json.loads(profile.read_text())
        assert len(arm.mappings) == len(checked['source_sha256']) == 5
        for key, (_, mount) in arm.mappings.items():
            path, destination, permission = mount.rsplit(':', 2)
            path = Path(path)
            receipt = checked['source_sha256'][key]
            assert path.is_relative_to(out / 'launch-sources') and permission == 'ro'
            assert receipt['target'] == destination and receipt['overlay_sha256'] == digest(path)
            compile(path.read_bytes(), path.name, 'exec')
        assert old_hash not in server.read_text() and digest(runner) in server.read_text()
        assert 'allow_missing_prefill(self, forward_batch)' in runner.read_text()
        assert 'if missing_selection is None:' in runner.read_text()
        assert 'export OSDI_MISSING_DECODE_GRAPH_EXTRA_BYTES=134217728' in server.read_text()
        assert f'export OSDI_MISSING_DECODE_GRAPH_ROUTE={int(enable_route)}' in server.read_text()
        assert checked['missing_suffix_decode_graph']['capture_batch_sizes'] == [1, 2, 4]
        assert checked['missing_suffix_decode_graph']['routed'] is enable_route
        hashes = {key: row['overlay_sha256'] for key, row in checked['source_sha256'].items()}
        subprocess.run(['sh', '-n', str(server)], check=True)
        return hashes


def check_live_path():
    import torch

    resident = ModuleType('resident')
    resident.ACTIVE = {}
    resident.COUNTS = {'materialized_decode': 0, 'mixed_decode': 0}
    receipts = []
    resident.write = lambda event, **row: receipts.append((event, row))
    sys.modules['resident'] = resident

    # Double the installed backend type only; tensor shapes and pointers are real CPU tensors.
    @dataclass
    class Meta:
        kv_indices: torch.Tensor

    class TritonBackend:
        use_mla = False
        dcp_size = 1
        use_sliding_window_kv_pool = False
        kv_index_translator = SimpleNamespace(is_translating=False)

        def __init__(self):
            self.forward_metadata = object()
            self.csr = torch.arange(8)

        def _build_cuda_graph_forward_metadata(self, bs, mode, spec):
            assert bs == live.batch_size and mode.is_decode() and spec is None
            return Meta(kv_indices=self.csr)

        def forward_decode(self, q, k, v, layer, batch, save, **options):
            assert self.forward_metadata.kv_indices.data_ptr() == self.csr.data_ptr()
            assert self.forward_metadata.kv_indices.numel() == sum(live.seq_lens_cpu.tolist())
            assert batch is live and batch.out_cache_loc.numel() == len(q) == len(k) == len(v) == live.batch_size
            assert 9 in batch.req_pool_indices_cpu.tolist() and save and not options
            batch._osdi_host_metadata_decode = object()
            owner['last_use'][0] = object()
            resident.COUNTS['materialized_decode'] += 1
            resident.COUNTS['mixed_decode'] += 1
            return q + layer.layer_id

    split = ModuleType('sglang.srt.layers.attention.hybrid_attn_backend')
    split.HybridAttnBackend = SimpleNamespace
    sys.modules[split.__name__] = split
    triton = ModuleType('sglang.srt.layers.attention.triton_backend')
    triton.TritonAttnBackend = TritonBackend
    sys.modules[triton.__name__] = triton

    import missing_decode_graph as runtime
    native = TritonBackend()
    old = native.forward_metadata
    key = object()
    wrapper = SimpleNamespace(full_attn_backend=SimpleNamespace(decode_backend=native))
    runner = SimpleNamespace(_missing_graph_keys={2: key}, _missing_enable_route=True,
                             _replay_graph_key=key, bs=2, raw_bs=2,
                             _replay_attn_backend=lambda: wrapper)
    live = SimpleNamespace(batch_size=2, spec_info=None, return_logprob=False,
                           req_pool_indices_cpu=torch.tensor([3, 9]), seq_lens_cpu=torch.tensor([2, 3]),
                           mamba_clear_indices=None, mamba_cow_src_indices=None, mamba_cow_dst_indices=None,
                           forward_mode=SimpleNamespace(is_decode=lambda: True),
                           out_cache_loc=torch.tensor([17, 23]))
    owner = dict(id='target', shape=SimpleNamespace(endpoint=2, missing=1), host=True, status='compressed',
                 metadata_binding=(9, 'target', 2), layers=[3, 7], last_use={})
    assert runtime.decode_cpu_slots(live) is None
    resident.ACTIVE[9] = owner
    assert runtime.decode_cpu_slots(live) is live.req_pool_indices_cpu
    choice = runtime.select(runner, live)
    assert choice == (9, owner)
    output = torch.empty(2, 4)
    query = torch.arange(8, dtype=torch.float32).view(2, 4)
    output_pointer = output.data_ptr()
    with runtime.replay(runner, live, choice):
        for lid in owner['layers']:
            runtime.break_attention(query, query, query, output, SimpleNamespace(layer_id=lid), True, {})
            assert output.data_ptr() == output_pointer and torch.equal(output, query + lid)
    assert native.forward_metadata is old and runtime.REPLAY_MISSING.get() is None
    assert not hasattr(live, '_osdi_host_metadata_decode')
    assert [(name, row['batch_size'], row['layer_calls']) for name, row in receipts] == [
        ('missing_suffix_decode_graph_replay', 2, 2)]

    live.batch_size, runner.raw_bs, runner.bs = 3, 3, 4
    runner._missing_graph_keys[4] = key
    live.req_pool_indices_cpu = torch.tensor([3, 9, 12])
    live.seq_lens_cpu = torch.tensor([2, 3, 1])
    live.out_cache_loc = torch.tensor([17, 23, 25])
    padded_query = torch.ones(4, 4)
    padded_output = torch.ones_like(padded_query)
    assert runtime.select(runner, live) == choice
    with runtime.replay(runner, live, choice):
        for lid in owner['layers']:
            runtime.break_attention(padded_query, padded_query, padded_query, padded_output,
                                    SimpleNamespace(layer_id=lid), True, {})
            assert torch.equal(padded_output[:3], padded_query[:3] + lid)
            assert torch.count_nonzero(padded_output[3:]) == 0
    assert receipts[-1][1]['batch_size'] == 3 and receipts[-1][1]['graph_batch_size'] == 4
    runner._missing_enable_route = False
    assert runtime.select(runner, live) is None and runner._missing_graph_keys[4] is key
    runner._missing_enable_route = True
    live.mamba_clear_indices = torch.tensor([1])
    assert runtime.select(runner, live) is None
    live.mamba_clear_indices = None
    resident.ACTIVE.pop(9)
    assert runtime.select(runner, live) is None
    try:
        with runtime.replay(runner, live, choice):
            raise AssertionError('stale owner accepted')
    except RuntimeError as exc:
        assert 'owner changed' in str(exc)
    assert native.forward_metadata is old


def main():
    assert check_mounts(True) == check_mounts(False)
    check_live_path()
    print('PASS: isolated overlay, original prefill graph composition, identical capture mounts with route off, true live B2 and B3-in-B4, stale owner and GDN fallback')


if __name__ == '__main__':
    main()
