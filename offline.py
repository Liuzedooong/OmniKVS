#!/usr/bin/env python3
"""Run the source, CLI, geometry and eight-process CPU regression suite."""
import argparse
import ast
import contextlib
from datetime import timedelta
import importlib.util
import json
from pathlib import Path
import os
import sys
from statistics import median
import time
from types import ModuleType, SimpleNamespace as NS
from typing import Optional

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from assemble import HERE, ORIGINS, REPLAY_ENV, SITE, materialize, write_json
from evidence import RANKS, DRAIN, drain_ok
from osdi_tp8_collective import bounds, exchange
from osdi_tp8_geometry import Geometry, PAGE, profile_geometry, require, verify_pool
from runtime_check import cli_parser
from review_test import service_trace_hooks
from workload import sse_update


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def expect_error(function, kind=ValueError):
    try:
        function()
    except kind:
        return
    raise AssertionError(f"expected {kind.__name__}")


def geometry_test(g, profile):
    old = g.tp == 2
    assert (g.q_heads, g.kv_heads, g.width, len(g.dense_ids), len(g.gdn_ids)) == (
        (12, 2, 256, 16, 48) if old else (4, 1, 256, 12, 36))
    assert g.conv == ((5120, 3) if old else (1536, 3))
    assert g.temporal == ((24, 128, 128) if old else (8, 128, 128))
    replicas = [tuple(g.head_ids(rank)["kv"]) for rank in range(g.tp)]
    assert replicas == ([(0, 1), (2, 3)] if old else [(0,)] * 4 + [(1,)] * 4)
    k_shape = (profile["native_slots"] + PAGE, g.kv_heads, g.width)
    k = [torch.empty(k_shape, dtype=torch.bfloat16, device="meta") for _ in g.dense_ids]
    v = [torch.empty_like(t) for t in k]
    sizes = (len(g.gdn_ids), profile["recurrent_slots"] + 1)
    temporal = torch.empty((*sizes, *g.temporal), dtype=torch.float32, device="meta")
    conv = [torch.empty((*sizes, *g.conv), dtype=torch.bfloat16, device="meta")]
    report = verify_pool(g, g.dense_ids, g.gdn_ids, k, v, temporal, conv,
                         slots=profile["native_slots"], states=profile["recurrent_slots"])
    def verify(k, ids):
        return verify_pool(g, ids, g.gdn_ids, k, v, temporal, conv,
                           slots=profile["native_slots"], states=profile["recurrent_slots"])
    expect_error(lambda: verify(k, tuple(reversed(g.dense_ids))))
    wrong = list(k)
    wrong[0] = torch.empty((g.width, g.kv_heads, k_shape[0]), device="meta", dtype=torch.bfloat16).permute(2, 1, 0)
    expect_error(lambda: verify(wrong, g.dense_ids))
    expect_error(lambda: verify([t.float() for t in k], g.dense_ids))
    return {name: sum(t["bytes"] for t in group) for name, group in report.items()}


def vote_cost_sample(rank, group):
    scope = ("fixture-request", 3)
    value = (0, 8192, 4096, "same-version")
    sleeps = []
    original = dist.all_gather_object
    def observe(*args, **kwargs):
        sleeps.append(1)
        return original(*args, **kwargs)

    dist.all_gather_object = observe
    try:
        assert bounds(group, "storage", "scalar", scope, rank) == (0, 7)
        assert exchange(group, "full", "identical", scope, value) == (value,) * 8
        assert not sleeps
        assert exchange(group, "full", "different", scope, rank) == tuple(range(8))
        assert len(sleeps) == 1
        expect_error(lambda: (bounds(group, "storage", "cross", scope, 0) if rank == 7 else
                              exchange(group, "full", "cross", scope, value)), RuntimeError)
        assert len(sleeps) == 1
    finally:
        dist.all_gather_object = original

    samples = {"object_us": [], "tensor_us": []}
    for round_i in range(40):
        ways = ("object_us", "tensor_us") if round_i % 2 else ("tensor_us", "object_us")
        for kind in ways:
            before = time.perf_counter_ns()
            if kind == "object_us":
                peers = [None] * 8
                dist.all_gather_object(peers, (scope, value), group=group)
            else:
                exchange(group, "full", "sample", scope, value)
            if round_i >= 8:
                samples[kind].append((time.perf_counter_ns() - before) / 1000)
    return {k: median(v) for k, v in samples.items()}


def forward_votes(rank, sources):
    from enum import IntEnum
    from unittest.mock import patch

    class Mode(IntEnum):
        DECODE = 1
        EXTEND = 2

        def is_decode(self):
            return self == self.DECODE

        is_cpu_graph = is_decode
        is_cuda_graph = is_decode

        def is_extend(self, include_draft_extend_v2=False):
            return self == self.EXTEND

        def is_split_prefill(self):
            return False

    resident = ModuleType("resident")
    resident.ACTIVE = {}
    resident.owner_indices = lambda batch: batch.req_pool_indices_cpu.tolist()
    sys.modules[resident.__name__] = resident
    load("graph_resident", sources["graph_resident.py"])
    full = sys.modules["full_tp"]
    # Exercise the real routing functions while stubbing capture and tensor execution.
    def code(file, names, scope, cls=None):
        path = sources[file]
        root = ast.parse(Path(path).read_text(), filename=path)
        selected = list(root.body)
        if cls:
            selected += next(n.body for n in root.body if isinstance(n, ast.ClassDef) and n.name == cls)
        root.body = [node for node in selected if isinstance(node, ast.FunctionDef) and node.name in names]
        assert len(root.body) == len(names)
        exec(compile(root, path, "exec"), scope)

    graph = ModuleType("missing_decode_graph")
    vars(graph).update(
        _select_local=lambda runner, batch: tuple(resident.ACTIVE.items()),
        graph_bucket=lambda runner, size: runner.bucket, full_tp=full)
    code("missing_decode_graph.py", {"select_tp8"}, vars(graph))
    sys.modules[graph.__name__] = graph
    model = {"ForwardBatch": object, "Optional": Optional,
             "PPProxyTensors": object, "ModelRunnerOutput": NS, "contextlib": contextlib,
             "has_forward_context": lambda: True, "get_global_dwdp_manager": lambda: None,
             "EagerRunner": type("EagerRunner", (), {})}
    code("model_runner.py", {"_forward_raw", "_history_prefill_allowed"}, model, cls="ModelRunner")
    slots = torch.tensor([100 * rank, 100 * rank + 1])
    batch = NS(req_pool_indices_cpu=slots, rids=["a", "b"], forward_iter=30, forward_mode=Mode.DECODE,
               batch_size=2, global_num_tokens_cpu=None)
    cuda = NS(can_run_graph=lambda _: True, execute=lambda *a, **kw: "graph", bucket=2)
    runner = NS(tp_size=8, device="cuda", decode_cuda_graph_runner=cuda, hisparse_coordinator=None,
                prefill_cuda_graph_runner=None, eager_runner=NS(execute=lambda *a, **kw: "eager"),
                _prepare_eager_forward_batch=lambda _: None, _maybe_execute_deferred_mamba_cow_and_clear=lambda _: None)
    A = dist.all_reduce

    def check(route, votes):
        with patch.object(dist, "all_reduce", wraps=A) as reduce:
            assert model["_forward_raw"](runner, batch, None).logits_output == route
            assert reduce.call_count == votes
        batch.forward_iter += 1

    check("graph", 1)  # Ordinary native graph.
    cuda.can_run_graph = lambda _: False
    check("eager", 1)  # Ordinary eager fallback.
    cuda.can_run_graph = lambda _: True
    resident.ACTIVE[int(slots[0])] = {"id": "a", "shape": NS(head=0, missing=1024, tail=256)}
    check("graph", 2)  # Membership and one private graph vote.
    cuda.can_run_graph = lambda _: rank != 7
    check("eager", 2)
    cuda.can_run_graph = lambda _: True
    resident.ACTIVE[int(slots[0])]["_osdi_tp_attempt"] = int(rank == 7)
    check("eager", 2)
    resident.ACTIVE[int(slots[0])]["_osdi_tp_attempt"] = 0
    cuda.bucket = 3 if rank == 7 else 2
    check("eager", 2)
    cuda.bucket = 2
    runner.decode_cuda_graph_runner = None if rank == 7 else cuda
    check("eager", 2)
    runner.decode_cuda_graph_runner = cuda
    batch.forward_mode = Mode.EXTEND
    check("eager", 2)  # Membership and the prepared private prefill vote.

    if rank == 7:
        resident.ACTIVE.clear()
    expect_error(lambda: model["_forward_raw"](runner, batch, None), RuntimeError)
    # A repeated request tuple cannot hide a phase or forward sequence drift.
    resident.ACTIVE.clear()
    batch.forward_mode = Mode.DECODE if rank == 7 else Mode.EXTEND
    expect_error(lambda: model["_forward_raw"](runner, batch, None), RuntimeError)
    batch.forward_mode = Mode.DECODE
    batch.forward_iter += int(rank == 7)
    expect_error(lambda: model["_forward_raw"](runner, batch, None), RuntimeError)
    return True


def distributed_rank(rank, world, name, sources, output):
    torch.set_num_threads(1)
    os.environ["OSDI_TP_STORAGE_SIZE"] = str(world)
    os.environ["OSDI_FULL_HISTORY_TP_SIZE"] = str(world)
    dist.init_process_group("gloo", init_method=f"file://{name}", rank=rank, world_size=world,
                            timeout=timedelta(seconds=35))
    try:
        group = dist.group.WORLD
        context = ModuleType("sglang.srt.runtime_context")
        context.get_parallel = lambda: NS(tp_group=NS(cpu_group=group))
        sys.modules[context.__name__] = context
        storage = load("tp2_storage", sources["tp2_storage.py"])
        full = load("full_tp", sources["full_tp.py"])
        checkpoint = load("tp2_checkpoint", sources["tp2_checkpoint.py"])
        cc = NS(tp_rank=rank, write_policy="write_through")
        tree = NS(tp_world_size=world, tp_group=group, pp_size=1, buffer_pipeline=None,
                  linker=None, attn_cp_group=None, attn_tp_group=None,
                  cache_controller=cc, tree_core=NS(_binding=NS(rev15_conflict_node=lambda: None)),
                  page_size=256, prefetch_threshold=256)
        assert storage.verify_group(tree) is group and storage.rank(cc)["tp_rank"] == rank
        assert storage.unanimous(tree, "publish", ("common", 8192), True)
        assert not storage.unanimous(tree, "publish", ("common", 8192), rank != world - 1)
        assert storage.worst_status(tree, "prepare", ("common", 8192), 1 if rank == world - 1 else 0) == 1
        assert storage.worst_status(tree, "prepare", ("common", 8192), 2 if rank == world - 1 else 0) == 2
        expect_error(lambda: storage.uniform(tree, "commit", ("common", 8192), rank != world - 1), RuntimeError)
        assert full.common("prefix", ("request", 1), (4, "v7")) == (4, "v7")
        assert full.common("prefix", ("request", 1), (4, "v8" if rank == world - 1 else "v7")) is None
        assert full.intersect("version", ("request", 1), ["stable"] if rank == world - 1 else ["stable", "pay"]) == ("stable",)
        req = NS(rid="req", cache_request_handle=NS(attempt_id=3))
        proposal = NS(shape=NS(head=0, missing=1024, tail=256), anchor_hash="same")
        load("rolling_capacity_cost", sources["rolling_capacity_cost.py"])
        guard = load("ceiling_guard", sources["ceiling_guard.py"])
        assert guard.WAIT_PRICES is None and guard.owner_limit() == 1
        req.sampling_params, req.output_ids = NS(max_new_tokens=10), []
        adder = NS(running_batch=NS(batch_size=lambda: 7, reqs=[]), can_run_list=[],
                   page_size=256, tree_cache=tree, rem_total_tokens=0)
        emit = lambda *args, **kwargs: None
        assert guard.allow_rolling(adder, req, {}, {}, emit)
        assert not guard.allow_rolling(adder, req, {}, {"pending": True} if rank == world-1 else {}, emit)
        adder.can_run_list = [req] if rank == world-1 else []
        assert not guard.allow_rolling(adder, req, {}, {}, emit)
        assert not guard.wait_for_native_capacity(adder, req, proposal.shape, 256, {}, emit)
        rollbacks = []
        for rejected, result in (("pending", None), ("missing", False), ("ready", True)):
            status = rejected if rank == world - 1 else "ready"
            assert full.ready_or_retriable("adopt", req, proposal, status,
                                           lambda: rollbacks.append(rejected)) is result
        assert rollbacks == ["pending", "missing"]
        op = NS(handle=NS(rid="req", attempt_id=3), storage_start=0, hash_value=["a", "b", "c", "d"])
        assert checkpoint.agree_checkpoint(tree, op, None, 1024,
             lambda _, op, info, cap: min(cap, 768) if rank == world - 1 else cap) == 768
        op.hash_value[0] = "bad_version" if rank == world - 1 else "a"
        expect_error(lambda: checkpoint.agree_checkpoint(tree, op, None, 1024, lambda *args: 1024), RuntimeError)
        expect_error(lambda: checkpoint.agree_checkpoint(tree, op, None, 1024,
                     lambda *args: 255 if rank == world - 1 else 1024), RuntimeError)
        transfers = [NS(host_indices=None, indices_from_pool=False)]
        releases = []
        cc.append_host_mem_release = lambda extra_pools: releases.extend(extra_pools)
        def alloc(info, length):
            if rank == world - 1:
                return False
            transfers[0].host_indices = torch.arange(length)
            return True
        tree._alloc_prefetch_aux_staging = alloc
        assert not checkpoint.allocate_aux(tree, op, NS(comp_xfers={"mamba": transfers}), 3)
        assert transfers[0].host_indices is None and len(releases) == int(rank != world - 1)
        if world == 8:
            def alloc_error(info, length):
                transfers[0].host_indices = torch.arange(length)
                if rank == 7:
                    raise RuntimeError("injected partial local staging failure")
                return True
            tree._alloc_prefetch_aux_staging = alloc_error
            expect_error(lambda: checkpoint.allocate_aux(tree, op, NS(comp_xfers={"mamba": transfers}), 3),
                         RuntimeError)
            assert transfers[0].host_indices is None and len(releases) == 1 + int(rank != 7)
            expect_error(lambda: exchange(group, "full" if rank == 7 else "storage",
                                          "ordered_phase", "key", True), RuntimeError)
        zeroes = {k: dict(applicable=True, known=True, count=0) for k in DRAIN}
        assert drain_ok({"components": zeroes})
        zeroes["ssd_backup_inflight"]["count"] = int(rank == world - 1)
        assert not storage.unanimous(tree, "physical_drain", "fence", drain_ok({"components": zeroes}))
        zeroes["ssd_backup_inflight"]["count"] = 0
        assert storage.unanimous(tree, "physical_drain", "fence", drain_ok({"components": zeroes}))
        cost = vote_cost_sample(rank, group) if world == 8 else None
        forward = forward_votes(rank, sources) if world == 8 else None
        write_json(Path(output) / f"rank-{rank}.json", dict(
            rank=rank, passed=True, commit=True, delayed=True, rejected=True, version=True,
            checkpoint=768, rollback=len(releases), physical_drain=True, cross_phase=(world == 8),
            v3_owner_and_mixed_row_cap=True, tp8_vote_median_us=cost, tp8_forward_vote_routes=forward))
    finally:
        dist.destroy_process_group()


def launch_dist(work, output, world):
    expected = {"tp2_storage.py", "full_tp.py", "tp2_checkpoint.py", "ceiling_guard.py", "rolling_capacity_cost.py"}
    sources = {}
    for p in (work / "worker/launch-sources").rglob("*.py"):
        if p.name in expected and ("tp2-storage" not in p.parts or "helper" in p.parts):
            require(p.name not in sources, f"ambiguous active source {p.name}")
            sources[p.name] = str(p)
    assert sources.keys() == expected
    if world == 8:
        env = json.loads((work.parent / "command.json").read_text())["env"]
        directories = [work / path[6:] for path in env["PYTHONPATH"].split(":") if path.startswith("/work/")]
        for name in ("graph_resident.py", "missing_decode_graph.py"):
            sources[name] = str(next(path / name for path in directories if (path / name).is_file()))
        sources["model_runner.py"] = str(work / SITE / "sglang/srt/model_executor/model_runner.py")
    output.mkdir()
    mp.spawn(distributed_rank, args=(world, str(output / "gloo"), sources, str(output)),
             nprocs=world, join=True)
    return [json.loads((output / f"rank-{i}.json").read_text()) for i in range(world)]


def v3_peer_probe(source):
    """Test row ordering, stock graph padding and fault detection with CPU tensors."""
    from unittest.mock import patch
    import osdi_tp8_live as live

    rids = ("smoke-pure-peer-0", "smoke-pure-reader-0", "smoke-pure-peer-1", "smoke-pure-peer-2")
    owner = {"id": rids[1], "layers": (3,)}
    frame = NS(owners=[(1, owner)], graph_bs=4)
    graph = NS(REPLAY_MISSING=NS(get=lambda: frame))
    batch = NS(forward_iter=13, seq_lens_cpu=torch.tensor([3, 8, 1, 4]), seq_lens=torch.tensor([3, 8, 1, 4]))
    runner = NS(disable_padding=False, _pad_to_bucket=lambda n, bins: next(x for x in bins if x >= n),
                capture_bs=[1, 2, 4], seq_len_fill_value=1)
    frame.native_split_runner, frame.batch = runner, batch
    cuts = torch.tensor([9, 7, 8, 6], dtype=torch.int32)
    md = NS(kv_indices=torch.arange(16), kv_indptr=torch.tensor([0,3,11,12,16]),
            num_kv_splits=cuts, attn_logits=torch.empty(4,4,16,256), attn_lse=torch.empty(4,4,16))
    plan = NS(rows=[NS(obj=owner if i == 1 else None) for i in range(4)], native_decode_splits=None)
    model = NS(static_kv_splits=False, enable_deterministic=False, forward_metadata=md,
               req_to_token=torch.tensor([[5]]), max_kv_splits=16, use_pdl=False, page_size=256)
    frame.triton = model
    def splits(dest, lengths):
        assert lengths.tolist() == [3, 1, 4, 1]
        dest.copy_(lengths)
    def native(q, k, v, out, offsets, ids, tiles, norms, splits, *args, **kwargs):
        assert offsets.tolist() == [0, 3, 4, 8, 9]
        assert ids.tolist() == [0, 1, 2, 11, 12, 13, 14, 15, 5]
        assert splits.tolist() == [3, 1, 4, 1] and q.shape == (4,4,256)
        out.copy_(q)
    model.get_num_kv_splits, model.decode_attention_fwd = splits, native
    events = []
    stubs = {"missing_decode_graph": graph, "full_tp": NS(trace_fields=lambda: {}),
             "resident": NS(write=lambda event, **row: events.append(row)),
             "native_decode_page": NS(eligible=lambda *unused: False), "page_plan": NS(build=None)}
    tree = ast.parse((source / "worker/launch-sources/multi_worker.py").read_text())
    prime, = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "_osdi_prime_native_decode_splits"]
    scope = {"torch": torch}
    exec(compile(ast.Module([prime], []), "multi_worker", "exec"), scope)
    with patch.dict(sys.modules, stubs), patch.dict(os.environ, OSDI_TP8_SHARED_NUMERICS="1"), \
            patch.object(live, "_shared_witness", None), patch.object(live, "_peer_frame", None):
        scope[prime.name](model, batch, plan)
        assert cuts.tolist() == [9, 7, 8, 6] and plan.native_decode_splits.tolist() == [3, 7, 1, 4]
        live.mark_peer_frame(13, rids)
        q = torch.arange(4).to(torch.bfloat16)[:, None, None].expand(4,4,256).contiguous()
        out = q.clone()
        arguments = (model, NS(layer_id=3, scaling=1/16), batch, plan, q, None, None, out)
        out[2,0,0] += 1
        expect_error(lambda: live.verify_native_peers(*arguments))
        assert events[-1]["mismatched_bf16_words"] == [0,1,0]
        out.copy_(q)
        live.verify_native_peers(*arguments)
        assert events[-1]["passed"] and live.is_shared_witness(13)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    g = profile_geometry()
    profile = json.loads((HERE / "config/smoke.json").read_text())
    tensor_geometry = geometry_test(g, profile)
    commands = {}
    for arm in ORIGINS:
        commands[arm], env = materialize(out / arm, arm, profile, g.budget(profile, arm=arm),
                                         list(range(64)), 32962, replay=True)
        assert all(env[k] == v for k, v in REPLAY_ENV.items())
        if arm in {"full", "strong-gg"}:
            path = out / arm / "work/worker/launch-sources/bench/natural_pressure/service_trace.py"
            for replay in (False, True):
                service_trace_hooks(path, full=arm == "full", replay=replay)
    sys.path.insert(0, str(out / "full/work" / SITE))
    parsed = {arm: cli_parser(argv, construct=True) for arm, argv in commands.items()}
    source = out / "full/work"
    v3_peer_probe(source)
    from math import prod
    def get_file(name):
        return next(p for p in source.rglob(name) if "backend-a3" in p.parts)
    layout = load("rev3_int4_cpu", get_file("rev3_int4_cpu.py")).layout
    for kind, raw_bytes in g.raw_frames().items():
        if kind != "conv":
            assert layout(raw_bytes, 2 if kind == "temporal" else 1).encoded_bytes == g.frames()[kind]
    raw = torch.arange(4 * PAGE * g.kv_heads * g.width, dtype=torch.int32).repeat(len(g.dense_ids), 1)
    raw = raw.view(len(g.dense_ids), 4 * PAGE, g.kv_heads, g.width)
    selection = torch.arange(2 * PAGE - 1, -1, -1).reshape(2, PAGE)
    packed = raw[:, selection.flatten()].reshape(len(g.dense_ids), 2, PAGE, -1).permute(1, 0, 2, 3).contiguous()
    assert all(torch.equal(packed[i].flatten(), raw[:, selection[i]].contiguous().flatten()) for i in range(2))
    assert packed.shape[-1] == prod((g.kv_heads, g.width))
    def effective(name):
        paths = [p for p in source.rglob(name) if "launch-sources" in p.parts]
        assert len(paths) == 1, name
        return paths[0]
    os.environ["OSDI_TP_STORAGE_GG_SLAB_MIB"] = str(g.budget(profile)["slab_mib"])
    geometry_path = next(source.rglob("missing_suffix/geometry.py"))
    state = load("missing_suffix.geometry", geometry_path)
    batch_workspace = load("batch_workspace", effective("batch_workspace.py"))
    rolling = load("rolling_workspace", effective("rolling_workspace.py"))
    dma_path = next(source.rglob("layer_dma_plan.py"))
    dma = load("layer_dma_plan", dma_path)
    shape = state.Shape(0, 8 * PAGE, 512)
    backing = {
        "outputs": torch.empty(2 * shape.query_bound * g.q_heads * g.width * 4, dtype=torch.uint8),
        "lse": torch.empty(2 * shape.query_bound * g.q_heads * 4, dtype=torch.uint8),
    }
    output, lse = rolling.query_scratch(NS(shape=shape, view=backing.get), 256)
    assert output.shape == (2, 256, 4, 256) and output.stride() == (512 * 4 * 256, 4 * 256, 256, 1)
    assert lse.shape == (2, 256, 4) and batch_workspace.WORKSPACE_BYTES == 16 * 2**20
    assert dma.SCALE_LAYER_BYTES == 1024 and [dma.scale_shift(i) for i in range(12)] == list(range(0, 1024, 256)) * 3
    assert state.FRAME_BYTES == g.frames()["k"]
    decoded = []
    assert sse_update({"meta_info": {"id": "a", "completion_tokens": 2}, "output_ids": [1, 2]}, "a", decoded, 0)[0] == 2
    assert sse_update({"meta_info": {"id": "a", "completion_tokens": 3}, "output_ids": [3]}, "a", decoded, 2)[0] == 3
    expect_error(lambda: sse_update({"meta_info": {"id": "a", "completion_tokens": 4}, "output_ids": [1, 4]},
                                   "a", decoded, 3))
    rank8 = launch_dist(source, out / "gloo-tp8", 8)
    result = dict(passed=True, torch=torch.__version__, geometry=g.receipt(), socket_ranks=sorted(RANKS),
                  tensor_geometry=tensor_geometry, budget={arm:g.budget(profile, arm=arm) for arm in ORIGINS},
                  parser=parsed, gloo_tp8=rank8, codec_layout=True, sse_receipts=True, v3_stock_peer_probe=True,
                  service_trace_hooks={"full": ["mechanism", "replay"], "strong-gg": ["mechanism", "replay"]},
                  rolling_workspace=dict(output_shape=list(output.shape), lse_shape=list(lse.shape),
                                         double_buffer_bytes=batch_workspace.WORKSPACE_BYTES,
                                         dma_scales_per_layer_bytes=dma.SCALE_LAYER_BYTES))
    write_json(out / "offline.json", result)
    print(out / "offline.json")


if __name__ == "__main__":
    main()
