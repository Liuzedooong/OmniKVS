"""On-device geometry and one bounded numerical witness for the mechanism smoke."""
import json
import math
import os
from pathlib import Path
import sys
import time

from assemble import BACKENDS, write_json
from osdi_tp8_geometry import MIB, profile_geometry, require, verify_pool

_shared_witness = None


def wants_shared_witness():
    return os.getenv("OSDI_TP8_SHARED_NUMERICS") == "1" and _shared_witness is None


def is_shared_witness(forward_iter):
    return _shared_witness is not None and _shared_witness == forward_iter


def record(scheduler, phase):
    import torch
    from sglang.srt.runtime_context import get_parallel
    from osdi_tp8_collective import verify_cpu_group

    args = scheduler.server_args
    parallel = get_parallel()
    rank = int(parallel.tp_rank)
    g = profile_geometry()
    directory = Path(os.environ["OSDI_TP2_RUN"])
    profile = json.loads(Path(os.environ["OSDI_TP8_PROFILE"]).read_text())
    require((parallel.tp_size, parallel.attn_tp_size, args.ep_size, args.dp_size, args.pp_size)
            == (8, 8, 1, 1, 1), "resolved serving parallel layout is not TP8/EP1/DP1/PP1")
    require(all(getattr(args, key) == "triton" for key in BACKENDS), "resolved backend differs from Triton")
    verify_cpu_group(parallel.tp_group.cpu_group)
    cache_group = scheduler.tree_cache.tp_group
    verify_cpu_group(cache_group)
    require(cache_group is parallel.tp_group.cpu_group, "storage does not use the scheduler TP CPU group")
    pool = scheduler.token_to_kv_pool_allocator.get_kvcache()
    dense = pool.full_kv_pool
    mamba = scheduler.req_to_token_pool.mamba_pool
    slots, states = int(scheduler.max_total_num_tokens), int(mamba.size)
    require((slots, states) == (profile["native_slots"], profile["recurrent_slots"]), "allocator capacity drift")
    tensors = verify_pool(g, pool.full_attention_layer_id_mapping, mamba.mamba_layer_ids,
                          dense.k_buffer, dense.v_buffer, mamba.mamba_cache.temporal,
                          mamba.mamba_cache.conv, slots=slots, states=states)

    runner = scheduler.tp_worker.model_runner
    attn = runner.attn_backend
    require(type(attn.full_attn_backend).__name__ == "TritonAttnBackend"
            and tuple(attn.full_attn_layers) == g.dense_ids, "actual dense backend/layer dispatch mismatch")
    linear = attn.linear_attn_backend.linear_attn_backends
    require(linear.prefill.is_triton() and linear.decode.is_triton(), "actual GDN kernel dispatch mismatch")
    actual_qkv = {}
    for module in runner.model.modules():
        if hasattr(module, "tp_q_head_num") and module.layer_id in g.dense_ids:
            actual_qkv[module.layer_id] = (module.tp_q_head_num, module.tp_k_head_num, module.qk_head_dim)
    require(set(actual_qkv) == set(g.dense_ids)
            and set(actual_qkv.values()) == {(g.q_heads, g.kv_heads, g.width)}, "actual Q/K/V projection geometry drift")
    device = torch.cuda.current_device()
    free, total = torch.cuda.mem_get_info(device)
    require(free >= profile["hbm_headroom_mib_per_rank"] * MIB, "insufficient live HBM headroom")
    write_json(directory / f"rank-{rank}-{phase}.json", dict(
        rank=rank, pid=os.getpid(), phase=phase, tp_size=8, cuda_index=device,
        dense_layers=g.dense_ids, gdn_layers=g.gdn_ids, head_replica=g.head_ids(rank), actual_qkv=actual_qkv,
        native_slots=slots, recurrent_slots=states, tensors=tensors, free_bytes=free, total_bytes=total,
        cache_and_full_gloo_same_group=cache_group is parallel.tp_group.cpu_group,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        allocator_backend=torch.cuda.memory.get_allocator_backend(),
        custom_native_modules=sorted({"native_callback_dedup", "native_budget", "persistent_budget",
                                      "naive_rank_callback"} & sys.modules.keys()),
        dense=type(attn.full_attn_backend).__name__, gdn=type(attn.linear_attn_backend).__name__))


def verify_shared(layer, group, selected, row, query, k, v, output, lse, splits, forward_iter, ordinary_rows):
    """Compare the live row with independent FP32 attention on identical decoded bytes."""
    import torch
    from full_tp import trace_fields
    import resident

    global _shared_witness
    if (not wants_shared_witness()
            or ordinary_rows <= 0 or forward_iter is None
            or layer.layer_id != group.layers[0] or torch.cuda.is_current_stream_capturing()):
        return
    q, keys, values = (x.detach().float().cpu() for x in (query[0], k, v))
    require(q.ndim == 2 and keys.ndim == values.ndim == 3 and keys.shape == values.shape,
            "unexpected numerical probe geometry")
    grouping = q.shape[0] // keys.shape[1]
    scores = torch.einsum("hd,thd->ht", q, keys.repeat_interleave(grouping, dim=1)) * float(layer.scaling)
    expected = torch.einsum("ht,thd->hd", scores.softmax(dim=-1), values.repeat_interleave(grouping, dim=1))
    expected_lse = scores.logsumexp(-1)
    actual, norms = output[0].detach().float().cpu(), lse[0].detach().float().cpu()
    abs_error = (expected - actual).abs().max().item()
    lse_error = (expected_lse - norms).abs().max().item()
    good = (math.isfinite(abs_error) and math.isfinite(lse_error)
            and torch.allclose(actual, expected, atol=.025, rtol=.03) and lse_error <= .02)
    resident.write("tp8_shared_row_numerics", **trace_fields(), layer=layer.layer_id, forward_iter=forward_iter,
                   readers=[entry.obj["id"] for _, entry in selected], row=row,
                   rid=dict(selected)[row].obj["id"], begin=group.begin, end=group.end,
                   q_heads=q.shape[0], kv_heads=keys.shape[1], splits=int(splits[row].item()),
                   max_abs=abs_error, lse_max_abs=lse_error, passed=good)
    require(good, "shared decompression changed reader attention against FP32")
    if row == selected[-1][0]:
        _shared_witness = forward_iter


_peer_frame = None


def mark_peer_frame(forward, rids):
    """Keep scheduler request order so the smoke can identify each ordinary output."""
    global _peer_frame
    _peer_frame = (forward, tuple(rids))


def verify_native_peers(backend, layer, batch, plan, q, k, v, output):
    """Run stock decode on the ordinary sub-batch, including stock graph padding."""
    global _shared_witness
    if not wants_shared_witness() or not _peer_frame or _peer_frame[0] != batch.forward_iter:
        return
    from missing_decode_graph import REPLAY_MISSING
    frame = REPLAY_MISSING.get()
    if frame is None or frame.batch is not batch or len(frame.owners) != 1:
        return
    rids = _peer_frame[1]
    owner = frame.owners[0][1]
    if layer.layer_id != owner["layers"][0] or len(plan.rows) != len(rids):
        return
    ordinary = [i for i, row in enumerate(plan.rows) if row.obj is None]
    if not any("-peer-" in rids[i] for i in ordinary) or "-reader-" not in owner["id"]:
        return
    import torch
    import resident
    from itertools import accumulate
    from full_tp import trace_fields
    from native_decode_page import eligible
    from page_plan import build

    runner = frame.native_split_runner
    real = len(ordinary)
    bucket = real if runner.disable_padding else runner._pad_to_bucket(real, runner.capture_bs)
    require(bucket in runner.capture_bs and real <= bucket <= frame.graph_bs, "missing stock peer bucket")
    require(tuple(rids[i] for i, row in enumerate(plan.rows) if row.obj is not None) == (owner["id"],),
            "mixed graph owner differs from scheduler row order")
    md = backend.forward_metadata
    # Use the live stock CSR, independently of the indices and split vector built by Full.
    lens = batch.seq_lens_cpu.tolist()
    starts = list(accumulate(lens, initial=0))
    pads = bucket - real
    pad_len = int(runner.seq_len_fill_value)
    lengths = [lens[i] for i in ordinary] + [pad_len] * pads
    indices = torch.cat([md.kv_indices[starts[i]:starts[i+1]] for i in ordinary]
                        + [backend.req_to_token[0, :pad_len]] * pads)
    offsets = md.kv_indptr.new_tensor(list(accumulate(lengths, initial=0)))
    cuts = md.num_kv_splits.new_empty(bucket)
    backend.get_num_kv_splits(cuts, batch.seq_lens.new_tensor(lengths))
    query = q.new_zeros((bucket, *q.shape[1:]))
    query[:real] = q[ordinary]
    answer = torch.empty_like(query)
    tiles = md.attn_logits.new_empty((bucket, *md.attn_logits.shape[1:]))
    norms = md.attn_lse.new_empty((bucket, *md.attn_lse.shape[1:]))
    bases = build(offsets, indices) if eligible(backend, bucket) else None
    backend.decode_attention_fwd(query, k, v, answer, offsets, indices, tiles, norms, cuts,
                                 backend.max_kv_splits, layer.scaling, 1., 1., has_mla=False,
                                 use_pdl=backend.use_pdl, page_size=backend.page_size, page_bases=bases)
    actual, expected = output[ordinary].contiguous(), answer[:real].contiguous()
    mismatch = (actual.view(torch.int16) != expected.view(torch.int16)).flatten(1).sum(1).tolist()
    good = not any(mismatch) and bool(torch.isfinite(actual).all())
    resident.write("tp8_native_peer_numerics", **trace_fields(), rid=owner["id"], rids=list(rids),
                   ordinary_rids=[rids[i] for i in ordinary], forward_iter=batch.forward_iter,
                   layer=layer.layer_id, graph_batch_size=frame.graph_bs, stock_batch_size=bucket,
                   mismatched_bf16_words=mismatch, passed=good)
    require(good, "mixed decode ordinary outputs differ from stock Triton")
    _shared_witness = batch.forward_iter


# Diagnostic-only observer. It never participates in qualification or model state.
_diag_frame = None
_diag_seen = set()

def mark_diagnostic_frame(forward, rids, output_indices):
    global _diag_frame
    if os.getenv("OSDI_TP8_ATTENTION_DIAGNOSTIC") == "1":
        require(len(rids) == len(output_indices), "diagnostic frame row count")
        _diag_frame = (forward, tuple(rids), tuple(output_indices))

def diagnose_native_peers(backend, layer, batch, plan, q, k, v, output):
    """Run stock decode on the ordinary sub-batch, including stock graph padding."""
    if os.getenv("OSDI_TP8_ATTENTION_DIAGNOSTIC") != "1" or not _diag_frame or _diag_frame[0] != batch.forward_iter:
        return
    from missing_decode_graph import REPLAY_MISSING
    frame = REPLAY_MISSING.get()
    if frame is None or frame.batch is not batch or len(frame.owners) != 1:
        return
    rids, output_indices = _diag_frame[1:]
    owner = frame.owners[0][1]
    if layer.layer_id not in owner["layers"] or len(plan.rows) != len(rids):
        return
    ordinary = [i for i, row in enumerate(plan.rows) if row.obj is None]
    if not any("-peer-" in rids[i] for i in ordinary) or "-reader-" not in owner["id"]:
        return
    selected = [i for i in ordinary if "pure-peer-" in rids[i] and 0 <= output_indices[i] < 64]
    if not selected or (batch.forward_iter, layer.layer_id) in _diag_seen:
        return
    _diag_seen.add((batch.forward_iter, layer.layer_id))
    import torch
    import resident
    from itertools import accumulate
    from full_tp import trace_fields
    from native_decode_page import eligible
    from page_plan import build

    runner = frame.native_split_runner
    real = len(ordinary)
    bucket = real if runner.disable_padding else runner._pad_to_bucket(real, runner.capture_bs)
    require(bucket in runner.capture_bs and real <= bucket <= frame.graph_bs, "missing stock peer bucket")
    require(tuple(rids[i] for i, row in enumerate(plan.rows) if row.obj is not None) == (owner["id"],),
            "mixed graph owner differs from scheduler row order")
    md = backend.forward_metadata
    # Use the live stock CSR, independently of the indices and split vector built by Full.
    lens = batch.seq_lens_cpu.tolist()
    starts = list(accumulate(lens, initial=0))
    pads = bucket - real
    pad_len = int(runner.seq_len_fill_value)
    lengths = [lens[i] for i in ordinary] + [pad_len] * pads
    indices = torch.cat([md.kv_indices[starts[i]:starts[i+1]] for i in ordinary]
                        + [backend.req_to_token[0, :pad_len]] * pads)
    offsets = md.kv_indptr.new_tensor(list(accumulate(lengths, initial=0)))
    cuts = md.num_kv_splits.new_empty(bucket)
    backend.get_num_kv_splits(cuts, batch.seq_lens.new_tensor(lengths))
    query = q.new_zeros((bucket, *q.shape[1:]))
    query[:real] = q[ordinary]
    answer = torch.empty_like(query)
    tiles = md.attn_logits.new_empty((bucket, *md.attn_logits.shape[1:]))
    norms = md.attn_lse.new_empty((bucket, *md.attn_lse.shape[1:]))
    bases = build(offsets, indices) if eligible(backend, bucket) else None
    backend.decode_attention_fwd(query, k, v, answer, offsets, indices, tiles, norms, cuts,
                                 backend.max_kv_splits, layer.scaling, 1., 1., has_mla=False,
                                 use_pdl=backend.use_pdl, page_size=backend.page_size, page_bases=bases)
    actual, expected = output[ordinary].contiguous(), answer[:real].contiguous()
    mismatch = (actual.view(torch.int16) != expected.view(torch.int16)).flatten(1).sum(1).tolist()
    good = not any(mismatch) and bool(torch.isfinite(actual).all())
    resident.write("tp8_attention_diagnostic", **trace_fields(), rid=owner["id"], rids=list(rids),
                   ordinary_rids=[rids[i] for i in ordinary], forward_iter=batch.forward_iter,
                   layer=layer.layer_id, graph_batch_size=frame.graph_bs, stock_batch_size=bucket,
                   output_indices=[output_indices[i] for i in ordinary],
                   seq_lens=[lens[i] for i in ordinary],
                   actual_splits=(md.num_kv_splits[:len(plan.rows)] if plan.native_decode_splits is None else plan.native_decode_splits)[ordinary].tolist(),
                   stock_splits=cuts[:real].tolist(),
                   max_abs=(actual.float()-expected.float()).abs().flatten(1).max(1).values.tolist(),
                   mismatched_bf16_words=mismatch, passed=good,
                   scope="same-Q/native-KV attention only; no second model or GDN forward")

