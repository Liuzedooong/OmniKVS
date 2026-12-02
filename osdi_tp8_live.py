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
