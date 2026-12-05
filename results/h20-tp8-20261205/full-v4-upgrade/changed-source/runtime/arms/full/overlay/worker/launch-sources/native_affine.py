"""Certify the live stock BF16 page map once per eligible model forward."""

from collections import Counter
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from time import monotonic_ns

import torch
from page_plan import build
from full_tp import SIZE, trace_fields


PAGE = 256
MIN_PREFIX = 4096
MIN_Q, MAX_Q = 64, 4096
from osdi_tp8_geometry import profile_geometry
_g = profile_geometry()
QUERY_HEADS, KV_HEADS, HEAD_WIDTH = _g.q_heads, _g.kv_heads, _g.width
MODE = os.environ["OSDI_NATIVE_AFFINE_MODE"]
if MODE != "certify":
    raise ValueError("H200 timed route requires fixed certify mode")
TRACE = Path(os.environ["OSDI_NATIVE_AFFINE_TRACE"])


@dataclass
class Plan:
    metadata: object
    mode: str
    bases: torch.Tensor
    witness: dict
    layers: list = field(default_factory=list)
    checked: bool = False


def emit(event, **fields):
    fields.update(trace_fields())
    from full_v4_trace_io import append
    append(TRACE, (json.dumps(dict(event=event, monotonic_ns=monotonic_ns(), **fields)) + '\n').encode())


def prepare(backend, batch):
    backend._osdi_affine = None

    q_lens, prefixes = batch.extend_seq_lens_cpu, batch.extend_prefix_lens_cpu
    if (backend.page_size != PAGE or backend.use_mla or backend.dcp_size != 1
            or backend.num_head != QUERY_HEADS or backend.num_kv_head != KV_HEADS
            or backend.enable_deterministic or backend.use_sliding_window_kv_pool
            or backend.kv_index_translator.is_translating
            or batch.batch_size != 1 or batch.forward_mode.name != "EXTEND"
            or batch.spec_info is not None or q_lens is None or prefixes is None
            or len(q_lens) != 1 or len(prefixes) != 1 or not MIN_Q <= q_lens[0] <= MAX_Q
            or prefixes[0] < MIN_PREFIX or torch.cuda.is_current_stream_capturing()):
        return
    mode = MODE
    if mode == "stock":
        return
    if mode not in {"certify", "verify"}:
        raise ValueError("unknown native affine route control")
    meta = backend.forward_metadata
    indices = meta.kv_indices
    tokens, q = int(prefixes[0]), int(q_lens[0])
    if (indices.dtype != torch.int64 or indices.shape != (tokens,) or not indices.is_contiguous()
            or meta.kv_indptr.shape != (2,) or meta.qo_indptr.shape != (2,)):
        return
    start = monotonic_ns()
    bases = build(meta.kv_indptr, indices)
    n_pages = (tokens + PAGE - 1) // PAGE
    witness = dict(mode=mode, prefix=tokens, queries=q, physical_pages=n_pages,
                   plan_enqueue_ns=monotonic_ns() - start, plan_bytes=bases.nbytes,
                   forward_iter=batch.forward_iter, rids=list(batch.rids or ()),
                   local_q_heads=QUERY_HEADS, local_kv_heads=KV_HEADS, head_width=HEAD_WIDTH)
    if mode == "verify":
        assert meta.kv_indptr.tolist() == [0, tokens] and meta.qo_indptr.tolist() == [0, q]
        pages = bases[:n_pages].tolist()
        runs = []
        prior = None
        for base in pages:
            if base < 0:
                prior = None
                continue
            if prior is None or base != prior + PAGE:
                runs.append(1)
            else:
                runs[-1] += 1
            prior = base
        witness.update(physical_page_bases=pages, gather_pages=pages.count(-1), run_pages=dict(Counter(runs)),
                       max_run_pages=max(runs, default=0), num_runs=len(runs))
        emit("native_affine_plan_observed", **witness)
    backend._osdi_affine = Plan(meta, mode, bases, witness)


def dense_layout(tensor, heads):
    return tensor.dtype == torch.bfloat16 and tensor.is_contiguous() and tensor.ndim == 3 and tensor.shape[1:] == (heads, HEAD_WIDTH)


def launch(backend, batch, layer, kernel, *args, **kwargs):
    plan = backend._osdi_affine
    query, key, value, output, keys, values, q_offsets, kv_offsets, indices, mask, causal = args[:11]
    if (plan.metadata is not backend.forward_metadata or indices is not plan.metadata.kv_indices
            or kv_offsets is not plan.metadata.kv_indptr or q_offsets is not plan.metadata.qo_indptr
            or len(query) != plan.witness["queries"] or output.dtype != torch.bfloat16
            or any(t.dtype != torch.bfloat16 for t in (query, key, value))
            or query.shape[1:] != (QUERY_HEADS, HEAD_WIDTH)
            or key.shape[1:] != (KV_HEADS, HEAD_WIDTH) or value.shape[1:] != (KV_HEADS, HEAD_WIDTH)
            or not dense_layout(keys, KV_HEADS) or not dense_layout(values, KV_HEADS)
            or not causal or mask is not None or kwargs["sliding_window_size"] != -1
            or any(kwargs[name] is not None for name in ("sinks", "score_mod", "aux_tensors", "window_kv_offsets"))
            or kwargs["logit_cap"] > 0 or kwargs["xai_temperature_len"] > 0
            or args[13:15] != (1.0, 1.0) or batch.spec_info is not None):
        return kernel(*args, **kwargs)
    if plan.mode == "verify" and not plan.checked:
        plan.checked = True
        rows = torch.tensor([0, len(query) // 2, len(query) - 1], device=query.device)
        old_lse = torch.empty(query.shape[:2], device=query.device, dtype=torch.float32)
        new_lse = torch.empty_like(old_lse)
        kernel(*args, **kwargs, lse_extend=old_lse)
        sample = output.index_select(0, rows)
        kernel(*args, **kwargs, lse_extend=new_lse, validated_page_bases=plan.bases)
        new_sample = output.index_select(0, rows)
        same_value = torch.equal(sample, new_sample)
        same_lse = torch.equal(old_lse, new_lse)
        emit("native_affine_real_layer_quality", layer=layer, queries=len(query),
             sampled_queries=[0, len(query) // 2, len(query) - 1], sampled_bitwise_equal=same_value,
             sampled_max_abs=float((sample.float() - new_sample.float()).abs().max()),
             all_lse_bitwise_equal=same_lse, all_lse_max_abs=float((old_lse - new_lse).abs().max()))
        if not (same_value and same_lse):
            raise RuntimeError("affine index changed real model attention")
    else:
        kernel(*args, **kwargs, validated_page_bases=plan.bases)
    plan.layers.append(layer)
    if tuple(plan.layers) == _g.dense_ids:
        emit("native_affine_forward_done", **plan.witness, applied_layers=plan.layers)
