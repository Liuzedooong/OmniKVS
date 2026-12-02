"""Checked B1/B2 ordinary decode metadata for the frozen CUDA graph backend."""
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import local
import json
import os
from pathlib import Path
import time

import torch

from page_plan import build
from full_tp import SIZE, trace_fields

from osdi_tp8_geometry import profile_geometry
_g = profile_geometry()
QUERY_HEADS, KV_HEADS, HEAD_WIDTH = _g.q_heads, _g.kv_heads, _g.width
_forward = local()


def configured_batches(raw):
    batches = frozenset(int(item.strip()) for item in raw.split(",") if item.strip())
    if batches - {1, 2}:
        raise ValueError("OSDI_NATIVE_DECODE_PAGE_BATCHES supports only 1 and 2")
    return batches


BATCHES = configured_batches(os.environ.get("OSDI_NATIVE_DECODE_PAGE_BATCHES", ""))
TRACE = os.environ.get("OSDI_DECODE_PAGE_EPOCHS")


@dataclass
class Plan:
    indices: torch.Tensor
    bases: torch.Tensor
    replay_count: int = 0
    capturing: bool = False
    captured_layers: set = field(default_factory=set)


def eligible(backend, batch):
    return (batch in BATCHES and backend.page_size == 256 and backend.max_context_len > 0
            and backend.dcp_size == 1 and not backend.use_mla
            and backend.num_head == QUERY_HEADS and backend.num_kv_head == KV_HEADS
            and not (backend.sliding_window_size or 0) > 0)


def prepare(backend, batch, mode, spec_info, capturing):
    if spec_info is not None or not mode.is_decode_or_idle() or not eligible(backend, batch):
        return
    indices = backend.cuda_graph_kv_indices
    bound = min(indices.numel(), batch * backend.max_context_len)
    plans = getattr(backend, "_osdi_ordinary_decode_plans", None)
    if plans is None:
        plans = backend._osdi_ordinary_decode_plans = {}
    plan = plans.get(batch)
    if plan is None or plan.indices is not indices:
        if not capturing:
            raise RuntimeError("decode page plan replay has no matching capture owner")
        bases = torch.empty(bound // 256 + batch + 1, device=indices.device, dtype=indices.dtype)
        plan = plans[batch] = Plan(indices, bases)
    # The producer just wrote kv_indptr and kv_indices on this stream. The
    # captured dense layers borrow only this address; its values are rebuilt.
    plan.capturing = capturing
    if capturing:
        plan.captured_layers.clear()
    build(backend.kv_indptr[:batch + 1], indices[:bound], out=plan.bases)
    if not capturing:
        plan.replay_count += 1
        n = plan.replay_count
        window = getattr(_forward, "rebuilt", None)
        sample = TRACE and (n == 1 or n % 32 == 0)
        if window is None and not sample:
            return
        rebuilt = dict(batch=batch, count=n, bytes=plan.bases.nbytes, index_owner=id(plan.indices),
                       page_table_owner=id(plan.bases), captured_layers=sorted(plan.captured_layers),
                       local_q_heads=QUERY_HEADS, local_kv_heads=KV_HEADS, head_width=HEAD_WIDTH)
        if window is not None:
            window.append(rebuilt)
        if sample:
            emit("ordinary_decode_plan_rebuilt", **rebuilt)


def graph_bases(backend, forward_batch, layer, q, kv_indices):
    batch = q.shape[0]
    if (not eligible(backend, batch) or layer.tp_q_head_num != QUERY_HEADS
            or layer.tp_k_head_num != KV_HEADS or layer.qk_head_dim != HEAD_WIDTH
            or forward_batch.spec_info is not None
            or kv_indices is not getattr(backend, "cuda_graph_kv_indices", None)):
        return None
    plan = backend._osdi_ordinary_decode_plans[batch]
    if plan.indices is not kv_indices:
        raise RuntimeError("captured dense layer has a different page plan owner")
    if plan.capturing and torch.cuda.is_current_stream_capturing():
        plan.captured_layers.add(layer.layer_id)
    return plan.bases


def emit(event, **fields):
    with Path(TRACE).open("a") as log:
        log.write(json.dumps(dict(event=event, stamp=time.monotonic_ns(), pid=os.getpid(),
                                  **fields) | trace_fields()) + "\n")


@contextmanager
def observe_rebuilds(ordinary):
    previous = getattr(_forward, "rebuilt", None)
    window = [] if TRACE and ordinary else None
    _forward.rebuilt = window
    try:
        yield window
    finally:
        _forward.rebuilt = previous


def graph_replayed(window, *, rids, forward_iter, used_graph, graph_bs, graph_engine, launch_ns):
    # A rebuild alone does not prove a graph ran or that its dense layers read this table.
    if window is None or len(window) != 1 or used_graph is not True or graph_engine != "FullCudaGraphBackend":
        return
    proof, = window
    if proof["batch"] != graph_bs or tuple(proof["captured_layers"]) != _g.dense_ids:
        return
    emit("ordinary_decode_page_graph_replayed", **proof, rids=list(rids), forward_iter=forward_iter,
         used_graph=used_graph, graph_bs=graph_bs, graph_engine=graph_engine, launch_ns=launch_ns)
