"""Complete FA3 dense attention for ordinary AND Full private/mixed paths.

Replaces the old Triton dense kernels on EVERY path of the hybrid SGLang worker:
  1. Ordinary native decode (CUDA graph capture/replay + eager fallback)
  2. Ordinary native prefill/extend (including Breakable CUDA Graph replay)
  3. Full mixed/private decode (multi_worker.py::decode):
       - ordinary native peers in a mixed batch
       - private owners' native prefix/tail segments
       - private owners' direct native view blocks
       - private owners' rolling Host-expanded Q4 BF16 blocks
       - multi-owner shared Host-expanded Q4 BF16 blocks (batched in one FA3 call)
  4. Full mixed/private extend (multi_worker.py::extend):
       - ordinary peers in a mixed extend batch (causal=True)
       - private owners' native prefix+tail+new tokens (causal=True, return_softmax_lse=True)
       - private owners' rolling Host-expanded Q4 history blocks (causal=False, return_softmax_lse=True)
  5. Single-owner rolling_private.py fallback

Geometry (q_heads, kv_heads, head_dim) and dense layer IDs are discovered dynamically
from the live backend/pool so the same code works on both:
  - H200 TP2 Qwen3.8-27B      : (12, 2, 256), 16 dense layers
  - H20  TP8 Qwen3.5-122B-A10B: ( 4, 1, 256), 12 dense layers
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import time


PAGE = 256
SUPPORTED_HEAD_DIM = 256
PHASES = {"prefill", "decode", "both"}
PRIVATE_FA3_ENABLED = os.environ.get("OSDI_BACKEND_STUDY_PRIVATE_FA3", "1") == "1"


@dataclass
class DecodeBuffers:
    pages: object
    lengths: object
    kv_offsets: object
    query_offsets: object
    captures: dict
    geometry: tuple
    dense_layers: tuple | None = None
    capture_layers: set | None = None
    capture_count: int = 0


@dataclass
class MixedDecodePlan:
    page_table: object
    cache_seqlens: object
    cu_seqlens_q: object
    single_q_offsets: object
    identity_pages: object
    block_seqlens: dict
    layers_seen: set = field(default_factory=set)
    fa3_block_calls: int = 0
    fa3_shared_calls: int = 0


@dataclass
class MixedExtendRowPlan:
    page_table: object
    cache_seqlens: object
    cu_seqlens_q: object
    query_len: int


@dataclass
class MixedExtendPlan:
    rows: tuple
    identity_pages: object
    block_seqlens: dict
    layers_seen: set = field(default_factory=set)
    fa3_block_calls: int = 0


def _torch():
    import torch

    return torch


def _fill_metadata():
    from sglang.kernels.ops.attention.metadata import normal_decode_set_metadata

    return normal_decode_set_metadata


def _kernel():
    from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache

    return flash_attn_with_kvcache


def _merge_state():
    from sglang.kernels.ops.attention.merge_state import merge_state_triton

    return merge_state_triton


def _event(name, **fields):
    try:
        import resident

        resident.write(name, pid=os.getpid(), monotonic_ns=time.monotonic_ns(), **fields)
        return
    except ModuleNotFoundError:
        pass
    target = os.environ.get("OSDI_BACKEND_STUDY_EVENTS")
    if not target:
        return
    with Path(target).open("a") as log:
        log.write(json.dumps({
            "event": name,
            "wall_ns": time.time_ns(),
            "pid": os.getpid(),
            "monotonic_ns": time.monotonic_ns(),
            **fields,
        }) + "\n")


def _missing_context():
    try:
        from missing_decode_graph import CAPTURE_MISSING, REPLAY_MISSING

        return CAPTURE_MISSING.get(), REPLAY_MISSING.get() is not None
    except ModuleNotFoundError:
        return False, False


def _batch_has_active_private(batch):
    """True iff *this specific batch* contains a live private owner slot."""
    try:
        import resident
    except ModuleNotFoundError:
        return False
    if not resident.ACTIVE:
        return False
    slots = getattr(batch, "req_pool_indices_cpu", None)
    if slots is None:
        # Defense in depth: if CPU slot mirror is absent while resident.ACTIVE is
        # non-empty, avoid guessing and let the caller's fallback handle it.
        return True
    return any(int(slot) in resident.ACTIVE for slot in slots.tolist())


def _geometry(backend):
    return (int(backend.num_head), int(backend.num_kv_head), int(backend.v_head_dim))


def _dense_layers(backend):
    pool = getattr(backend, "token_to_kv_pool", None)
    mapping = getattr(pool, "full_attention_layer_id_mapping", None)
    if mapping:
        return tuple(sorted(int(layer_id) for layer_id in mapping))
    layers = getattr(backend, "full_attn_layers", None)
    if layers:
        return tuple(sorted(int(layer_id) for layer_id in layers))
    return None


def _supported_backend(backend):
    q_heads, kv_heads, head_dim = _geometry(backend)
    return (
        backend.page_size == PAGE
        and q_heads > 0
        and kv_heads > 0
        and q_heads % kv_heads == 0
        and head_dim == SUPPORTED_HEAD_DIM
        and backend.dcp_size == 1
        and not backend.use_mla
        and not backend.enable_deterministic
        and not backend.use_sliding_window_kv_pool
        and not backend.kv_index_translator.is_translating
    )


def _supported_layer(backend, layer, attn_type, query, key, value):
    geom = _geometry(backend)
    return (
        (layer.tp_q_head_num, layer.tp_k_head_num, layer.qk_head_dim) == geom
        and layer.tp_v_head_num == geom[1]
        and layer.v_head_dim == geom[2]
        and layer.attn_type == attn_type
        and not layer.is_cross_attention
        and layer.k_scale is None
        and layer.v_scale is None
        and layer.sliding_window_size in (None, -1)
        and layer.logit_cap == 0
        and layer.xai_temperature_len <= 0
        and query.dtype == key.dtype == value.dtype == _torch().bfloat16
    )


def _fill(backend, batch, lengths, kv_offsets, pages):
    bs, width = pages.shape
    _fill_metadata()(
        lengths, kv_offsets, pages, backend.req_to_token,
        batch.req_pool_indices[:bs], width, batch.seq_lens[:bs], 0, PAGE,
    )


def _assert_page_aligned_slots(indices, first_tokens):
    """Verify every token slot lives inside a contiguous 256-token physical page.

    Uses torch._assert_async on CUDA so there is zero host-device sync on the hot path.
    """
    torch = _torch()
    n = indices.numel()
    token_pos = torch.arange(n, device=indices.device, dtype=indices.dtype)
    expected = first_tokens[token_pos // PAGE] + (token_pos % PAGE)
    ok = (
        ((first_tokens >= PAGE) & ((first_tokens % PAGE) == 0)).all()
        & (indices == expected).all()
    )
    if indices.is_cuda:
        torch._assert_async(
            ok,
            "FA3 private/mixed page table requires page-aligned contiguous physical slots",
        )
    elif not bool(ok.item()):
        raise RuntimeError(
            "FA3 private/mixed page table requires page-aligned contiguous physical slots"
        )


def _normalize_lse(softmax_lse, total_q, q_heads):
    """Normalize FA3 natural-log LSE to [total_q, q_heads] fp32 across varlen/batched layouts."""
    torch = _torch()
    if softmax_lse.shape == (q_heads, total_q):
        out = softmax_lse.T
    elif softmax_lse.shape == (total_q, q_heads):
        out = softmax_lse
    elif softmax_lse.shape == (total_q, q_heads, 1):
        out = softmax_lse.squeeze(-1)
    elif softmax_lse.shape == (1, q_heads, total_q):
        out = softmax_lse.squeeze(0).T
    else:
        raise RuntimeError(
            f"Unexpected FA3 softmax_lse shape {tuple(softmax_lse.shape)} "
            f"for (q_heads={q_heads}, total_q={total_q})"
        )
    if out.dtype != torch.float32:
        out = out.float()
    return out.contiguous()


def _call_fa3_raw(query, k_4d, v_4d, pages, lengths, query_offsets, max_query,
                  scaling, *, causal, return_lse=False, out=None):
    result = _kernel()(
        q=query,
        k_cache=k_4d,
        v_cache=v_4d,
        page_table=pages,
        cache_seqlens=lengths,
        cu_seqlens_q=query_offsets,
        max_seqlen_q=max_query,
        softmax_scale=scaling,
        causal=causal,
        return_softmax_lse=return_lse,
        ver=3,
        out=out,
    )
    if return_lse:
        if not isinstance(result, tuple) or len(result) < 2:
            raise RuntimeError("FA3 kernel did not return (out, softmax_lse)")
        attn_out, softmax_lse, *_ = result
        return attn_out, _normalize_lse(softmax_lse, query.shape[0], query.shape[1])
    if out is not None and result is not out:
        out.copy_(result)
        return out
    return result


def _validate_kv_pool(key, value, kv_heads, head_dim, dtype):
    for cache in (key, value):
        if (cache.ndim != 3 or cache.shape[1:] != (kv_heads, head_dim)
                or cache.shape[0] % PAGE or cache.dtype != dtype
                or not cache.is_contiguous()):
            raise RuntimeError("FA3 requires the verified native per-rank K/V pool geometry")


def _call(backend, layer, query, out, pages, lengths, query_offsets, max_query):
    q_heads, kv_heads, head_dim = _geometry(backend)
    key, value = backend.token_to_kv_pool.get_kv_buffer(layer.layer_id)
    _validate_kv_pool(key, value, kv_heads, head_dim, query.dtype)
    q_3d = query.reshape(-1, q_heads, head_dim).contiguous()
    o_3d = out.reshape_as(q_3d)
    _call_fa3_raw(
        q_3d,
        key.view(-1, PAGE, kv_heads, head_dim),
        value.view(-1, PAGE, kv_heads, head_dim),
        pages,
        lengths,
        query_offsets,
        max_query,
        layer.scaling,
        causal=True,
        return_lse=False,
        out=o_3d,
    )
    return out


# ---------------------------------------------------------------------------
# Ordinary Native Decode (CUDA Graph + Eager) & Ordinary Native Prefill
# ---------------------------------------------------------------------------


def init_decode(backend, max_bs, phase):
    if phase not in PHASES:
        raise ValueError(f"Invalid backend study phase {phase!r}")
    if phase == "prefill" or not _supported_backend(backend):
        return
    torch = _torch()
    width = (backend.max_context_len + PAGE - 1) // PAGE
    if width <= 0 or (width - 1) * PAGE >= backend.req_to_token.shape[1]:
        raise ValueError("FA3 graph page table exceeds the native request map")

    options = dict(device=backend.device, dtype=torch.int32)
    backend._backend_study_fa3_decode = DecodeBuffers(
        pages=torch.zeros((max_bs, width), **options),
        lengths=torch.zeros(max_bs, **options),
        kv_offsets=torch.zeros(max_bs + 1, **options),
        query_offsets=torch.arange(max_bs + 1, **options),
        captures={},
        geometry=_geometry(backend),
        dense_layers=_dense_layers(backend),
    )


def update_decode(backend, batch):
    buffers = getattr(backend, "_backend_study_fa3_decode", None)
    if buffers is None or not batch.forward_mode.is_decode() or batch.spec_info is not None:
        return
    bs = batch.batch_size
    _fill(backend, batch, buffers.lengths[:bs], buffers.kv_offsets[:bs + 1], buffers.pages[:bs])


def decode(backend, batch, layer, query, key, value, out, attn_type):
    if (not batch.forward_mode.is_decode() or batch.spec_info is not None
            or not _supported_backend(backend)
            or not _supported_layer(backend, layer, attn_type, query, key, value)):
        return None
    capturing_missing, replaying_missing = _missing_context()
    if capturing_missing or replaying_missing:
        return None
    if _batch_has_active_private(batch):
        return None

    bs = batch.batch_size
    if query.shape[0] != bs:
        raise RuntimeError("FA3 decode requires one decode token per request row")

    buffers = getattr(backend, "_backend_study_fa3_decode", None)
    is_graph = (
        buffers is not None
        and backend.forward_metadata.kv_indices is getattr(backend, "cuda_graph_kv_indices", None)
    )
    if is_graph:
        result = _call(backend, layer, query, out, buffers.pages[:bs], buffers.lengths[:bs],
                       buffers.query_offsets[:bs + 1], 1)
        if buffers.capture_layers is not None and _torch().cuda.is_current_stream_capturing():
            buffers.capture_layers.add(layer.layer_id)
        return result

    # Eager native decode (non-graph): still accelerate with FA3 instead of falling back to Triton.
    if _torch().cuda.is_current_stream_capturing() or not getattr(batch, "rids", None):
        return None
    seq_lens_cpu = getattr(batch, "seq_lens_cpu", None)
    if seq_lens_cpu is None or seq_lens_cpu.numel() < bs:
        return None
    plan = getattr(batch, "_backend_study_fa3_eager_decode", None)
    if plan is None or plan[0] is not backend.forward_metadata:
        torch = _torch()
        max_seq = max(seq_lens_cpu[:bs].tolist())
        if max_seq <= 0 or max_seq > backend.max_context_len:
            return None
        width = (max_seq + PAGE - 1) // PAGE
        options = dict(device=backend.device, dtype=torch.int32)
        pages = torch.zeros((bs, width), **options)
        lengths = torch.empty(bs, **options)
        kv_offsets = torch.empty(bs + 1, **options)
        query_offsets = torch.arange(bs + 1, **options)
        _fill(backend, batch, lengths, kv_offsets, pages)
        plan = (backend.forward_metadata, pages, lengths, query_offsets)
        batch._backend_study_fa3_eager_decode = plan
    return _call(backend, layer, query, out, plan[1], plan[2], plan[3], 1)


def _decode_buffers(attn_backend):
    from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend

    dense = attn_backend.full_attn_backend
    if isinstance(dense, HybridAttnBackend):
        dense = dense.decode_backend
    return getattr(dense, "_backend_study_fa3_decode", None)


def _graph_identity(key):
    return dict(size=key.size, stream_idx=key.stream_idx, variant_label=key.variant_label,
                attention_variant=key.attention_variant)


@contextmanager
def ordinary_capture(attn_backend, key, engine):
    buffers = _decode_buffers(attn_backend)
    if buffers is None:
        yield
        return
    if buffers.capture_layers is not None:
        raise RuntimeError("nested ordinary FA3 graph capture")
    buffers.captures.pop(key, None)
    layers = buffers.capture_layers = set()
    try:
        yield
    finally:
        buffers.capture_layers = None
    buffers.capture_count += 1
    layer_ids = tuple(sorted(layers))
    capture_id = buffers.capture_count
    buffers.captures[key] = (capture_id, layer_ids, set())
    _event("backend_study_fa3_decode_enqueued", graph=_graph_identity(key), engine=engine,
           capture_id=capture_id, layer_ids=layer_ids, geometry=buffers.geometry)


def ordinary_replayed(attn_backend, key, batch, engine):
    buffers = _decode_buffers(attn_backend)
    if buffers is None or key not in buffers.captures or not getattr(batch, "rids", None):
        return
    capture_id, layer_ids, reported = buffers.captures[key]
    rids = tuple(batch.rids)
    if any(rid not in reported for rid in rids):
        reported.update(rids)
        _event("backend_study_fa3_native_graph_replay", graph=_graph_identity(key),
               engine=engine, capture_id=capture_id, raw_batch_size=batch.batch_size,
               rids=rids, layer_ids=layer_ids)


def prefill(backend, batch, layer, query, key, value, out, attn_type, private_active=False):
    # Note: do NOT reject ordinary-only batches merely because another unrelated
    # request happens to be parked in resident.ACTIVE. Only skip if this batch
    # itself contains a private owner (which forward_if_private already intercepts).
    if (batch.forward_mode.name != "EXTEND" or batch.spec_info is not None
            or not _supported_backend(backend)
            or not _supported_layer(backend, layer, attn_type, query, key, value)):
        return None
    if private_active and _batch_has_active_private(batch):
        return None
    if not getattr(batch, "rids", None) or _torch().cuda.is_current_stream_capturing():
        return None
    try:
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
            is_in_breakable_cuda_graph,
        )
        in_bcg = is_in_breakable_cuda_graph()
    except ModuleNotFoundError:
        in_bcg = False

    q_lens, prefixes = batch.extend_seq_lens_cpu, batch.extend_prefix_lens_cpu
    if (q_lens is None or prefixes is None or not q_lens
            or len(q_lens) != batch.batch_size or len(prefixes) != batch.batch_size
            or min(q_lens) <= 0 or min(prefixes) < 0):
        return None
    total_q = sum(q_lens)
    if total_q > query.shape[0] or total_q > out.shape[0]:
        return None

    plan = getattr(batch, "_backend_study_fa3_prefill", None)
    if plan is None or plan[0] is not backend.forward_metadata:
        torch = _torch()
        max_seq = max(prefix + q for prefix, q in zip(prefixes, q_lens))
        if max_seq > backend.max_context_len:
            return None
        width = (max_seq + PAGE - 1) // PAGE
        options = dict(device=backend.device, dtype=torch.int32)
        pages = torch.zeros((batch.batch_size, width), **options)
        lengths = torch.empty(batch.batch_size, **options)
        kv_offsets = torch.empty(batch.batch_size + 1, **options)
        _fill(backend, batch, lengths, kv_offsets, pages)
        qo_indptr = backend.forward_metadata.qo_indptr.to(torch.int32)
        plan = (backend.forward_metadata, pages, lengths, qo_indptr, set())
        batch._backend_study_fa3_prefill = plan
    _call(backend, layer, query[:total_q], out[:total_q], plan[1], plan[2],
          plan[3], max(q_lens))
    layers = plan[4]
    layers.add(layer.layer_id)
    expected_layers = _dense_layers(backend)
    if expected_layers is not None and tuple(sorted(layers)) == expected_layers:
        reported = getattr(backend, "_backend_study_fa3_prefill_rids", None)
        if reported is None:
            reported = backend._backend_study_fa3_prefill_rids = set()
        if any(rid not in reported for rid in batch.rids):
            reported.update(batch.rids)
            _event("backend_study_fa3_prefill_enqueued", batch_size=batch.batch_size,
                   rids=list(batch.rids), prefix_tokens=prefixes, new_tokens=q_lens,
                   layer_ids=expected_layers, breakable_graph=in_bcg,
                   geometry=_geometry(backend))
    return out


# ---------------------------------------------------------------------------
# Full Mixed / Private Decode & Extend (multi_worker.py + rolling_private.py)
# Fixes the old 5.6 tok/s Triton fallback on mixed_page_decode / private paths!
# ---------------------------------------------------------------------------


def _build_mixed_decode_plan(plan, device):
    """Build certified 2D FA3 page table ONCE per ForwardBatch (reused across all dense layers)."""
    torch = _torch()
    n = len(plan.rows)
    row_lens = [int(r.indices.numel()) for r in plan.rows]
    if not row_lens or min(row_lens) <= 0:
        raise RuntimeError("mixed FA3 decode requires non-empty native KV indices per row")
    max_pages = max((length + PAGE - 1) // PAGE for length in row_lens)
    options = dict(device=device, dtype=torch.int32)
    page_table = torch.zeros((n, max_pages), **options)
    for row_idx, r in enumerate(plan.rows):
        first_tokens = r.indices[::PAGE]
        _assert_page_aligned_slots(r.indices, first_tokens)
        page_table[row_idx, :first_tokens.numel()] = (first_tokens // PAGE).to(torch.int32)
    cache_seqlens = torch.tensor(row_lens, **options)
    cu_seqlens_q = torch.arange(n + 1, **options)
    max_block_pages = max(plan.block_offsets.keys(), default=1)
    identity_pages = torch.arange(max_block_pages, **options).unsqueeze(0)
    block_seqlens = {
        cnt: torch.tensor([cnt * PAGE], **options) for cnt in plan.block_offsets
    }
    return MixedDecodePlan(
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        single_q_offsets=cu_seqlens_q[:2],
        identity_pages=identity_pages,
        block_seqlens=block_seqlens,
    )


def _get_mixed_decode_plan(plan, device):
    fa3_plan = getattr(plan, "_backend_study_fa3_mixed_decode", None)
    if fa3_plan is None:
        fa3_plan = _build_mixed_decode_plan(plan, device)
        object.__setattr__(plan, "_backend_study_fa3_mixed_decode", fa3_plan)
    return fa3_plan


def _block_seqlen(fa3_plan, count, device):
    tensor = fa3_plan.block_seqlens.get(count)
    if tensor is None:
        torch = _torch()
        tensor = torch.tensor([count * PAGE], device=device, dtype=torch.int32)
        fa3_plan.block_seqlens[count] = tensor
    return tensor


def _identity_pages(fa3_plan, count, device):
    if count <= fa3_plan.identity_pages.shape[1]:
        return fa3_plan.identity_pages[:, :count]
    torch = _torch()
    fa3_plan.identity_pages = torch.arange(count, device=device, dtype=torch.int32).unsqueeze(0)
    return fa3_plan.identity_pages


def mixed_decode(backend, layer, plan, q, out, kcache, vcache, workspace, compute, reads,
                 forward_iter, *, arena_pipe_cls, query_scratch_fn, consume_shared_fn,
                 shared_blocks_fn, history_range_usable_fn, record_fn,
                 step_read_cls, dispatch_profile=None, tp8_numerics=False):
    """FA3 replacement for multi_worker.py::decode().

    Runs EVERY attention call in a mixed/private decode batch on FA3:
      - Step 1: One batched FA3 call for ALL rows' native KV spans (both ordinary peers
                and private owners' native prefix/tail + sponsor-borrowed pages).
      - Step 2: Batched FA3 call per shared Host-expanded Q4 chunk across multi-owner groups.
      - Step 3: FA3 call per independent private owner's direct native view or rolling
                Host-expanded Q4 chunk (already 4D [count, PAGE, kv_heads, D] BF16!).
      - Exact FP32 log-sum-exp reduction via merge_state_triton (natural log, matching FA3).
    """
    if not PRIVATE_FA3_ENABLED or not _supported_backend(backend):
        return None
    torch = _torch()
    q_heads, kv_heads, head_dim = _geometry(backend)
    if (q.ndim != 3 or q.shape[1:] != (q_heads, head_dim) or q.dtype != torch.bfloat16
            or kcache.ndim != 3 or vcache.ndim != 3
            or kcache.shape != vcache.shape or kcache.shape[1:] != (kv_heads, head_dim)
            or kcache.shape[0] % PAGE or not kcache.is_contiguous() or not vcache.is_contiguous()):
        return None

    merge_state_triton = _merge_state()
    fa3_plan = _get_mixed_decode_plan(plan, q.device)
    k_4d = kcache.view(-1, PAGE, kv_heads, head_dim)
    v_4d = vcache.view(-1, PAGE, kv_heads, head_dim)
    n = q.size(0)
    private = {r.obj["id"]: (row, r) for row, r in enumerate(plan.rows) if r.obj is not None}

    # Step 1: Batched FA3 across ALL n rows' native spans (ordinary peers + private native spans).
    native_out, native_lse = _call_fa3_raw(
        q, k_4d, v_4d, fa3_plan.page_table, fa3_plan.cache_seqlens,
        fa3_plan.cu_seqlens_q, 1, layer.scaling, causal=True, return_lse=True,
    )

    def _attend_native_block(row, native_ids, count):
        first_tokens = native_ids[::PAGE]
        _assert_page_aligned_slots(native_ids, first_tokens)
        direct_table = (first_tokens // PAGE).to(torch.int32).unsqueeze(0)
        return _call_fa3_raw(
            q[row:row + 1], k_4d, v_4d, direct_table,
            _block_seqlen(fa3_plan, count, q.device), fa3_plan.single_q_offsets,
            1, layer.scaling, causal=False, return_lse=True,
        )

    def _attend_expanded_block(row, chunk, count):
        k_chunk, v_chunk = chunk
        return _call_fa3_raw(
            q[row:row + 1], k_chunk, v_chunk, _identity_pages(fa3_plan, count, q.device),
            _block_seqlen(fa3_plan, count, q.device), fa3_plan.single_q_offsets,
            1, layer.scaling, causal=False, return_lse=True,
        )

    def independent(row, entry, accumulator, lse_row, part, part_lse, skip=None, count=None):
        start = entry.native_prefix_pages if skip is None else skip
        pipe = arena_pipe_cls(
            entry.obj, compute, reads, skip=start, use_packed=True, count=count,
            borrowed=entry.borrowed, banks=(kcache, vcache),
        )
        direct = (
            len(private) == 1 and skip is None and count is None
            and entry.borrowed is not None and entry.borrowed.preserve_order
            and os.environ.get("OSDI_CEILING_DIRECT_VIEW", "1") == "1"
            and kcache.ndim == vcache.ndim == 3
            and kcache.is_contiguous() and vcache.is_contiguous()
        )
        if entry.borrowed is not None and layer.layer_id == entry.obj["layers"][0]:
            view_key = (entry.borrowed.lease_id, direct, str(plan.local_slots.dtype), True)
            if entry.obj.get("_direct_view_witness") != view_key:
                _event(
                    "native_view_decode_binding",
                    rid=entry.obj["id"],
                    lease_id=entry.borrowed.lease_id,
                    eligible=direct,
                    index_dtype=str(plan.local_slots.dtype),
                    physical_slots_dtype=str(entry.borrowed.slots.dtype),
                    bases_required=False,
                    metadata=entry.borrowed.decode_metadata is not None,
                    contiguous_banks=kcache.is_contiguous() and vcache.is_contiguous(),
                    retained_pages=entry.borrowed.pages,
                    kernel="flash_attn_with_kvcache_v3",
                )
                entry.obj["_direct_view_witness"] = view_key
        with pipe.attention_blocks(
            entry.obj["layers"].index(layer.layer_id), plan.local_slots.dtype,
            direct=direct, page_plan=False,
        ) as blocks:
            for blk_pages, chunk, native_ids, _native_bases in blocks:
                if native_ids is not None:
                    blk_out, blk_lse = _attend_native_block(row, native_ids, blk_pages)
                else:
                    blk_out, blk_lse = _attend_expanded_block(row, chunk, blk_pages)
                fa3_plan.fa3_block_calls += 1
                part.copy_(blk_out)
                part_lse.copy_(blk_lse)
                merge_state_triton(
                    accumulator, lse_row, part, part_lse,
                    output=accumulator, output_lse=lse_row,
                )

    if workspace is None:
        for row, entry in enumerate(plan.rows):
            sl = slice(row, row + 1)
            if entry.obj is None:
                out[sl].copy_(native_out[sl])
            else:
                owner = entry.obj["arena_owner"]
                with owner.scratch(compute):
                    part, norm = query_scratch_fn(owner, 1)
                    part[0].copy_(native_out[sl])
                    norm[0].copy_(native_lse[sl])
                    independent(row, entry, part[0], norm[0], part[1], norm[1])
                    out[sl].copy_(part[0])
        _record_private_fa3_step(fa3_plan, plan, private, layer, phase="decode")
        record_fn(plan, private, layer, fa3_plan.page_table, fa3_plan.identity_pages)
        return (0, len(private))

    accum, lse, address = workspace[0], workspace[1], workspace[-1]
    accum, lse = accum[:n], lse[:n]
    accum.copy_(native_out)
    lse.copy_(native_lse)

    def accumulate_private(entries, tails, segment):
        for (row, entry), intervals in zip(entries, tails, strict=True):
            skip, cnt = intervals[segment]
            if cnt:
                temp, norm = query_scratch_fn(entry.obj["arena_owner"], 1)
                independent(row, entry, accum[row:row + 1], lse[row:row + 1],
                            temp[1], norm[1], skip, cnt)

    handled = set()
    sharing = os.environ.get("OSDI_STRICT_MULTI_SHARE") == "1"
    groups = plan.step_reads if plan.step_reads is not None else (
        shared_blocks_fn(tuple(entry.obj.get("host_read_proof") for _, entry in private.values()))
        if sharing else ()
    )
    for group in groups:
        mark = None
        step_read = group if isinstance(group, step_read_cls) else None
        if step_read is not None:
            group = step_read.plan
        ids = tuple(p.rid for p in group.owners)
        if any(rid in handled for rid in ids):
            continue
        range_choice = plan.history_range
        partial_range = range_choice is not None and step_read is range_choice.step
        if partial_range and any(rid not in private for rid in ids):
            continue
        selected = [private[rid] for rid in ids]
        entries = [entry for _, entry in selected]
        if partial_range:
            if not history_range_usable_fn(range_choice, layer.layer_id, entries, private):
                continue
        elif step_read is not None:
            if not all(e.obj.get("host_read_proof") is proof
                       for e, proof in zip(entries, group.owners, strict=True)):
                raise RuntimeError("live owner replaced its cached Host proof")
        elif not all(
                group.begin == e.obj["shape"].head // PAGE
                and group.end == e.obj["shape"].endpoint // PAGE
                and e.obj["layers"] == entries[0].obj["layers"] for e in entries):
            continue
        pages = group.end - group.begin
        if 2 * pages > address.numel():
            continue
        lead_row, lead = selected[0]
        start = group.begin - lead.obj["shape"].head // PAGE
        if not partial_range:
            if not (start == lead.native_prefix_pages and all(
                    entry.native_prefix_pages == lead.native_prefix_pages for entry in entries)):
                raise RuntimeError("shared Host plan disagrees with readers' native coverage")
        if step_read is not None:
            from joint_runtime import host_range, host_result
            import resident

            action, mark = host_range(plan, group, step_read, resident.write)
            if action == "rolling":
                host_result(plan, resident.write, mark, "rolling", "independent_expansion", group)
                continue
        with ExitStack() as scope:
            for entry in entries:
                scope.enter_context(entry.obj["arena_owner"].scratch(compute))
            pipeline = arena_pipe_cls(
                lead.obj, compute, reads, skip=start,
                count=pages if partial_range else None,
            )
            table = address.flatten()[:2 * pages].view(2, pages)
            live = {rid: row for rid, (row, _) in private.items()}

            def attend_partial_rows(blk_pages, work):
                k_chunk, v_chunk = work
                m = len(selected)
                q_sel = (
                    q[selected[0][0]:selected[0][0] + 1]
                    if m == 1
                    else torch.stack([q[row] for row, _ in selected], dim=0).contiguous()
                )
                id_pages = _identity_pages(fa3_plan, blk_pages, q.device)
                shared_pages = id_pages if m == 1 else id_pages.expand(m, blk_pages).contiguous()
                shared_lens = (
                    _block_seqlen(fa3_plan, blk_pages, q.device)
                    if m == 1
                    else _block_seqlen(fa3_plan, blk_pages, q.device).expand(m).contiguous()
                )
                shared_q_offs = fa3_plan.cu_seqlens_q[:m + 1]
                blk_out, blk_lse = _call_fa3_raw(
                    q_sel, k_chunk, v_chunk, shared_pages, shared_lens, shared_q_offs,
                    1, layer.scaling, causal=False, return_lse=True,
                )
                fa3_plan.fa3_shared_calls += 1
                for idx, (row, entry) in enumerate(selected):
                    temp, norm = query_scratch_fn(entry.obj["arena_owner"], 1)
                    part, part_lse = temp[1], norm[1]
                    part.copy_(blk_out[idx:idx + 1])
                    part_lse.copy_(blk_lse[idx:idx + 1])
                    if tp8_numerics:
                        from osdi_tp8_live import verify_shared

                        verify_shared(
                            layer, group, selected, row, q[row:row + 1],
                            k_chunk.view(-1, kv_heads, head_dim),
                            v_chunk.view(-1, kv_heads, head_dim),
                            part, part_lse, backend.forward_metadata.num_kv_splits,
                            forward_iter, len(plan.rows) - len(private),
                        )
                    acc, log_norm = accum[row:row + 1], lse[row:row + 1]
                    merge_state_triton(
                        acc, log_norm, part, part_lse,
                        output=acc, output_lse=log_norm,
                    )

            with consume_shared_fn(
                group, live, enabled=True, pipeline=pipeline, address_table=table,
                packed_scratch=None, attend=None, grouped_head_tile=None,
                local_slots=None, offsets=None, splits=None,
                step_read=step_read, layer_id=layer.layer_id,
                attend_rows=attend_partial_rows,
            ) as consumer:
                if consumer is not None:
                    if partial_range:
                        accumulate_private(selected, range_choice.tails, 0)
                    consumer(lead.obj["layers"].index(layer.layer_id), q, accum, lse)
                    if partial_range:
                        accumulate_private(selected, range_choice.tails, 1)
                    handled.update(ids)
                    if partial_range and layer.layer_id == group.layers[0]:
                        steps = lead.obj.get("strict_multi_steps", {}).get("decode", 0)
                        if steps in (0, 1, 6, 15, 30, 63, 127, 255):
                            _event(
                                "partial_shared_host_range",
                                owners=ids,
                                begin=group.begin,
                                end=group.end,
                                saved_pages=range_choice.saved_pages,
                                saved_expansions=range_choice.saved_expansions,
                                query_blocks=range_choice.query_blocks,
                                step=steps,
                                kernel="flash_attn_with_kvcache_v3",
                            )
        if mark is not None:
            from joint_runtime import host_result
            import resident

            if consumer is None:
                host_result(plan, resident.write, mark, "rolling", "shared_consumer_declined", group)
            else:
                host_result(plan, resident.write, mark, "shared_range", "committed", group)

    for rid, (row, entry) in private.items():
        if rid not in handled:
            owner = entry.obj["arena_owner"]
            with owner.scratch(compute):
                temp, temp_lse = query_scratch_fn(owner, 1)
                independent(row, entry, accum[row:row + 1], lse[row:row + 1], temp[1], temp_lse[1])

    out.copy_(accum)
    _record_private_fa3_step(fa3_plan, plan, private, layer, phase="decode")
    record_fn(plan, private, layer, fa3_plan.page_table, fa3_plan.identity_pages)
    return (len(handled), len(private) - len(handled))


def _build_mixed_extend_plan(plan, out_cache_loc, device):
    """Build certified per-row FA3 page tables ONCE per mixed extend ForwardBatch."""
    torch = _torch()
    options = dict(device=device, dtype=torch.int32)
    row_plans = []
    for entry in plan.rows:
        sl = slice(entry.low, entry.high)
        q_len = entry.high - entry.low
        full_slots = (
            torch.cat((entry.indices, out_cache_loc[sl]))
            if entry.indices.numel() > 0
            else out_cache_loc[sl]
        )
        total_kv = full_slots.numel()
        if total_kv <= 0:
            raise RuntimeError("mixed FA3 extend row has zero KV tokens")
        first_tokens = full_slots[::PAGE]
        _assert_page_aligned_slots(full_slots, first_tokens)
        row_table = (first_tokens // PAGE).to(torch.int32).unsqueeze(0)
        row_plans.append(MixedExtendRowPlan(
            page_table=row_table,
            cache_seqlens=torch.tensor([total_kv], **options),
            cu_seqlens_q=torch.tensor([0, q_len], **options),
            query_len=q_len,
        ))
    max_block_pages = max(plan.block_offsets.keys(), default=1)
    identity_pages = torch.arange(max_block_pages, **options).unsqueeze(0)
    block_seqlens = {
        cnt: torch.tensor([cnt * PAGE], **options) for cnt in plan.block_offsets
    }
    return MixedExtendPlan(
        rows=tuple(row_plans),
        identity_pages=identity_pages,
        block_seqlens=block_seqlens,
    )


def mixed_extend(backend, layer, plan, batch, q, out, kcache, vcache, compute, reads,
                 *, arena_pipe_cls, query_scratch_fn):
    """FA3 replacement for multi_worker.py::extend().

    Assumes backend._set_kv_buffer has already written this step's new K/V tokens
    at batch.out_cache_loc (multi_worker.py line 654).
    - Ordinary peer row: FA3 with causal=True over native prefix + new tokens.
    - Private owner row:
        * Native prefix + native tail + new tokens: FA3 with causal=True, return_softmax_lse=True.
        * Each rolling Host-expanded historical Q4 chunk: FA3 with causal=False (all historical
          keys strictly precede all suffix queries), return_softmax_lse=True.
        * Reduced via merge_state_triton in FP32.
    """
    if not PRIVATE_FA3_ENABLED or not _supported_backend(backend):
        return False
    torch = _torch()
    q_heads, kv_heads, head_dim = _geometry(backend)
    if (q.ndim != 3 or q.shape[1:] != (q_heads, head_dim) or q.dtype != torch.bfloat16
            or kcache.ndim != 3 or vcache.ndim != 3
            or kcache.shape != vcache.shape or kcache.shape[1:] != (kv_heads, head_dim)
            or kcache.shape[0] % PAGE or not kcache.is_contiguous() or not vcache.is_contiguous()):
        return False

    merge_state_triton = _merge_state()
    fa3_plan = getattr(plan, "_backend_study_fa3_mixed_extend", None)
    if fa3_plan is None:
        fa3_plan = _build_mixed_extend_plan(plan, batch.out_cache_loc, q.device)
        object.__setattr__(plan, "_backend_study_fa3_mixed_extend", fa3_plan)

    k_4d = kcache.view(-1, PAGE, kv_heads, head_dim)
    v_4d = vcache.view(-1, PAGE, kv_heads, head_dim)
    private = {r.obj["id"]: (row, r) for row, r in enumerate(plan.rows) if r.obj is not None}

    for entry, row_plan in zip(plan.rows, fa3_plan.rows, strict=True):
        sl = slice(entry.low, entry.high)
        q_row = q[sl].contiguous()
        if entry.obj is None:
            _call_fa3_raw(
                q_row, k_4d, v_4d, row_plan.page_table, row_plan.cache_seqlens,
                row_plan.cu_seqlens_q, row_plan.query_len, layer.scaling,
                causal=True, return_lse=False, out=out[sl],
            )
        else:
            owner = entry.obj["arena_owner"]
            with owner.scratch(compute):
                partial, lse = query_scratch_fn(owner, row_plan.query_len)
                nat_out, nat_lse = _call_fa3_raw(
                    q_row, k_4d, v_4d, row_plan.page_table, row_plan.cache_seqlens,
                    row_plan.cu_seqlens_q, row_plan.query_len, layer.scaling,
                    causal=True, return_lse=True,
                )
                partial[0].copy_(nat_out)
                lse[0].copy_(nat_lse)
                pipe = arena_pipe_cls(entry.obj, compute, reads)
                with pipe.blocks(entry.obj["layers"].index(layer.layer_id)) as blocks:
                    for pages, work in blocks:
                        k_chunk, v_chunk = work
                        blk_out, blk_lse = _call_fa3_raw(
                            q_row, k_chunk, v_chunk,
                            _identity_pages(fa3_plan, pages, q.device),
                            _block_seqlen(fa3_plan, pages, q.device),
                            row_plan.cu_seqlens_q, row_plan.query_len,
                            layer.scaling, causal=False, return_lse=True,
                        )
                        fa3_plan.fa3_block_calls += 1
                        partial[1].copy_(blk_out)
                        lse[1].copy_(blk_lse)
                        merge_state_triton(
                            partial[0], lse[0], partial[1], lse[1],
                            output=partial[0], output_lse=lse[0],
                        )
                out[sl].copy_(partial[0])

    _record_private_fa3_step(fa3_plan, plan, private, layer, phase="extend")
    return True


def _record_private_fa3_step(fa3_plan, plan, private, layer, *, phase):
    fa3_plan.layers_seen.add(layer.layer_id)
    if not private:
        return
    _, lead_row = next(iter(private.values()))
    lead = lead_row.obj
    if layer.layer_id != lead["layers"][-1]:
        return
    steps = lead.setdefault("_backend_study_fa3_private_steps", {})
    step = steps[phase] = steps.get(phase, 0) + 1
    if step in (1, 2, 8, 32) or step % 128 == 0:
        _event(
            f"backend_study_fa3_private_{phase}_enqueued",
            owner=lead["id"],
            step=step,
            rows=len(plan.rows),
            private_owners=len(private),
            ordinary_peers=len(plan.rows) - len(private),
            layers=sorted(fa3_plan.layers_seen),
            expected_layers=list(lead["layers"]),
            fa3_block_calls=fa3_plan.fa3_block_calls,
            fa3_shared_calls=getattr(fa3_plan, "fa3_shared_calls", 0),
            kernel="flash_attn_with_kvcache_v3",
        )


def rolling_private_forward_fa3(backend, layer, plan, batch, phase, q, output, kcache, vcache):
    """FA3 replacement for single-owner rolling_private.py (when OSDI_STRICT_MULTI_OWNER=0)."""
    if not PRIVATE_FA3_ENABLED or not _supported_backend(backend):
        return False
    torch = _torch()
    q_heads, kv_heads, head_dim = _geometry(backend)
    if (q.ndim != 3 or q.shape[1:] != (q_heads, head_dim) or q.dtype != torch.bfloat16
            or kcache.ndim != 3 or vcache.ndim != 3
            or kcache.shape != vcache.shape or kcache.shape[1:] != (kv_heads, head_dim)
            or kcache.shape[0] % PAGE or not kcache.is_contiguous() or not vcache.is_contiguous()):
        return False

    merge_state_triton = _merge_state()
    k_4d = kcache.view(-1, PAGE, kv_heads, head_dim)
    v_4d = vcache.view(-1, PAGE, kv_heads, head_dim)
    options = dict(device=q.device, dtype=torch.int32)

    def _row_table(slots):
        first_tokens = slots[::PAGE]
        _assert_page_aligned_slots(slots, first_tokens)
        return (first_tokens // PAGE).to(torch.int32).unsqueeze(0)

    # 1. Private owner
    pipe = plan.obj["block_pipeline"]
    row_start, row_stop = plan.first, plan.last
    q_len = row_stop - row_start
    queries = q[row_start:row_stop].contiguous()
    partial, lse = pipe.output_scratch(q_len, phase == "decode")
    native_slots = (
        plan.real_prefix
        if phase == "decode"
        else torch.cat((plan.real_prefix, batch.out_cache_loc[row_start:row_stop]))
    )
    nat_table = _row_table(native_slots)
    nat_seqlens = torch.tensor([native_slots.numel()], **options)
    q_offs = torch.tensor([0, q_len], **options)
    layer_index = plan.obj["layers"].index(layer.layer_id)
    with pipe.blocks(layer_index) as blocks:
        nat_out, nat_lse = _call_fa3_raw(
            queries, k_4d, v_4d, nat_table, nat_seqlens, q_offs, q_len,
            layer.scaling, causal=True, return_lse=True,
        )
        partial[0].copy_(nat_out)
        lse[0].copy_(nat_lse)
        for pages, work in blocks:
            k_chunk, v_chunk = work
            id_table = torch.arange(pages, **options).unsqueeze(0)
            blk_lens = torch.tensor([pages * PAGE], **options)
            blk_out, blk_lse = _call_fa3_raw(
                queries, k_chunk, v_chunk, id_table, blk_lens, q_offs, q_len,
                layer.scaling, causal=False, return_lse=True,
            )
            partial[1].copy_(blk_out)
            lse[1].copy_(blk_lse)
            merge_state_triton(
                partial[0], lse[0], partial[1], lse[1],
                output=partial[0], output_lse=lse[0],
            )
        output[row_start:row_stop].copy_(partial[0])

    # 2. Ordinary peer spans
    for span in plan.peers:
        num_peer_rows = span.high - span.low
        offsets_cpu = span.offsets.tolist()
        q_pos = span.first
        for i in range(num_peer_rows):
            cnt = 1 if phase == "decode" else span.query_counts[i]
            sl = slice(q_pos, q_pos + cnt)
            q_pos += cnt
            prefix_slots = span.indices[offsets_cpu[i]:offsets_cpu[i + 1]]
            full_slots = (
                prefix_slots
                if phase == "decode"
                else (torch.cat((prefix_slots, batch.out_cache_loc[sl]))
                      if prefix_slots.numel() > 0 else batch.out_cache_loc[sl])
            )
            peer_table = _row_table(full_slots)
            peer_lens = torch.tensor([full_slots.numel()], **options)
            peer_q_offs = torch.tensor([0, cnt], **options)
            _call_fa3_raw(
                q[sl].contiguous(), k_4d, v_4d, peer_table, peer_lens, peer_q_offs, cnt,
                layer.scaling, causal=True, return_lse=False, out=output[sl],
            )
    return True
