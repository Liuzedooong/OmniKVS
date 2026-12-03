"""SM90 FP32 indexed FlashInfer GDN decode (dynamic geometry for TP2 27B & TP8 122B).

Upstream SGLang enables FlashInfer's in-place indexed state pool only for sm_major >= 10,
falling back on SM90 (H200 / H20) to `ssm_states[cache_indices]` gather + scatter. Under
CUDA graph padding (`cache_indices == -1`), PyTorch negative indexing silently aliases `-1`
to the last live Mamba state slot and causes repeated padding rows to race-overwrite it.

This helper invokes FlashInfer's FP32 T=1 indexed kernel directly on SM90 (`sm_major == 9`),
remapping dummy capture slot `0` to `-1` so all negative/dummy rows are skipped cleanly by
the kernel without touching any live slot.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time

import torch


TRACE = os.environ.get("OSDI_BACKEND_STUDY_GDN_DECODE_TRACE", "1") == "1"


@dataclass
class Capture:
    calls: int = 0


_capture = None


def indexed_decode(fn, *, q, k, v, a, b, A_log, dt_bias, pool, slots):
    """Call FlashInfer's FP32 T=1 indexed pool API without gather/scatter.

    Validates dynamic per-rank geometry:
      - H200 TP2 Qwen3.8-27B      : q/k=(B,1,8,128), v=(B,1,24,128), pool=(S,24,128,128)
      - H20  TP8 Qwen3.5-122B-A10B: q/k=(B,1,2,128), v=(B,1, 8,128), pool=(S, 8,128,128)
    """
    rows = slots.numel()
    if (pool.ndim != 4 or pool.dtype != torch.float32 or not pool.is_contiguous()
            or slots.ndim != 1 or slots.dtype != torch.int32
            or q.ndim != 4 or k.ndim != 4 or v.ndim != 4):
        raise RuntimeError("Unexpected SM90 GDN decode tensor rank, dtype, or contiguity")
    num_k_heads, head_k_dim = int(q.shape[2]), int(q.shape[3])
    num_v_heads, head_v_dim = int(v.shape[2]), int(v.shape[3])
    if (num_k_heads <= 0 or num_v_heads <= 0 or num_v_heads % num_k_heads != 0
            or tuple(q.shape) != (rows, 1, num_k_heads, head_k_dim)
            or tuple(k.shape) != (rows, 1, num_k_heads, head_k_dim)
            or tuple(v.shape) != (rows, 1, num_v_heads, head_v_dim)
            or tuple(pool.shape[1:]) != (num_v_heads, head_v_dim, head_k_dim)
            or q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype):
        raise RuntimeError(
            f"Unexpected SM90 GDN decode geometry: q={tuple(q.shape)} v={tuple(v.shape)} "
            f"pool={tuple(pool.shape)}"
        )

    # Static Mamba allocators only issue live slots 1..N. Capture uses dummy slot 0,
    # while real graph padding arrives as -1. Remap 0 -> -1 so negative rows fully skip.
    indices = slots.masked_fill(slots == 0, -1)
    output, updated = fn(
        q=q, k=k, v=v, state=None, A_log=A_log, a=a, dt_bias=dt_bias, b=b,
        use_qk_l2norm=True, initial_state=pool, initial_state_indices=indices,
    )
    if (updated is not pool or tuple(output.shape) != (rows, 1, num_v_heads, head_v_dim)
            or output.dtype != torch.bfloat16):
        raise RuntimeError("Unexpected FlashInfer indexed GDN decode return contract")
    if _capture is not None and torch.cuda.is_current_stream_capturing():
        _capture.calls += 1
    return output


def _tp_rank():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


def _event(name, **fields):
    try:
        import resident

        resident.write(name, pid=os.getpid(), tp_rank=_tp_rank(),
                       monotonic_ns=time.monotonic_ns(), **fields)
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
            "tp_rank": _tp_rank(),
            "monotonic_ns": time.monotonic_ns(),
            **fields,
        }) + "\n")


def _expected_gdn_layers(runner):
    model_runner = getattr(runner, "model_runner", None)
    pool = getattr(model_runner, "token_to_kv_pool", None)
    mapping = getattr(pool, "linear_attention_layer_id_mapping", None)
    if mapping:
        return len(mapping)
    model_config = getattr(model_runner, "model_config", None)
    hf_cfg = getattr(model_config, "hf_text_config", None) or getattr(model_config, "hf_config", None)
    layer_types = getattr(hf_cfg, "layer_types", None)
    if layer_types:
        return sum(1 for kind in layer_types if kind == "linear_attention")
    return None


@contextmanager
def graph_capture(runner, key):
    """Count kernel enqueues for one actual model graph capture, not its warmups."""
    if not TRACE:
        yield
        return
    try:
        from missing_decode_graph import CAPTURE_MISSING
        missing = CAPTURE_MISSING.get()
    except ModuleNotFoundError:
        missing = False

    global _capture
    previous = _capture
    sample = Capture()
    _capture = sample
    engine = type(runner._missing_decode_graph if missing else runner.backend).__name__
    try:
        yield
    finally:
        _capture = previous

    if sample.calls:
        captured = getattr(runner, "_backend_study_gdn_decode_captured", None)
        if captured is None:
            captured = runner._backend_study_gdn_decode_captured = {}
        captured[missing, key] = sample.calls
        expected = _expected_gdn_layers(runner)
        _event("backend_study_gdn_decode_enqueued", graph_key=repr(key),
               graph_bucket=key.size, engine=engine, missing_suffix=missing,
               layers=sample.calls,
               expected_layers=sample.calls if expected is None else expected,
               kernel="flashinfer.fp32_indexed_pretranspose")


def graph_replayed(runner, key, batch, backend, missing):
    captured = getattr(runner, "_backend_study_gdn_decode_captured", {})
    layers = captured.get((missing, key))
    if layers is None or not batch.forward_mode.is_decode() or not getattr(batch, "rids", None):
        return
    counts = getattr(runner, "_backend_study_gdn_decode_replays", None)
    if counts is None:
        counts = runner._backend_study_gdn_decode_replays = {}
    identity = (missing, key)
    count = counts.get(identity, 0) + 1
    counts[identity] = count
    seen = getattr(runner, "_backend_study_gdn_decode_rids", None)
    if seen is None:
        seen = runner._backend_study_gdn_decode_rids = {}
    known_rids = seen.setdefault(identity, set())
    new_rids = set(batch.rids) - known_rids
    if new_rids or count in (1, 2, 8, 32) or count % 256 == 0:
        known_rids.update(new_rids)
        expected = _expected_gdn_layers(runner)
        _event("backend_study_gdn_decode_graph_replay", graph_key=repr(key),
               graph_bucket=key.size, engine=type(backend).__name__,
               missing_suffix=missing, layers=layers,
               expected_layers=layers if expected is None else expected,
               raw_batch_size=batch.batch_size, rids=list(batch.rids), count=count,
               kernel="flashinfer.fp32_indexed_pretranspose")
