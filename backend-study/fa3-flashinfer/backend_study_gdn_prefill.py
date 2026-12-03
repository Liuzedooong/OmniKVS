"""Sparse witness for the FlashInfer GDN prefill kernel and state-checkpoint path.

Supports dynamic GDN layer layouts (48 layers on Qwen3.8-27B, 36 layers on Qwen3.5-122B-A10B).
"""

import json
import os
from pathlib import Path
import time


def prefill_patch(source):
    # The GDNAttnBackend dispatcher directly invokes the selected extend_kernel,
    # whose FlashInfer prefill implementation has no fallback.
    anchor = """            if forward_metadata.has_mamba_track_mask:
                self._track_mamba_state_extend(
                    forward_batch, h, ssm_states, forward_metadata
                )

        return core_attn_out
"""
    if source.count(anchor) != 1:
        raise ValueError("unexpected GDN prefill state tracking source")
    witness = """
            from backend_study_gdn_prefill import observed_prefill as _study_gdn_prefill

            _study_gdn_prefill(self, self.kernel_dispatcher.extend_kernel, forward_batch, layer,
                               forward_metadata, h)
"""
    return source.replace(
        anchor,
        anchor.replace("\n        return core_attn_out", witness + "\n        return core_attn_out"),
    )


def _expected_gdn_layers(gdn_backend):
    mapping = getattr(gdn_backend, "linear_attention_layer_id_mapping", None)
    if mapping:
        return tuple(sorted(int(i) for i in mapping))
    pool = getattr(gdn_backend, "token_to_kv_pool", None)
    mapping = getattr(pool, "linear_attention_layer_id_mapping", None)
    if mapping:
        return tuple(sorted(int(i) for i in mapping))
    # Fallback: read from layer_id_to_index / hybrid pool if exposed
    for attr in ("mamba_layer_ids", "linear_attn_layers"):
        val = getattr(gdn_backend, attr, None)
        if val:
            return tuple(sorted(int(i) for i in val))
    return None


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


def observed_prefill(gdn_backend, kernel, batch, layer, metadata, checkpoints):
    if not getattr(batch, "rids", None) or batch.forward_mode.name != "EXTEND":
        return
    name = type(kernel).__name__
    if name != "FlashInferGDNKernel":
        return
    sample = getattr(batch, "_backend_study_gdn_prefill", None)
    if sample is None or sample[0] is not metadata:
        sample = (metadata, set(), set())
        batch._backend_study_gdn_prefill = sample
    layers, checkpoint_counts = sample[1:]
    layers.add(int(layer.layer_id))
    checkpoint_counts.add(metadata.num_state_checkpoints if checkpoints is not None else 0)
    expected = _expected_gdn_layers(gdn_backend)
    if expected is not None:
        if len(layers) != len(expected) or tuple(sorted(layers)) != expected:
            return
    else:
        # Without an explicit layer map, emit on the first layer once per (rid, has_ckpt)
        if len(layers) != 1:
            return
    reported = getattr(kernel, "_backend_study_gdn_prefill_rids", None)
    if reported is None:
        reported = kernel._backend_study_gdn_prefill_rids = set()
    checkpoint_count = min(checkpoint_counts)
    keys = {(rid, checkpoint_count > 0) for rid in batch.rids}
    if keys <= reported:
        return
    reported.update(keys)
    _event(
        "backend_study_gdn_prefill_enqueued",
        kernel=name,
        batch_size=batch.batch_size,
        rids=list(batch.rids),
        layer_ids=tuple(sorted(layers)),
        prefix_tokens=batch.extend_prefix_lens_cpu,
        new_tokens=batch.extend_seq_lens_cpu,
        state_checkpoints=checkpoint_count,
    )
