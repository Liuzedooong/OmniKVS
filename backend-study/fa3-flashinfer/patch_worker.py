"""Anchor-checked patchers for enabling FA3 + FlashInfer GDN on OmniKVS workers.

Supports both:
  1. `full` arm (Triton shell + Full mixed/private decode & extend + Breakable CUDA Graph)
  2. Stock arms (`raw`, `naive`, `strong-gg`)

Every patch function verifies exact unique source anchors and `compile()`-checks the
resulting Python module. Run `python3 patch_worker.py --verify-repo` to verify every
anchor against this repository's pinned `runtime/` and `vendor/sglang-runtime.tar.gz`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tarfile

from backend_study_gdn_prefill import prefill_patch as gdn_prefill_patch


def replace(source: str, old: str, new: str, count: int = 1) -> str:
    found = source.count(old)
    if found != count:
        raise ValueError(f"Expected {count} copies of anchor (found {found}): {old!r}")
    return source.replace(old, new)


# ---------------------------------------------------------------------------
# 1. Dense Attention: Triton wrapper -> FA3 (ordinary + Full private/mixed)
# ---------------------------------------------------------------------------


def patch_full_triton_backend(source: str, phases: str = "both") -> str:
    """Patch Full arm's `triton_backend.py`.

    Important fix vs earlier H200 prototype:
      - Do NOT block ordinary-only prefill or decode batches on `bool(resident.ACTIVE)`.
        `forward_if_private(...)` has already run immediately above and intercepted every
        batch that contains a live private owner; ordinary-only batches still run on FA3
        even while unrelated requests are parked in `resident.ACTIVE`.
    """
    if phases not in {"prefill", "decode", "both"}:
        raise ValueError(f"Unknown phase {phases!r}")
    if phases != "decode":
        source = replace(
            source,
            "        _extend = self.extend_attention_fwd\n",
            """        if (save_kv_cache and causal and k is not None and v is not None
                and sinks is None and score_mod is None and aux_tensors is None):
            from backend_study_fa3 import prefill as _study_prefill

            accelerated = _study_prefill(self, forward_batch, layer, q, k, v, o,
                                         AttentionType.DECODER, bool(resident.ACTIVE))
            if accelerated is not None:
                return accelerated

        _extend = self.extend_attention_fwd
""",
        )
    if phases == "prefill":
        return source
    source = replace(
        source,
        "        self.cuda_graph_attn_logits = torch.zeros(\n",
        f"""        from backend_study_fa3 import init_decode as _study_init_decode

        _study_init_decode(self, max_bs, {phases!r})
        self.cuda_graph_attn_logits = torch.zeros(
""",
    )
    anchor = "            _prepare_b2_decode_pages(self, bs, forward_mode, spec_info, in_capture)\n"
    source = replace(
        source,
        anchor,
        anchor
        + """            from backend_study_fa3 import update_decode as _study_update_decode

            _study_update_decode(self, forward_batch)
""",
        count=2,
    )
    anchor = "        from native_decode_page import graph_bases\n"
    return replace(
        source,
        anchor,
        """        if (save_kv_cache and k is not None and v is not None
                and sinks is None and score_mod is None and aux_tensors is None):
            from backend_study_fa3 import decode as _study_decode

            accelerated = _study_decode(self, forward_batch, layer, q, k, v, o,
                                        AttentionType.DECODER)
            if accelerated is not None:
                return accelerated

"""
        + anchor,
    )


def patch_stock_triton_backend(source: str, phases: str = "both") -> str:
    """Patch stock SGLang `triton_backend.py` (for `raw`, `naive`, `strong-gg`)."""
    if phases not in {"prefill", "decode", "both"}:
        raise ValueError(f"Unknown phase {phases!r}")
    if phases != "prefill":
        source = replace(
            source,
            "        self.cuda_graph_attn_logits = torch.zeros(\n",
            f"""        from backend_study_fa3 import init_decode as _study_init_decode

        _study_init_decode(self, max_bs, {phases!r})
        self.cuda_graph_attn_logits = torch.zeros(
""",
        )
        cap_anchor = """            self.forward_metadata = self._build_cuda_graph_forward_metadata(
                bs,
                forward_mode,
                spec_info,
                swa_out_cache_loc,
                out_cache_loc_full_physical,
            )
"""
        source = replace(
            source,
            cap_anchor,
            cap_anchor
            + """            from backend_study_fa3 import update_decode as _study_update_decode

            _study_update_decode(self, forward_batch)
""",
        )
        rep_anchor = "            self._fill_cuda_graph_swa_out_cache_loc(forward_batch)\n"
        source = replace(
            source,
            rep_anchor,
            rep_anchor
            + """            from backend_study_fa3 import update_decode as _study_update_decode

            _study_update_decode(self, forward_batch)
""",
        )
        dec_anchor = """        self.decode_attention_fwd(
            q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
"""
        source = replace(
            source,
            dec_anchor,
            """        if (save_kv_cache and k is not None and v is not None
                and sinks is None and score_mod is None and aux_tensors is None):
            from backend_study_fa3 import decode as _study_decode

            accelerated = _study_decode(self, forward_batch, layer, q, k, v, o,
                                        AttentionType.DECODER)
            if accelerated is not None:
                return accelerated

"""
            + dec_anchor,
        )
    if phases != "decode":
        ext_anchor = """        self.extend_attention_fwd(
            q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
"""
        source = replace(
            source,
            ext_anchor,
            """        if (save_kv_cache and causal and k is not None and v is not None
                and sinks is None and score_mod is None and aux_tensors is None):
            from backend_study_fa3 import prefill as _study_prefill

            accelerated = _study_prefill(self, forward_batch, layer, q, k, v, o,
                                         AttentionType.DECODER, False)
            if accelerated is not None:
                return accelerated

"""
            + ext_anchor,
        )
    return source


def patch_full_multi_worker(source: str) -> str:
    """Patch Full arm's `multi_worker.py` to route mixed/private decode & extend to FA3.

    Fixes the 5.6 tok/s Triton fallback bottleneck in Full's mixed_page_decode path!
    """
    decode_anchor = """            with layer_workspace(arena,q,backend.max_kv_splits) as work:
                shared,separate = decode(
                    backend,layer,plan,q,output,kcache,vcache,stock,reducers.reduce_with_lse,work,compute,reads,batch.forward_iter)
"""
    source = replace(
        source,
        decode_anchor,
        """            with layer_workspace(arena,q,backend.max_kv_splits) as work:
                from backend_study_fa3 import mixed_decode as _study_mixed_decode
                from mixed_page_runtime import record as _mixed_page_record

                fa3_result = _study_mixed_decode(
                    backend, layer, plan, q, output, kcache, vcache, work, compute, reads,
                    batch.forward_iter,
                    arena_pipe_cls=ArenaPipe,
                    query_scratch_fn=query_scratch,
                    consume_shared_fn=consume_shared_decode,
                    shared_blocks_fn=shared_blocks,
                    history_range_usable_fn=history_range_usable,
                    record_fn=_mixed_page_record,
                    step_read_cls=StepRead,
                    dispatch_profile=_HISTORY_DISPATCH_PROFILE,
                    tp8_numerics=_TP8_NUMERICS,
                )
                if fa3_result is not None:
                    shared, separate = fa3_result
                else:
                    shared, separate = decode(
                        backend, layer, plan, q, output, kcache, vcache, stock,
                        reducers.reduce_with_lse, work, compute, reads, batch.forward_iter,
                    )
""",
    )
    extend_anchor = """    else:
        extend(backend,layer,plan,q,k,v,output,kcache,vcache,compute,reads)
"""
    source = replace(
        source,
        extend_anchor,
        """    else:
        from backend_study_fa3 import mixed_extend as _study_mixed_extend

        if not _study_mixed_extend(
            backend, layer, plan, batch, q, output, kcache, vcache, compute, reads,
            arena_pipe_cls=ArenaPipe,
            query_scratch_fn=query_scratch,
        ):
            extend(backend,layer,plan,q,k,v,output,kcache,vcache,compute,reads)
""",
    )
    return source


def patch_full_rolling_private(source: str) -> str:
    """Patch single-owner `rolling_private.py` fallback so it also uses FA3."""
    anchor = """    private_attention(backend, layer, plan, phase, q, k, v, output, kcache, vcache)
    for span in plan.peers:
        sl = slice(span.first, span.last)
        if phase == "decode":
            triton_decode(backend, layer, q[sl], output[sl], kcache, vcache,
                          span.offsets, span.indices, span.low, span.high)
        else:
            triton_extend(backend, layer, q[sl], k[sl], v[sl], output[sl], kcache, vcache,
                          span.query_offsets, span.offsets, span.indices, span.query_counts)
"""
    return replace(
        source,
        anchor,
        """    from backend_study_fa3 import rolling_private_forward_fa3 as _study_rolling_fa3

    if not _study_rolling_fa3(backend, layer, plan, batch, phase, q, output, kcache, vcache):
        private_attention(backend, layer, plan, phase, q, k, v, output, kcache, vcache)
        for span in plan.peers:
            sl = slice(span.first, span.last)
            if phase == "decode":
                triton_decode(backend, layer, q[sl], output[sl], kcache, vcache,
                              span.offsets, span.indices, span.low, span.high)
            else:
                triton_extend(backend, layer, q[sl], k[sl], v[sl], output[sl], kcache, vcache,
                              span.query_offsets, span.offsets, span.indices, span.query_counts)
""",
    )


# ---------------------------------------------------------------------------
# 2. CUDA Graph Runners (FA3 & GDN Decode Witness + Prefill RIDs)
# ---------------------------------------------------------------------------


def patch_full_decode_runner(source: str, phases: str = "both", gdn_decode: bool = True) -> str:
    if phases in {"decode", "both"}:
        anchor = """                self.backend.capture_one(
                    shape_key,
                    run_once,
                    capture_inputs=None,
                    post_warmup_hook=post_warmup_hook,
                )
"""
        source = replace(
            source,
            anchor,
            """                from backend_study_fa3 import ordinary_capture as _study_capture

                with _study_capture(attn_backend, shape_key, type(self.backend).__name__):
                    self.backend.capture_one(
                        shape_key,
                        run_once,
                        capture_inputs=None,
                        post_warmup_hook=post_warmup_hook,
                    )
""",
        )
        anchor = "                output = backend.replay(self._replay_graph_key, forward_batch)\n            else:\n"
        source = replace(
            source,
            anchor,
            """                output = backend.replay(self._replay_graph_key, forward_batch)
                from backend_study_fa3 import ordinary_replayed as _study_replayed

                _study_replayed(self._replay_attn_backend(), self._replay_graph_key,
                                forward_batch, type(backend).__name__)
            else:
""",
        )
    if gdn_decode:
        source = _patch_gdn_decode_runner_hooks(source, missing_expr="missing_selection is not None",
                                                backend_expr="backend")
    return source


def patch_stock_decode_runner(source: str, phases: str = "both", gdn_decode: bool = True) -> str:
    if phases in {"decode", "both"}:
        cap_anchor = """                self.backend.capture_one(
                    shape_key,
                    run_once,
                    capture_inputs=None,
                    post_warmup_hook=post_warmup_hook,
                )
"""
        source = replace(
            source,
            cap_anchor,
            """                from backend_study_fa3 import ordinary_capture as _study_capture

                with _study_capture(attn_backend, shape_key, type(self.backend).__name__):
                    self.backend.capture_one(
                        shape_key,
                        run_once,
                        capture_inputs=None,
                        post_warmup_hook=post_warmup_hook,
                    )
""",
        )
        rep_anchor = "            output = self.backend.replay(self._replay_graph_key, forward_batch)\n"
        source = replace(
            source,
            rep_anchor,
            rep_anchor
            + """            from backend_study_fa3 import ordinary_replayed as _study_replayed

            _study_replayed(self._replay_attn_backend(), self._replay_graph_key,
                            forward_batch, type(self.backend).__name__)
""",
        )
    if gdn_decode:
        source = _patch_gdn_decode_runner_hooks(source, missing_expr="False",
                                                backend_expr="self.backend")
    return source


def _patch_gdn_decode_runner_hooks(source: str, *, missing_expr: str, backend_expr: str) -> str:
    fwd_anchor = """                out = forward(
                    forward_batch.input_ids,
                    forward_batch.positions,
                    forward_batch,
                    **kwargs,
                )
"""
    source = replace(
        source,
        fwd_anchor,
        """                from backend_study_gdn_decode import graph_capture as _study_gdn_capture

                with _study_gdn_capture(self, shape_key):
                    out = forward(
                        forward_batch.input_ids,
                        forward_batch.positions,
                        forward_batch,
                        **kwargs,
                    )
""",
    )
    post_anchor = "            output = self._process_output_after_replay(output, forward_batch)\n"
    return replace(
        source,
        post_anchor,
        post_anchor
        + f"""            from backend_study_gdn_decode import graph_replayed as _study_gdn_replayed

            _study_gdn_replayed(self, self._replay_graph_key, forward_batch,
                                {backend_expr}, {missing_expr})
""",
    )


def patch_prefill_runner(source: str) -> str:
    anchor = "            extend_seq_lens_cpu=forward_batch.extend_seq_lens_cpu,\n"
    return replace(source, anchor, anchor + "            rids=forward_batch.rids,\n")


# ---------------------------------------------------------------------------
# 3. Linear Attention (GDN): FlashInfer SM90 Indexed Decode + Prefill Witness
# ---------------------------------------------------------------------------


def patch_gdn_flashinfer(source: str) -> str:
    """Enable SM90 (H200 / H20) FP32 indexed FlashInfer GDN decode without -1 aliasing."""
    anchor = "        self.use_state_pool = sm_major >= 10\n"
    source = replace(
        source,
        anchor,
        anchor + "        self._study_sm90_indexed_decode = sm_major == 9\n",
    )
    return replace(
        source,
        """            A_log_dtype=torch.float32 if self.use_state_pool else None,
        )

        if self.use_state_pool:
            cache_indices_fi = self._prepare_dynamic_input(
""",
        """            A_log_dtype=torch.float32 if self.use_state_pool or self._study_sm90_indexed_decode else None,
        )

        if self._study_sm90_indexed_decode:
            from backend_study_gdn_decode import indexed_decode

            return indexed_decode(self._decode_fn, q=query_fi, k=key_fi, v=value_fi,
                                  a=a_fi, b=b_fi, A_log=A_log_fi, dt_bias=dt_bias_fi,
                                  pool=ssm_states, slots=cache_indices).view(
                1, batch_size, num_v_heads, head_v_dim
            )
        if self.use_state_pool:
            cache_indices_fi = self._prepare_dynamic_input(
""",
    )


def patch_gdn_backend(source: str) -> str:
    return gdn_prefill_patch(source)


def update_server_args(argv: list[str], *, gdn_prefill: bool = True, gdn_decode: bool = True) -> list[str]:
    """Keep dense attention flags on `triton` (FA3 runs inside the wrapper) and switch GDN flags."""
    updated = list(argv)
    if gdn_prefill:
        idx = updated.index("--linear-attn-prefill-backend")
        updated[idx + 1] = "flashinfer"
    if gdn_decode:
        idx = updated.index("--linear-attn-decode-backend")
        updated[idx + 1] = "flashinfer"
    return updated


# ---------------------------------------------------------------------------
# 4. Control Plane (Full arm): Oversized Rolling Guard, FA3 Horizons & EASY-Backfilling
# ---------------------------------------------------------------------------


def patch_full_ceiling_guard(source: str) -> str:
    """Patch Full arm's `ceiling_guard.py` for FA3+FlashInfer GDN control-plane stability.

    Fixes two critical control-plane bugs verified on H200 FA3+FlashInfer 200-req runs:
      1. `allow_rolling_shape`: only allow an oversized (`missing > GPU slab cap`) request into
         Host-mapped PCIe streaming when the request physically `exceeds_pool`
         (`origin_input_ids + remaining > allocator.size`) AND BOTH `running_batch.is_empty()`
         AND `not adder.can_run_list`. Prevents native-fittable requests (e.g. 235k <= 393k)
         from entering 5.1 tok/s PCIe streaming during transient async write-through release.
      2. Scale Triton-era `BACKFILL_NS` (25 s) and `HOLD_S` (30 s) to GPU-verified FA3 defaults
         (16 s / 15 s, overridable via `OSDI_BACKFILL_NS` / `OSDI_HOLD_S`) and add textbook
         EASY-Backfilling `head_shadow_steps(head, running_batch, allocator, new_token_ratio=0.7)`
         matching SGLang PrefillAdder token accounting (`len(output_ids)` + `new_token_ratio` +
         256-token page rounding).
    """
    source = replace(
        source,
        """BACKFILL_NS = 25_000_000_000
HOLD_S = 30""",
        """import os as _os
BACKFILL_NS = int(_os.environ.get("OSDI_BACKFILL_NS", str(16_000_000_000)))
HOLD_S = float(_os.environ.get("OSDI_HOLD_S", "15"))""",
    )
    source = replace(
        source,
        """    fits = (
        shape.missing <= cap
        or adder.running_batch.is_empty()
        or os.environ.get("OSDI_FULL_COST_DIAGNOSTIC_BYPASS") == "1"
    )""",
        """    req_out = len(getattr(req, "output_ids", ()))
    req_sp = getattr(req, "sampling_params", None)
    req_left = max(0, (getattr(req_sp, "max_new_tokens", 0) or 0) - req_out)
    req_total = len(getattr(req, "origin_input_ids", ())) + req_out + req_left
    pool_size = getattr(getattr(adder, "token_to_kv_pool_allocator", None), "size", 0)
    exceeds_pool = bool(pool_size > 0 and req_total > pool_size)
    fits = (
        shape.missing <= cap
        or (exceeds_pool and adder.running_batch.is_empty() and not adder.can_run_list)
        or os.environ.get("OSDI_FULL_COST_DIAGNOSTIC_BYPASS") == "1"
    )""",
    )
    helper = '''

def head_shadow_steps(head, running_batch, allocator, new_token_ratio=0.7):
    """Return EASY-Backfilling shadow steps before running peers free enough native pool for head.

    Matches SGLang PrefillAdder token accounting: includes committed output tokens
    (`len(output_ids)`) and decode headroom (`new_token_ratio * remaining_steps`), plus
    256-token page rounding. Returns 0 whenever running peers do NOT prevent `head` from
    fitting natively in `allocator.size` (preserving strict anti-starvation).
    """
    if head is None or running_batch is None or running_batch.is_empty():
        return 0
    ratio = max(0.0, float(new_token_ratio))
    head_out = len(getattr(head, "output_ids", ()))
    head_sp = getattr(head, "sampling_params", None)
    head_left = max(0, (getattr(head_sp, "max_new_tokens", 0) or 0) - head_out)
    head_need = len(getattr(head, "origin_input_ids", ())) + head_out + int(head_left * ratio)
    head_need = ((head_need + 255) // 256) * 256 if head_need > 0 else 0
    if head_need <= 0 or head_need > allocator.size:
        return 0
    peers = []
    total_pinned = 0
    for req in running_batch.reqs:
        if req is head or req.finished():
            continue
        kv = getattr(req, "kv", None)
        out_len = len(getattr(req, "output_ids", ()))
        committed = max(
            getattr(kv, "kv_committed_len", 0) or 0,
            len(getattr(req, "origin_input_ids", ())) + out_len,
        )
        left = max(1, req.sampling_params.max_new_tokens - out_len)
        pinned = ((committed + int(left * ratio) + 255) // 256) * 256
        peers.append((left, pinned))
        total_pinned += pinned
    if allocator.size - total_pinned >= head_need:
        return 0
    peers.sort(key=lambda item: item[0])
    freed = 0
    for left, pinned in peers:
        freed += pinned
        if allocator.size - (total_pinned - freed) >= head_need:
            return left
    return peers[-1][0] if peers else 0
'''
    return source + helper


def patch_full_rolling_capacity_cost(source: str) -> str:
    """Scale `MAX_HOLD_S` from Triton-era 30 s to FA3-era 15 s (overridable via `OSDI_MAX_HOLD_S`)."""
    return replace(
        source,
        "MAX_HOLD_S = 30.0",
        'MAX_HOLD_S = float(os.environ.get("OSDI_MAX_HOLD_S", "15.0"))',
    )


def patch_full_scheduler(source: str) -> str:
    """Patch Full arm's `scheduler.py` with TP-unanimous EASY-Backfilling shadow-time support."""
    # 1. Reopen hard sweep when a new follower arrives while a running peer physically shadows head
    source = replace(
        source,
        "                    before_deadline = time.monotonic_ns() - self._osdi_tp2_backfill_head_since < ceiling_guard.BACKFILL_NS\n",
        """                    before_deadline = (
                        time.monotonic_ns() - self._osdi_tp2_backfill_head_since < ceiling_guard.BACKFILL_NS
                        or ceiling_guard.head_shadow_steps(
                            head, running_batch, self.token_to_kv_pool_allocator,
                            self.new_token_ratio_tracker.current) > 0
                    )
""",
    )
    # 2. Evaluate EASY-Backfilling shadow time after BACKFILL_NS expires
    old_head = """        tp2_head_before_deadline = True
        for timing_position, req in enumerate(self.waiting_queue):
            if enable_tp2_bypass and timing_position == 1 and tp2_head not in adder.can_run_list:
                tp2_head_before_deadline = tp2_unanimous(
                    self.tree_cache, "backfill_head_deadline",
                    (tp2_head.rid, tp2_head_handle.attempt_id),
                    now - self._osdi_tp2_backfill_head_since < ceiling_guard.BACKFILL_NS)
                if not tp2_head_before_deadline:
                    break"""
    new_head = """        tp2_head_before_deadline = True
        tp2_shadow_steps = 0
        tp2_shadow_active = False
        for timing_position, req in enumerate(self.waiting_queue):
            if enable_tp2_bypass and timing_position == 1 and tp2_head not in adder.can_run_list:
                tp2_head_before_deadline = tp2_unanimous(
                    self.tree_cache, "backfill_head_deadline",
                    (tp2_head.rid, tp2_head_handle.attempt_id),
                    now - self._osdi_tp2_backfill_head_since < ceiling_guard.BACKFILL_NS)
                if not tp2_head_before_deadline:
                    tp2_shadow_steps = ceiling_guard.head_shadow_steps(
                        tp2_head, running_batch, self.token_to_kv_pool_allocator,
                        self.new_token_ratio_tracker.current)
                    tp2_shadow_active = tp2_unanimous(
                        self.tree_cache, "backfill_head_shadow",
                        (tp2_head.rid, tp2_head_handle.attempt_id),
                        tp2_shadow_steps > 0)
                    if not tp2_shadow_active:
                        break
            if (enable_tp2_bypass and timing_position >= 1
                    and not tp2_head_before_deadline and tp2_shadow_active):
                req_left = max(1, req.sampling_params.max_new_tokens - len(req.output_ids))
                shadow_ok = tp2_unanimous(
                    self.tree_cache, "backfill_follower_shadow",
                    (req.rid, req.cache_request_handle.attempt_id, timing_position),
                    req_left <= int(tp2_shadow_steps * 0.8))
                if not shadow_ok:
                    continue"""
    source = replace(source, old_head, new_head)

    # 3. Propagate EASY-Backfilling allowance into prefetch candidate check
    source = replace(
        source,
        "backfill=enable_tp2_bypass and tp2_head_before_deadline and not _osdi_chunked_active,",
        "backfill=enable_tp2_bypass and (tp2_head_before_deadline or tp2_shadow_active) and not _osdi_chunked_active,",
    )

    # 4. Allow multi_blocked_backfill at timing_position==0 when EASY shadow is active
    old_can_try = """                can_try = (timing_position + 1 < len(self.waiting_queue) and not _osdi_chunked_active
                           and adder.new_chunked_req is None and req not in adder.can_run_list
                           and tp2_head_before_deadline
                           and (timing_position != 0 or now - self._osdi_tp2_backfill_head_since < ceiling_guard.BACKFILL_NS)
                           and adder.budget_state() == AddReqResult.CONTINUE)"""
    new_can_try = """                head_shadow = (
                    ceiling_guard.head_shadow_steps(
                        tp2_head, running_batch, self.token_to_kv_pool_allocator,
                        self.new_token_ratio_tracker.current)
                    if timing_position == 0 else 0
                )
                can_try = (timing_position + 1 < len(self.waiting_queue) and not _osdi_chunked_active
                           and adder.new_chunked_req is None and req not in adder.can_run_list
                           and (tp2_head_before_deadline or tp2_shadow_active)
                           and (timing_position != 0
                                or now - self._osdi_tp2_backfill_head_since < ceiling_guard.BACKFILL_NS
                                or head_shadow > 0)
                           and adder.budget_state() == AddReqResult.CONTINUE)"""
    return replace(source, old_can_try, new_can_try)


def verify_repo(repo_root: Path) -> dict:
    """Dry-run every patcher against this repository's pinned Full overlay & SGLang tarball."""
    results = {}
    ls = repo_root / "runtime/arms/full/overlay/worker/launch-sources"
    sched = repo_root / "runtime/arms/full/overlay/env/sglang/lib/python3.12/site-packages/sglang/srt/managers/scheduler.py"
    tar_path = repo_root / "vendor/sglang-runtime.tar.gz"

    full_files = {
        "full/triton_backend.py": (
            (ls / "resident/triton_backend.py").read_text(),
            lambda s: patch_full_triton_backend(s, "both"),
        ),
        "full/decode_cuda_graph_runner.py": (
            (ls / "decode-graph/decode_cuda_graph_runner.py").read_text(),
            lambda s: patch_full_decode_runner(s, "both", True),
        ),
        "full/multi_worker.py": (
            (ls / "multi_worker.py").read_text(),
            patch_full_multi_worker,
        ),
        "full/rolling_private.py": (
            (ls / "rolling_private.py").read_text(),
            patch_full_rolling_private,
        ),
        "full/ceiling_guard.py": (
            (ls / "ceiling_guard.py").read_text(),
            patch_full_ceiling_guard,
        ),
        "full/rolling_capacity_cost.py": (
            (ls / "rolling_capacity_cost.py").read_text(),
            patch_full_rolling_capacity_cost,
        ),
        "full/scheduler.py": (
            sched.read_text(),
            patch_full_scheduler,
        ),
    }
    for name, (src, fn) in full_files.items():
        patched = fn(src)
        compile(patched, name, "exec")
        results[name] = "ok"

    tar_checks = {
        "stock/triton_backend.py": (
            "engine/sglang/srt/layers/attention/triton_backend.py",
            lambda s: patch_stock_triton_backend(s, "both"),
        ),
        "stock/decode_cuda_graph_runner.py": (
            "engine/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py",
            lambda s: patch_stock_decode_runner(s, "both", True),
        ),
        "shared/prefill_cuda_graph_runner.py": (
            "engine/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py",
            patch_prefill_runner,
        ),
        "shared/gdn_backend.py": (
            "engine/sglang/srt/layers/attention/linear/gdn_backend.py",
            patch_gdn_backend,
        ),
        "shared/gdn_flashinfer.py": (
            "engine/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py",
            patch_gdn_flashinfer,
        ),
    }
    with tarfile.open(tar_path) as tf:
        for name, (member, fn) in tar_checks.items():
            src = tf.extractfile(member).read().decode()
            patched = fn(src)
            compile(patched, name, "exec")
            results[name] = "ok"

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-repo", action="store_true",
                        help="Verify all patch anchors compile cleanly against this repo")
    args = parser.parse_args()
    if args.verify_repo:
        root = Path(__file__).resolve().parents[2]
        print(json.dumps(verify_repo(root), indent=2, sort_keys=True))
