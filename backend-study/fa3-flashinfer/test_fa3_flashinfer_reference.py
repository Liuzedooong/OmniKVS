"""CPU & exact-SDPA math tests for the fixed FA3 + FlashInfer GDN reference code.

Verifies:
  1. Dynamic geometry on BOTH H200 TP2 27B (12Q/2KV/D256, 16 dense, 48 GDN)
     AND H20 TP8 122B (4Q/1KV/D256, 12 dense, 36 GDN).
  2. Ordinary-only batches STILL run FA3 even when another unrelated request is in resident.ACTIVE.
  3. Exact mathematical parity (via reference SDPA oracle!) of:
       - Full mixed_decode_fa3: ordinary native peers + private owner native prefix/tail
         + direct native view + rolling Host-expanded Q4 blocks + FP32 LSE merge
       - Full mixed_decode_fa3 with batched multi-owner shared Host-expanded blocks
       - Full mixed_extend_fa3: ordinary peer (causal) + private owner native (causal)
         + rolling expanded history blocks (non-causal) + FP32 LSE merge
       - Single-owner rolling_private_forward_fa3 (both decode and extend)
  4. SM90 FP32 indexed FlashInfer GDN decode:
       - Dynamic TP2 (8K/24V) and TP8 (2K/8V) geometry
       - Dummy slot 0 and repeated padding -1 never touch live state slots
  5. Anchor verification against the real OmniKVS runtime files & sglang-runtime.tar.gz.
"""

from collections import namedtuple
from contextlib import contextmanager
from contextvars import ContextVar
import math
import os
from pathlib import Path
import sys
import types
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import backend_study_fa3 as fa3
import backend_study_gdn_decode as gdn_decode
import backend_study_gdn_prefill as gdn_prefill
import patch_worker


DECODER = object()
ShapeKey = namedtuple("ShapeKey", "size stream_idx variant_label attention_variant")


def cpu_sdpa_fa3(*, q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q,
                 max_seqlen_q, softmax_scale, causal, return_softmax_lse=False, ver=3, out=None):
    """Exact FP32 CPU reference oracle matching sgl_kernel FA3 flash_attn_with_kvcache contract."""
    assert ver == 3
    total_q, q_heads, head_dim = q.shape
    num_pages, page_size, kv_heads, v_dim = k_cache.shape
    assert v_dim == head_dim and q_heads % kv_heads == 0
    group = q_heads // kv_heads
    bs = int(cache_seqlens.numel())
    assert cu_seqlens_q.numel() == bs + 1

    res = torch.empty_like(q) if out is None else out
    lse_out = torch.empty((q_heads, total_q), dtype=torch.float32)

    for row in range(bs):
        q0 = int(cu_seqlens_q[row].item())
        q1 = int(cu_seqlens_q[row + 1].item())
        q_len = q1 - q0
        kv_len = int(cache_seqlens[row].item())
        assert q_len > 0 and kv_len > 0

        n_pages = (kv_len + page_size - 1) // page_size
        pages = page_table[row, :n_pages].long()
        k_seq = k_cache[pages].reshape(n_pages * page_size, kv_heads, head_dim)[:kv_len].float()
        v_seq = v_cache[pages].reshape(n_pages * page_size, kv_heads, head_dim)[:kv_len].float()
        k_exp = k_seq.repeat_interleave(group, dim=1)  # [kv_len, q_heads, head_dim]
        v_exp = v_seq.repeat_interleave(group, dim=1)

        q_row = q[q0:q1].float()  # [q_len, q_heads, head_dim]
        # scores: [q_heads, q_len, kv_len]
        scores = torch.einsum("qhd,khd->hqk", q_row, k_exp) * softmax_scale
        if causal:
            # Bottom-right causal mask matching FlashAttention-3
            q_pos = torch.arange(q_len)[:, None] + (kv_len - q_len)
            k_pos = torch.arange(kv_len)[None, :]
            mask = k_pos > q_pos
            scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        lse = torch.logsumexp(scores, dim=-1)  # [q_heads, q_len] natural log!
        probs = torch.exp(scores - lse.unsqueeze(-1))
        o_row = torch.einsum("hqk,khd->qhd", probs, v_exp)  # [q_len, q_heads, head_dim]
        res[q0:q1].copy_(o_row.to(res.dtype))
        lse_out[:, q0:q1] = lse

    if return_softmax_lse:
        return res, lse_out
    return res


def cpu_merge_state(prefix_output, prefix_lse, suffix_output, suffix_lse,
                    output=None, output_lse=None):
    """Exact CPU mirror of sglang.kernels.ops.attention.merge_state.merge_state_triton."""
    max_lse = torch.maximum(prefix_lse, suffix_lse)
    p = torch.exp(prefix_lse - max_lse)
    s = torch.exp(suffix_lse - max_lse)
    denom = p + s
    merged_lse = torch.log(denom) + max_lse
    merged_out = (
        prefix_output.float() * (p / denom).unsqueeze(-1)
        + suffix_output.float() * (s / denom).unsqueeze(-1)
    )
    if output is not None:
        output.copy_(merged_out)
    else:
        output = merged_out
    if output_lse is not None:
        output_lse.copy_(merged_lse)
    else:
        output_lse = merged_lse
    return output, output_lse


def cpu_fill(lengths, offsets, pages, req_map, slots, width, seq_lens, delta, page_size):
    lengths.copy_(seq_lens + delta)
    offsets[0] = 0
    offsets[1:] = lengths.cumsum(0)
    for row, length in enumerate(lengths):
        first_tokens = torch.arange(0, int(length), page_size)
        pages[row, :len(first_tokens)] = req_map[slots[row], first_tokens] // page_size


def exact_monolithic_attention(q_row, k_seq, v_seq, scale, *, causal):
    """Ground-truth monolithic attention over concatenated [head, history, tail] tokens."""
    q_len, q_heads, d = q_row.shape
    kv_len, kv_heads, _ = k_seq.shape
    group = q_heads // kv_heads
    k_exp = k_seq.float().repeat_interleave(group, dim=1)
    v_exp = v_seq.float().repeat_interleave(group, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q_row.float(), k_exp) * scale
    if causal:
        q_pos = torch.arange(q_len)[:, None] + (kv_len - q_len)
        k_pos = torch.arange(kv_len)[None, :]
        scores = scores.masked_fill((k_pos > q_pos).unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("hqk,khd->qhd", probs, v_exp)


class FakeOwnerArena:
    def __init__(self, q_heads, head_dim):
        self.q_heads = q_heads
        self.head_dim = head_dim
        self._scratch = None

    @contextmanager
    def scratch(self, compute):
        yield

    def get_scratch(self, count):
        if self._scratch is None or self._scratch[0].shape[1] < count:
            self._scratch = (
                torch.zeros((2, count, self.q_heads, self.head_dim), dtype=torch.float32),
                torch.zeros((2, count, self.q_heads), dtype=torch.float32),
            )
        return self._scratch[0][:, :count], self._scratch[1][:, :count]


class FA3MixedAndDynamicGeometryTest(unittest.TestCase):
    def _make_backend(self, q_heads, kv_heads, dense_layers, kcache, vcache):
        return SimpleNamespace(
            page_size=256, num_head=q_heads, num_kv_head=kv_heads, v_head_dim=256,
            dcp_size=1, use_mla=False, enable_deterministic=False,
            use_sliding_window_kv_pool=False,
            kv_index_translator=SimpleNamespace(is_translating=False),
            device="cpu", max_context_len=2048,
            req_to_token=torch.arange(2048).unsqueeze(0).expand(8, -1).clone(),
            cuda_graph_kv_indices=object(),
            forward_metadata=SimpleNamespace(kv_indices=None, num_kv_splits=None),
            token_to_kv_pool=SimpleNamespace(
                get_kv_buffer=lambda _: (kcache, vcache),
                full_attention_layer_id_mapping={lid: i for i, lid in enumerate(dense_layers)},
            ),
        )

    def _run_mixed_decode_math(self, q_heads, kv_heads, dense_layers):
        """Test Full mixed_decode_fa3 with ordinary peer + private owner (native + direct + expanded)."""
        torch.manual_seed(42)
        P, D = 256, 256
        scale = D ** -0.5
        # Pool with 16 pages (page 0 is dummy, pages 1..15 are real)
        kcache = torch.randn((16 * P, kv_heads, D), dtype=torch.bfloat16)
        vcache = torch.randn((16 * P, kv_heads, D), dtype=torch.bfloat16)
        backend = self._make_backend(q_heads, kv_heads, dense_layers, kcache, vcache)
        layer = SimpleNamespace(layer_id=dense_layers[-1], scaling=scale)

        # Row 0: ordinary native peer using physical pages [2, 5] + 17 tokens on page 6 (len=529)
        peer_slots = torch.cat((
            torch.arange(2 * P, 3 * P),
            torch.arange(5 * P, 6 * P),
            torch.arange(6 * P, 6 * P + 17),
        ))
        # Row 1: private owner with:
        #   - native head: page 1 (256 tokens)
        #   - direct native view block: pages [3, 4] (512 tokens)
        #   - Host-expanded Q4 blocks: 2 rolling chunks of [2 pages, 1 page] (768 tokens total)
        #   - native tail: page 7 + 33 tokens on page 8 (289 tokens)
        priv_native_slots = torch.cat((
            torch.arange(1 * P, 2 * P),
            torch.arange(7 * P, 8 * P),
            torch.arange(8 * P, 8 * P + 33),
        ))
        direct_slots = torch.cat((torch.arange(3 * P, 4 * P), torch.arange(4 * P, 5 * P)))
        exp_k1 = torch.randn((2, P, kv_heads, D), dtype=torch.bfloat16)
        exp_v1 = torch.randn((2, P, kv_heads, D), dtype=torch.bfloat16)
        exp_k2 = torch.randn((1, P, kv_heads, D), dtype=torch.bfloat16)
        exp_v2 = torch.randn((1, P, kv_heads, D), dtype=torch.bfloat16)

        arena = FakeOwnerArena(q_heads, D)
        priv_obj = {
            "id": "priv-0",
            "layers": list(dense_layers),
            "arena_owner": arena,
            "shape": SimpleNamespace(head=P, missing=5 * P, missing_pages=5, endpoint=6 * P),
            "strict_multi_steps": {"decode": 1},
        }

        class FakeArenaPipe:
            def __init__(self, obj, compute, reads, **kwargs):
                pass

            @contextmanager
            def attention_blocks(self, layer_idx, dtype, *, direct=False, page_plan=False):
                assert page_plan is False
                yield [
                    (2, None, direct_slots, None),
                    (2, (exp_k1, exp_v1), None, None),
                    (1, (exp_k2, exp_v2), None, None),
                ]

        row0 = SimpleNamespace(slot=0, obj=None, indices=peer_slots, native_prefix_pages=0, borrowed=None)
        row1 = SimpleNamespace(slot=1, obj=priv_obj, indices=priv_native_slots, native_prefix_pages=0, borrowed=None)
        plan = SimpleNamespace(
            rows=(row0, row1),
            local_slots=torch.arange(32 * P, dtype=torch.int32),
            block_offsets={1: None, 2: None},
            step_reads=(),
            history_range=None,
        )

        q = torch.randn((2, q_heads, D), dtype=torch.bfloat16)
        out = torch.empty_like(q)
        workspace = (
            torch.zeros((8, q_heads, D), dtype=torch.float32),
            torch.zeros((8, q_heads), dtype=torch.float32),
            torch.zeros((2, 1024), dtype=torch.int64),
        )
        recorded = []
        trace = Mock()

        with (patch.object(fa3, "_kernel", return_value=cpu_sdpa_fa3),
              patch.object(fa3, "_merge_state", return_value=cpu_merge_state),
              patch.object(fa3, "_event", trace)):
            shared, separate = fa3.mixed_decode(
                backend, layer, plan, q, out, kcache, vcache, workspace, None, [0, 0, 0, 0], 1,
                arena_pipe_cls=FakeArenaPipe,
                query_scratch_fn=lambda owner, cnt: owner.get_scratch(cnt),
                consume_shared_fn=None,
                shared_blocks_fn=lambda _: (),
                history_range_usable_fn=lambda *_: False,
                record_fn=lambda *a: recorded.append(a),
                step_read_cls=type("StepRead", (), {}),
            )

        self.assertEqual((shared, separate), (0, 1))
        self.assertEqual(len(recorded), 1)
        trace.assert_called_once()
        self.assertEqual(trace.call_args.args[0], "backend_study_fa3_private_decode_enqueued")

        # Verify Row 0 (ordinary peer) matches exact monolithic attention
        ref0 = exact_monolithic_attention(q[0:1], kcache[peer_slots], vcache[peer_slots], scale, causal=False)
        self.assertLess((out[0:1].float() - ref0).abs().max().item(), 2e-2)

        # Verify Row 1 (private owner across native + direct + 2 expanded chunks) matches exact monolithic attention
        full_k1 = torch.cat((
            kcache[priv_native_slots],
            kcache[direct_slots],
            exp_k1.view(-1, kv_heads, D),
            exp_k2.view(-1, kv_heads, D),
        ), dim=0)
        full_v1 = torch.cat((
            vcache[priv_native_slots],
            vcache[direct_slots],
            exp_v1.view(-1, kv_heads, D),
            exp_v2.view(-1, kv_heads, D),
        ), dim=0)
        ref1 = exact_monolithic_attention(q[1:2], full_k1, full_v1, scale, causal=False)
        max_err = (out[1:2].float() - ref1).abs().max().item()
        rel_err = ((out[1:2].float() - ref1).norm() / ref1.norm().clamp_min(1e-6)).item()
        self.assertLess(max_err, 2e-2)
        self.assertLess(rel_err, 1e-2)

    def test_mixed_decode_exact_math_tp2_27b_and_tp8_122b(self):
        # H200 TP2 Qwen3.8-27B geometry
        self._run_mixed_decode_math(12, 2, tuple(range(3, 64, 4)))
        # H20 TP8 Qwen3.5-122B-A10B geometry
        self._run_mixed_decode_math(4, 1, tuple(range(3, 48, 4)))

    def test_mixed_extend_exact_causal_and_noncausal_history_math(self):
        """Test Full mixed_extend_fa3: ordinary peer (causal) + private owner (native causal + history non-causal)."""
        torch.manual_seed(123)
        P, D, QH, H = 256, 256, 4, 1  # H20 TP8 122B geometry
        dense_layers = tuple(range(3, 48, 4))
        scale = D ** -0.5

        kcache = torch.randn((16 * P, H, D), dtype=torch.bfloat16)
        vcache = torch.randn((16 * P, H, D), dtype=torch.bfloat16)
        backend = self._make_backend(QH, H, dense_layers, kcache, vcache)
        layer = SimpleNamespace(layer_id=dense_layers[-1], scaling=scale)

        # Row 0: ordinary peer, prefix = page 2 (256), new = 5 tokens at page 3[0:5]
        peer_prefix = torch.arange(2 * P, 3 * P)
        peer_new = torch.arange(3 * P, 3 * P + 5)

        # Row 1: private owner, native head = page 1 (256), native tail prefix = page 4[0:10],
        #        new suffix = page 4[10:17] (7 new tokens), compressed history = 2 pages (512 tokens)
        priv_prefix = torch.cat((torch.arange(1 * P, 2 * P), torch.arange(4 * P, 4 * P + 10)))
        priv_new = torch.arange(4 * P + 10, 4 * P + 17)
        hist_k = torch.randn((2, P, H, D), dtype=torch.bfloat16)
        hist_v = torch.randn((2, P, H, D), dtype=torch.bfloat16)

        out_cache_loc = torch.cat((peer_new, priv_new))
        batch = SimpleNamespace(out_cache_loc=out_cache_loc)
        arena = FakeOwnerArena(QH, D)
        priv_obj = {
            "id": "priv-ext",
            "layers": list(dense_layers),
            "arena_owner": arena,
        }

        class FakeExtendPipe:
            def __init__(self, obj, compute, reads):
                pass

            @contextmanager
            def blocks(self, layer_idx):
                yield [(2, (hist_k, hist_v))]

        row0 = SimpleNamespace(slot=0, obj=None, low=0, high=5, indices=peer_prefix)
        row1 = SimpleNamespace(slot=1, obj=priv_obj, low=5, high=12, indices=priv_prefix)
        plan = SimpleNamespace(rows=(row0, row1), block_offsets={2: None})

        q = torch.randn((12, QH, D), dtype=torch.bfloat16)
        out = torch.empty_like(q)

        with (patch.object(fa3, "_kernel", return_value=cpu_sdpa_fa3),
              patch.object(fa3, "_merge_state", return_value=cpu_merge_state),
              patch.object(fa3, "_event")):
            ok = fa3.mixed_extend(
                backend, layer, plan, batch, q, out, kcache, vcache, None, [0, 0, 0, 0],
                arena_pipe_cls=FakeExtendPipe,
                query_scratch_fn=lambda owner, cnt: owner.get_scratch(cnt),
            )
        self.assertTrue(ok)

        # Ground truth Row 0: [peer_prefix, peer_new] with causal=True
        ref0 = exact_monolithic_attention(
            q[0:5],
            kcache[torch.cat((peer_prefix, peer_new))],
            vcache[torch.cat((peer_prefix, peer_new))],
            scale,
            causal=True,
        )
        self.assertLess((out[0:5].float() - ref0).abs().max().item(), 2e-2)

        # Ground truth Row 1: ALL history precedes ALL queries, so ordering [history, priv_prefix, priv_new]
        # with bottom-right causal=True matches mathematically!
        full_k1 = torch.cat((hist_k.view(-1, H, D), kcache[priv_prefix], kcache[priv_new]), dim=0)
        full_v1 = torch.cat((hist_v.view(-1, H, D), vcache[priv_prefix], vcache[priv_new]), dim=0)
        ref1 = exact_monolithic_attention(q[5:12], full_k1, full_v1, scale, causal=True)
        self.assertLess((out[5:12].float() - ref1).abs().max().item(), 2e-2)

    def test_ordinary_batch_runs_fa3_even_when_unrelated_private_active(self):
        """Regression test: resident.ACTIVE having slot 9 must NOT block ordinary batch [0, 1] from FA3."""
        P, D, QH, H = 256, 256, 4, 1
        dense_layers = tuple(range(3, 48, 4))
        kcache = torch.randn((8 * P, H, D), dtype=torch.bfloat16)
        vcache = torch.randn((8 * P, H, D), dtype=torch.bfloat16)
        backend = self._make_backend(QH, H, dense_layers, kcache, vcache)
        backend.max_context_len = 512
        backend.req_to_token = torch.stack((
            torch.arange(1 * P, 3 * P),
            torch.arange(3 * P, 5 * P),
        ))
        backend.forward_metadata = SimpleNamespace(
            kv_indices=backend.cuda_graph_kv_indices,
            qo_indptr=torch.tensor([0, 2, 3], dtype=torch.int32),
        )
        layer = SimpleNamespace(
            tp_q_head_num=QH, tp_k_head_num=H, tp_v_head_num=H,
            qk_head_dim=D, v_head_dim=D, k_scale=None, v_scale=None,
            attn_type=DECODER, is_cross_attention=False, sliding_window_size=-1,
            logit_cap=0, xai_temperature_len=-1, layer_id=3, scaling=D ** -0.5,
        )
        fake_resident = SimpleNamespace(ACTIVE={9: {"id": "unrelated-private"}}, write=Mock())
        fake_missing = SimpleNamespace(
            CAPTURE_MISSING=ContextVar("cap", default=False),
            REPLAY_MISSING=ContextVar("rep", default=None),
        )
        q = torch.randn((2, QH * D), dtype=torch.bfloat16)
        kv = torch.randn((2, H, D), dtype=torch.bfloat16)
        out = torch.empty_like(q)
        decode_batch = SimpleNamespace(
            batch_size=2, spec_info=None,
            forward_mode=SimpleNamespace(name="DECODE", is_decode=lambda: True),
            req_pool_indices=torch.tensor([0, 1]),
            req_pool_indices_cpu=torch.tensor([0, 1]),
            seq_lens=torch.tensor([257, 10]),
            rids=["ord-a", "ord-b"],
        )
        with (patch.dict(sys.modules, {"resident": fake_resident, "missing_decode_graph": fake_missing}),
              patch.object(fa3, "_fill_metadata", return_value=cpu_fill),
              patch.object(fa3, "_kernel", return_value=cpu_sdpa_fa3),
              patch.object(torch.cuda, "is_current_stream_capturing", return_value=False)):
            fa3.init_decode(backend, 4, "both")
            fa3.update_decode(backend, decode_batch)
            res = fa3.decode(backend, decode_batch, layer, q, kv, kv, out, DECODER)
            self.assertIs(res, out)

            # Prefill ordinary batch while slot 9 is in resident.ACTIVE
            ext_batch = SimpleNamespace(
                batch_size=2, spec_info=None,
                forward_mode=SimpleNamespace(name="EXTEND", is_decode=lambda: False),
                req_pool_indices=torch.tensor([0, 1]),
                req_pool_indices_cpu=torch.tensor([0, 1]),
                seq_lens=torch.tensor([258, 11]),
                rids=["ord-a", "ord-b"],
                extend_seq_lens_cpu=[2, 1],
                extend_prefix_lens_cpu=[256, 10],
            )
            q_ext = torch.randn((3, QH * D), dtype=torch.bfloat16)
            kv_ext = torch.randn((3, H, D), dtype=torch.bfloat16)
            out_ext = torch.empty_like(q_ext)
            res_ext = fa3.prefill(backend, ext_batch, layer, q_ext, kv_ext, kv_ext, out_ext, DECODER, True)
            self.assertIs(res_ext, out_ext)

    def test_mixed_decode_batched_shared_multi_owner_exact_math(self):
        """Verify batched FA3 attend_partial_rows for 2 private owners sharing a Host Q4 block + 1 peer."""
        torch.manual_seed(99)
        P, D, QH, H = 256, 256, 4, 1
        dense_layers = tuple(range(3, 48, 4))
        scale = D ** -0.5
        kcache = torch.randn((16 * P, H, D), dtype=torch.bfloat16)
        vcache = torch.randn((16 * P, H, D), dtype=torch.bfloat16)
        backend = self._make_backend(QH, H, dense_layers, kcache, vcache)
        layer = SimpleNamespace(layer_id=dense_layers[-1], scaling=scale)

        peer_slots = torch.arange(2 * P, 3 * P + 13)
        priv0_native = torch.cat((torch.arange(1 * P, 2 * P), torch.arange(5 * P, 5 * P + 21)))
        priv1_native = torch.cat((torch.arange(1 * P, 2 * P), torch.arange(6 * P, 6 * P + 19)))
        shared_k = torch.randn((2, P, H, D), dtype=torch.bfloat16)
        shared_v = torch.randn((2, P, H, D), dtype=torch.bfloat16)

        arena0, arena1 = FakeOwnerArena(QH, D), FakeOwnerArena(QH, D)
        proof0, proof1 = SimpleNamespace(rid="p0"), SimpleNamespace(rid="p1")
        obj0 = {
            "id": "p0", "layers": list(dense_layers), "arena_owner": arena0,
            "shape": SimpleNamespace(head=P, missing=2 * P, missing_pages=2, endpoint=3 * P),
            "host_read_proof": proof0, "strict_multi_steps": {"decode": 1},
        }
        obj1 = {
            "id": "p1", "layers": list(dense_layers), "arena_owner": arena1,
            "shape": SimpleNamespace(head=P, missing=2 * P, missing_pages=2, endpoint=3 * P),
            "host_read_proof": proof1, "strict_multi_steps": {"decode": 1},
        }
        group = SimpleNamespace(owners=(proof0, proof1), begin=1, end=3, layers=list(dense_layers))

        class FakePipe:
            def __init__(self, *args, **kwargs):
                pass

        @contextmanager
        def fake_consume_shared(grp, live, *, attend_rows, **kwargs):
            def consumer(layer_idx, q_in, accum_in, lse_in):
                attend_rows(2, (shared_k, shared_v))
            yield consumer

        rows = (
            SimpleNamespace(slot=0, obj=None, indices=peer_slots, native_prefix_pages=0, borrowed=None),
            SimpleNamespace(slot=1, obj=obj0, indices=priv0_native, native_prefix_pages=0, borrowed=None),
            SimpleNamespace(slot=2, obj=obj1, indices=priv1_native, native_prefix_pages=0, borrowed=None),
        )
        plan = SimpleNamespace(
            rows=rows, local_slots=torch.arange(32 * P, dtype=torch.int32),
            block_offsets={2: None}, step_reads=(group,), history_range=None,
        )
        q = torch.randn((3, QH, D), dtype=torch.bfloat16)
        out = torch.empty_like(q)
        workspace = (
            torch.zeros((8, QH, D), dtype=torch.float32),
            torch.zeros((8, QH), dtype=torch.float32),
            torch.zeros((2, 1024), dtype=torch.int64),
        )
        with (patch.object(fa3, "_kernel", return_value=cpu_sdpa_fa3),
              patch.object(fa3, "_merge_state", return_value=cpu_merge_state),
              patch.object(fa3, "_event")):
            shared_cnt, sep_cnt = fa3.mixed_decode(
                backend, layer, plan, q, out, kcache, vcache, workspace, None, [0, 0, 0, 0], 1,
                arena_pipe_cls=FakePipe,
                query_scratch_fn=lambda owner, cnt: owner.get_scratch(cnt),
                consume_shared_fn=fake_consume_shared,
                shared_blocks_fn=lambda _: (),
                history_range_usable_fn=lambda *_: False,
                record_fn=lambda *_: None,
                step_read_cls=type("StepRead", (), {}),
            )
        self.assertEqual((shared_cnt, sep_cnt), (2, 0))
        ref_peer = exact_monolithic_attention(q[0:1], kcache[peer_slots], vcache[peer_slots], scale, causal=False)
        ref_p0 = exact_monolithic_attention(
            q[1:2],
            torch.cat((kcache[priv0_native], shared_k.view(-1, H, D))),
            torch.cat((vcache[priv0_native], shared_v.view(-1, H, D))),
            scale, causal=False,
        )
        ref_p1 = exact_monolithic_attention(
            q[2:3],
            torch.cat((kcache[priv1_native], shared_k.view(-1, H, D))),
            torch.cat((vcache[priv1_native], shared_v.view(-1, H, D))),
            scale, causal=False,
        )
        self.assertLess((out[0:1].float() - ref_peer).abs().max().item(), 2e-2)
        self.assertLess((out[1:2].float() - ref_p0).abs().max().item(), 2e-2)
        self.assertLess((out[2:3].float() - ref_p1).abs().max().item(), 2e-2)


class GDNSM90DynamicGeometryTest(unittest.TestCase):
    def _verify_gdn(self, k_heads, v_heads, slots_cap):
        slots = [slots_cap - 1, 1, -1, -1, 0]
        rows = len(slots)
        q = torch.zeros((rows, 1, k_heads, 128), dtype=torch.bfloat16)
        v = torch.zeros((rows, 1, v_heads, 128), dtype=torch.bfloat16)
        a = torch.zeros((rows, 1, v_heads), dtype=torch.bfloat16)
        pool = torch.empty((slots_cap, v_heads, 128, 128), dtype=torch.float32, device="meta")
        states = {0: 0, 1: 10, slots_cap - 1: 20}

        def kernel(**kwargs):
            self.assertIs(kwargs["initial_state"], pool)
            out = torch.zeros_like(v)
            for r, s in enumerate(kwargs["initial_state_indices"].tolist()):
                if s >= 0:
                    states[s] += r + 1
                    out[r].fill_(states[s])
            return out, pool

        res = gdn_decode.indexed_decode(
            kernel, q=q, k=q, v=v, a=a, b=a,
            A_log=torch.zeros(v_heads), dt_bias=torch.zeros(v_heads),
            pool=pool, slots=torch.tensor(slots, dtype=torch.int32),
        )
        self.assertEqual(states, {0: 0, 1: 12, slots_cap - 1: 21})
        self.assertEqual(res[:, 0, 0, 0].tolist(), [21, 12, 0, 0, 0])

    def test_sm90_gdn_decode_tp2_27b_and_tp8_122b(self):
        # H200 TP2 Qwen3.8-27B: 8 K heads, 24 V heads, 198 slots
        self._verify_gdn(8, 24, 198)
        # H20 TP8 Qwen3.5-122B-A10B: 2 K heads, 8 V heads, 198 slots
        self._verify_gdn(2, 8, 198)


class ControlPlaneFA3PatchTest(unittest.TestCase):
    def _load_patched_ceiling_guard(self):
        src = (REPO_ROOT / "runtime/arms/full/overlay/worker/launch-sources/ceiling_guard.py").read_text()
        patched = patch_worker.patch_full_ceiling_guard(src)
        ns = {}
        # Provide minimal rolling_capacity_cost & full_tp stubs for isolated unit execution
        fake_cost = types.ModuleType("rolling_capacity_cost")
        fake_cost._prices = None
        fake_cost.MIN_RELATIVE_SAVING = 0.15
        fake_tp = types.ModuleType("full_tp")
        fake_tp.request = lambda req: req.rid
        fake_tp.unanimous = lambda _tag, _scope, val: bool(val)
        old_cost = sys.modules.get("rolling_capacity_cost")
        old_tp = sys.modules.get("full_tp")
        sys.modules["rolling_capacity_cost"] = fake_cost
        sys.modules["full_tp"] = fake_tp
        try:
            exec(compile(patched, "ceiling_guard_patched.py", "exec"), ns)
        finally:
            if old_cost is None:
                sys.modules.pop("rolling_capacity_cost", None)
            else:
                sys.modules["rolling_capacity_cost"] = old_cost
            if old_tp is None:
                sys.modules.pop("full_tp", None)
            else:
                sys.modules["full_tp"] = old_tp
        return ns

    def test_allow_rolling_shape_blocks_oversized_unless_exceeds_pool(self):
        ns = self._load_patched_ceiling_guard()
        old_cap = os.environ.get("OSDI_SLAB_ROLLING_MAX_TOKENS")
        old_tp = sys.modules.get("full_tp")
        fake_tp = types.ModuleType("full_tp")
        fake_tp.request = lambda req: req.rid
        fake_tp.unanimous = lambda _tag, _scope, val: bool(val)
        sys.modules["full_tp"] = fake_tp
        os.environ["OSDI_SLAB_ROLLING_MAX_TOKENS"] = "32768"
        try:
            # Native-fittable request o128 (235k <= 393k) must NEVER enter oversized PCIe streaming,
            # even when running_batch and can_run_list are both empty (e.g. during transient write_ack release).
            req_fits = types.SimpleNamespace(
                rid="req-o128",
                origin_input_ids=[0] * 234880,
                output_ids=[],
                sampling_params=types.SimpleNamespace(max_new_tokens=661),
            )
            shape = types.SimpleNamespace(head=0, missing=233472)
            emitted = []
            emit = lambda name, **kw: emitted.append((name, kw))
            allocator = types.SimpleNamespace(size=393216)
            adder_empty = types.SimpleNamespace(
                running_batch=types.SimpleNamespace(is_empty=lambda: True),
                can_run_list=[],
                token_to_kv_pool_allocator=allocator,
            )
            self.assertFalse(ns["allow_rolling_shape"](adder_empty, req_fits, shape, emit))
            self.assertEqual(emitted[-1][1]["reason"], "exceeds_gpu_slab_rolling_cap")
            # Request physically exceeding the entire native pool (420k > 393k):
            req_huge = types.SimpleNamespace(
                rid="req-huge",
                origin_input_ids=[0] * 420000,
                output_ids=[],
                sampling_params=types.SimpleNamespace(max_new_tokens=512),
            )
            adder_busy = types.SimpleNamespace(
                running_batch=types.SimpleNamespace(is_empty=lambda: True),
                can_run_list=[object()],
                token_to_kv_pool_allocator=allocator,
            )
            self.assertFalse(ns["allow_rolling_shape"](adder_busy, req_huge, shape, emit))
            self.assertTrue(ns["allow_rolling_shape"](adder_empty, req_huge, shape, emit))
        finally:
            if old_tp is None:
                sys.modules.pop("full_tp", None)
            else:
                sys.modules["full_tp"] = old_tp
            if old_cap is None:
                os.environ.pop("OSDI_SLAB_ROLLING_MAX_TOKENS", None)
            else:
                os.environ["OSDI_SLAB_ROLLING_MAX_TOKENS"] = old_cap

    def test_head_shadow_steps_easy_backfilling(self):
        ns = self._load_patched_ceiling_guard()
        allocator = types.SimpleNamespace(size=393216)
        # Regression test: real SGLang Req has NO .kv attribute; o009-i13 (166,208 + 5,500 out)
        # physically blocks o031 (221,824 + 1,125 max_new) -> must return remaining steps > 0!
        head_o031 = types.SimpleNamespace(
            origin_input_ids=[0] * 221824,
            output_ids=[],
            sampling_params=types.SimpleNamespace(max_new_tokens=1125),
        )
        long_peer_no_kv = types.SimpleNamespace(
            finished=lambda: False,
            origin_input_ids=[0] * 166208,
            sampling_params=types.SimpleNamespace(max_new_tokens=13753),
            output_ids=[0] * 5500,
        )
        short_peer = types.SimpleNamespace(
            finished=lambda: False,
            origin_input_ids=[0] * 104000,
            sampling_params=types.SimpleNamespace(max_new_tokens=500),
            output_ids=[0] * 100,
        )
        rb_blocked = types.SimpleNamespace(is_empty=lambda: False, reqs=[long_peer_no_kv, short_peer])
        self.assertEqual(ns["head_shadow_steps"](head_o031, rb_blocked, allocator, 0.2), 8253)
        # Once only short_peer (104k) remains, 393k - 104k = 289k >= 222k -> shadow is 0 (no bypass past deadline!)
        rb_fits = types.SimpleNamespace(is_empty=lambda: False, reqs=[short_peer])
        self.assertEqual(ns["head_shadow_steps"](head_o031, rb_fits, allocator, 0.7), 0)
        # GPU-verified default FA3 horizons
        self.assertEqual(ns["BACKFILL_NS"], 16_000_000_000)
        self.assertEqual(ns["HOLD_S"], 15.0)


class RepoPatchAnchorTest(unittest.TestCase):
    def test_all_patch_anchors_match_and_compile_against_omnikvs_repo(self):
        results = patch_worker.verify_repo(REPO_ROOT)
        self.assertEqual(len(results), 12)
        self.assertTrue(all(v == "ok" for v in results.values()))


if __name__ == "__main__":
    unittest.main()
