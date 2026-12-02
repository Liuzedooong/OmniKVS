"""Matched HICHQ4 payload, native output checks, and end-to-end Q=1 GPU intervals."""
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys

import torch
import triton

import kernels
from probe import (
    Consumer, Prefix, FRAME, FULL, FLUSH_BYTES, HEAD_DIM, HISTORY, INSIDE_LAYER,
    KV_HEADS, LAYER, NATIVE_PAGES, PAGE, PAGES, PREFIX, Q_HEADS, SEED, TAIL,
    capture, gpu_tensor, sha, timed, validate_native_operators,
)
from natural_pressure import hq_service as hq
from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache

CONFIGS = ((32, 256), (32, 512), (64, 1024))
GQA = Q_HEADS // KV_HEADS
TAIL_CHUNK = 512
ARM_NAMES = ("triton_temp", "triton_keep", "fa3_temp", "fa3_keep", "hq4_fused")


def hadamard():
    h = torch.ones((1, 1), dtype=torch.float32, device="cuda")
    for _ in range(int(math.log2(HEAD_DIM))):
        first = torch.cat((h, h), dim=1)
        second = torch.cat((h, -h), dim=1)
        h = torch.cat((first, second), dim=0)
    return h * (HEAD_DIM ** -0.5)


class Direct:
    def __init__(self, prefix, test, matrix, config):
        self.prefix = prefix
        self.test = test
        self.matrix = matrix
        self.tile, self.chunk = config
        self.c_splits = triton.cdiv(PREFIX, self.chunk)
        self.t_splits = triton.cdiv(TAIL + 1, TAIL_CHUNK)
        self.splits = self.c_splits + self.t_splits
        # HICHQ4 is already in list order. This table keeps logical slot lookups
        # explicit and does not reorder or duplicate the sealed source tensors.
        self.frames = torch.arange(PAGES, dtype=torch.int32, device="cuda")
        self.tail = test.targets["persistent"][:, PAGES:NATIVE_PAGES].clone().contiguous()
        self.part = gpu_tensor((Q_HEADS, self.splits, HEAD_DIM), torch.float32)
        self.lse = gpu_tensor((Q_HEADS, self.splits), torch.float32)
        self.q_h = gpu_tensor((Q_HEADS, HEAD_DIM), torch.float32)
        self.pre_h = torch.empty_like(self.q_h)
        self.pre = torch.empty_like(self.q_h)
        self.suf = torch.empty_like(self.q_h)
        self.combined = torch.empty_like(self.q_h)
        self.out = torch.empty_like(test.out)

    def run(self, call):
        query = self.test.q[call].view(Q_HEADS, HEAD_DIM)
        self.tail.view(2, -1, KV_HEADS, HEAD_DIM)[:, TAIL:TAIL + 1].copy_(self.test.append[call])
        torch.mm(query.float(), self.matrix, out=self.q_h)
        kernels.stage1[(KV_HEADS, self.c_splits)](
            self.q_h, *self.prefix.frames, self.frames, self.part, self.lse,
            HEAD_DIM, GQA, KV_HEADS, 16, self.tile, self.chunk, PREFIX,
            FRAME, 4096 + FULL // 2, INSIDE_LAYER * LAYER // HEAD_DIM, PAGE,
            self.splits, 0, True, num_warps=4,
        )
        kernels.stage1[(KV_HEADS, self.t_splits)](
            query, *self.tail.unbind(), self.frames, self.part, self.lse,
            HEAD_DIM, GQA, KV_HEADS, 16, 32, TAIL_CHUNK, TAIL + 1,
            0, 0, 0, PAGE, self.splits, self.c_splits, False, num_warps=4,
        )
        kernels.merge[(Q_HEADS,)](
            self.part, self.lse, self.pre_h, self.suf, HEAD_DIM,
            self.splits, self.c_splits, triton.next_power_of_2(self.splits),
            num_warps=8,
        )
        torch.mm(self.pre_h, self.matrix, out=self.pre)
        torch.add(self.pre, self.suf, out=self.combined)
        self.out.copy_(self.combined.view_as(self.out))

    def bytes(self):
        names = ("part", "lse", "q_h", "pre_h", "pre", "suf", "combined", "out", "frames", "matrix")
        return {
            "direct_aux_bytes": {name: getattr(self, name).nbytes for name in names},
            "direct_tail_capacity_bytes": self.tail.nbytes,
            "direct_prefix_materialized_bytes": 0,
        }


def native(test, backend, materialize, call):
    target = test.targets["temporary" if materialize else "persistent"]
    if backend == "triton":
        test.forward(target, call, materialize)
        return
    if materialize:
        test.prefix.restore_one(target)
    target.view(2, -1, KV_HEADS, HEAD_DIM)[:, HISTORY:HISTORY + 1].copy_(test.append[call])
    flash_attn_with_kvcache(
        test.q[call], *target.unbind(), cache_seqlens=test.length, page_table=test.page_table,
        causal=True, out=test.out, ver=3,
    )


def full_precision_prefix(prefix):
    originals = []
    for side in prefix.frames:
        out = gpu_tensor((PAGES, LAYER), torch.float32)
        hq.decode_range(side, out, FULL, INSIDE_LAYER * LAYER, LAYER)
        originals.append(out.view(PREFIX, KV_HEADS, HEAD_DIM))
    return originals


def reference_output(test, originals, call, rounded):
    # Independent untiled attention with logical (chronological) K/V.
    tail = test.targets["persistent"][:, PAGES:NATIVE_PAGES].reshape(2, -1, KV_HEADS, HEAD_DIM)
    q = test.q[call].view(KV_HEADS, GQA, HEAD_DIM).float()
    unflattened = [
        torch.cat((raw.bfloat16().float() if rounded else raw,
                   tail[side, :TAIL].float(), test.append[call][side].float()), dim=0)
        .transpose(0, 1).contiguous()
        for side, raw in enumerate(originals)
    ]
    k, v = unflattened
    scores = torch.bmm(q, k.transpose(1, 2)) * (HEAD_DIM ** -0.5)
    return torch.bmm(scores.softmax(-1), v).view_as(test.out)


def delta(candidate, ref):
    a, b = candidate.float(), ref.float()
    difference = a - b
    return {
        "relative_l2": (difference.norm() / b.norm()).item(),
        "normalized_linf": (difference.abs().max() / b.abs().max()).item(),
        "max_absolute": difference.abs().max().item(),
    }


def verify(direct, test, stream):
    ref_originals = full_precision_prefix(test.prefix)
    rows = []
    for call in range(len(test.q)):
        native(test, "triton", call == 0, call)
        ref_triton = test.out.clone()
        if call == 0:
            test.prefix.restore_one(test.targets["persistent"])
        native(test, "fa3", False, call)
        ref_fa3 = test.out.clone()
        direct.tail.view(2, -1, KV_HEADS, HEAD_DIM)[:, TAIL:TAIL + 1].fill_(float("nan"))
        direct.out.fill_(float("nan"))
        torch.cuda.synchronize()
        graph = capture(lambda: direct.run(call), stream)
        # Capture does not run through the body on replay until the graph is launched.
        direct.tail.view(2, -1, KV_HEADS, HEAD_DIM)[:, TAIL:TAIL + 1].fill_(float("nan"))
        direct.out.fill_(float("nan"))
        torch.cuda.synchronize()
        assert timed((graph,), stream)[0] > 0
        actual = direct.out.clone()
        assert torch.isfinite(actual).all().item()
        written = direct.tail.view(2, -1, KV_HEADS, HEAD_DIM)[:, TAIL:TAIL + 1]
        assert torch.equal(written, test.append[call])
        unrounded = reference_output(test, ref_originals, call, False)
        rounded = reference_output(test, ref_originals, call, True)
        details = {
            "direct_vs_native_triton": delta(actual, ref_triton),
            "direct_vs_native_fa3": delta(actual, ref_fa3),
            "direct_vs_unrounded_fp32_oracle": delta(actual, unrounded),
            "direct_vs_materialized_fp32_oracle": delta(actual, rounded),
            "native_triton_vs_materialized_fp32_oracle": delta(ref_triton, rounded),
            "native_fa3_vs_materialized_fp32_oracle": delta(ref_fa3, rounded),
            "difference_due_to_bf16_materialization_at_oracle": delta(rounded, unrounded),
            "direct_output_sha256": hashlib.sha256(actual.cpu().view(torch.int16).numpy().tobytes()).hexdigest(),
        }
        for name, value in details.items():
            if "oracle" in name or name.startswith("direct_vs_native"):
                assert value["relative_l2"] < .01 and value["normalized_linf"] < .01, (call, name, value)
        rows.append(details)
    return rows


def main():
    assert sys.executable == "/work/env/sglang/bin/python"
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (9, 0)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    validate_native_operators()
    torch.manual_seed(SEED)
    print("PREFLIGHT PASS", torch.__version__, triton.__version__, flush=True)
    prefix = Prefix()
    test = Consumer(prefix, "decode")
    assert prefix.source["crc_vector_sha256"] == "6c690d6c0b3768ab072a6de34cc452e947f221649bc317d50753047d5b3abe42"
    print("SOURCE LOCK PASS", flush=True)
    matrix = hadamard()
    drain = gpu_tensor((FLUSH_BYTES,), torch.uint8)
    stream = torch.cuda.Stream()

    def flush():
        with torch.cuda.stream(stream):
            drain.fill_(93)
        stream.synchronize()

    tune = []
    runners = [Direct(prefix, test, matrix, cfg) for cfg in CONFIGS]
    torch.cuda.synchronize()
    for runner in runners:
        graph = capture(lambda: runner.run(0), stream)
        flush()
        timed((graph,), stream)
        samples = []
        for _ in range(5):
            flush()
            samples.extend(timed((graph,), stream))
        tune.append({
            "tile": runner.tile, "tokens_per_split": runner.chunk, "samples_ms": samples,
            "median_ms": statistics.median(samples),
        })
    winner = min(range(len(tune)), key=lambda i: tune[i]["median_ms"])
    direct = runners[winner]
    print("DIRECT CONFIG PASS", json.dumps(tune), flush=True)
    correctness = verify(direct, test, stream)
    print("CORRECTNESS PASS", flush=True)
    graphs = {}
    for name in ARM_NAMES:
        for call in range(1, len(test.q)):
            if name == "hq4_fused":
                run = lambda: direct.run(call)
            else:
                backend, policy = name.split("_")
                run = lambda: native(test, backend, policy == "temp", call)
            graphs[(name, call)] = capture(run, stream)

    rows = []
    for run in range(8):
        order = ARM_NAMES[run % len(ARM_NAMES):] + ARM_NAMES[:run % len(ARM_NAMES)]
        if run % 2:
            order = order[::-1]
        for name in order:
            for call in range(1, len(test.q)):
                flush()
                gpu_ms = timed((graphs[name, call],), stream)[0]
                assert gpu_ms > 0
                rows.append({"repeat": run, "arm": name, "call": call, "gpu_ms": gpu_ms})

    timings = {
        name: statistics.median(r["gpu_ms"] for r in rows if r["arm"] == name) for name in ARM_NAMES
    }
    return {
        "status": "PASS",
        "shape": {"q": 1, "prefix": PREFIX, "kv": HISTORY + 1,
                  "heads": [Q_HEADS, KV_HEADS, HEAD_DIM], "layer": INSIDE_LAYER},
        "gpu": torch.cuda.get_device_name(),
        "gpu_uuid": os.environ["PROBE_GPU_UUID"],
        "source": prefix.source,
        "sources_sha256": {Path(path).name: sha(path) for path in (
            __file__, kernels.__file__, sys.modules["probe"].__file__,
        )},
        "tuning_on_query_0": tune,
        "chosen_config_index": winner,
        "numerics": correctness,
        "gpu_rows_heldout_queries_1_2_3": rows,
        "medians_ms": timings,
        "bytes": {
            **direct.bytes(),
            "compressed_prefix_frames_hbm_bytes": sum(x.nbytes for x in prefix.frames),
            "one_layer_codec_payload_useful_bytes": 2 * PAGES * (LAYER // 2 + LAYER // 256 * 4),
            "per_arm_new_bf16_append_write_bytes": test.append[0].nbytes,
            "per_temporary_path_prefix_write_bytes": 2 * PREFIX * KV_HEADS * HEAD_DIM * 2,
            "native_keep_reference_first_materialization_in_temporary_interval": True,
            "explicit_timed_H2D_bytes": 0,
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
