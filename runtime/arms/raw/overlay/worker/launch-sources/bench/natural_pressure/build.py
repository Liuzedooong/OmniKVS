#!/usr/bin/env python3
"""Freeze a CPU-tokenized, native-scheduler long-prefill pressure workload."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from placement_workload.workload import SCHEMA, PAGE_TOKENS, SOURCE_STAGES, canonical, lcp, token_sha, validate_dataset

SCENARIO = "natural_prefill_v1"
SENTINEL = "OSDI_BODY_SENTINEL_1e09c744"
FOLLOWUP = "Continue the same analysis. Identify the next concrete implementation step and explain it briefly."


def template_segments(tokenizer, continued=False):
    messages = [{"role": "user", "content": SENTINEL}]
    if continued:
        messages += [{"role": "assistant", "content": "I have reviewed the supplied context."},
                     {"role": "user", "content": FOLLOWUP}]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if not isinstance(rendered, str) or rendered.count(SENTINEL) != 1:
        raise ValueError("chat template did not preserve the unique body sentinel")
    before, after = rendered.split(SENTINEL)
    return (list(tokenizer.encode(before, add_special_tokens=False)),
            list(tokenizer.encode(after, add_special_tokens=False)))


def make_dataset(source, tokenizer, tokenizer_evidence, variant="original"):
    stages = {r["stage"]: r for r in source["items"]}
    source_ids = {}
    for stage in SOURCE_STAGES:
        row = stages[stage]
        if hashlib.sha256(canonical(row["payload"])).hexdigest() != row["payload_sha256"]:
            raise ValueError("captured source body hash mismatch: " + stage)
        messages = row["payload"]["messages"]
        if len(messages) != 1 or messages[0].get("role") != "user" or not isinstance(messages[0].get("content"), str):
            raise ValueError("expected one captured user prompt")
        source_ids[stage] = list(tokenizer.encode(messages[0]["content"], add_special_tokens=False))
        if not source_ids[stage]: raise ValueError("empty captured content")
    before, producer_after = template_segments(tokenizer)
    revisit_before, revisit_after = template_segments(tokenizer, True)
    if before != revisit_before:
        raise ValueError("chat template changes before the shared user content")
    requests, roots = [], []
    if variant == "original":
        resident_offsets = list(range(0, 96, 8))
        cold_offsets = [96, 100, 104, 108]
        resident_tokens, revisit_delay = 65536, 300
    elif variant == "interleaved":
        # 24K of raw KV is 1.5 GiB. The residual capture allowance can
        # retain several recurrent snapshots within one accepted backup.
        resident_offsets = [0, 3, 6, 9, 12, 15, 24, 28, 42, 46, 60, 64]
        cold_offsets = [20, 36, 52, 68]
        resident_tokens, revisit_delay = 24576, 200
    elif variant == "stream16":
        resident_offsets = []
        cold_offsets = [round(i * 2.7, 1) for i in range(56)]
        resident_tokens, revisit_delay = 16384, 124
    elif variant == "stream24":
        resident_offsets = []
        cold_offsets = [round(i * 3.1, 1) for i in range(44)]
        resident_tokens, revisit_delay = 24576, 72
    else:
        raise ValueError("unknown natural workload variant")
    cold_tokens = resident_tokens if variant in ("stream16", "stream24") else 98304
    schedule = [(t, resident_tokens, "resident_producer") for t in resident_offsets] + [
        (t, cold_tokens, "long_cold_producer") for t in cold_offsets]
    for index, (due, shared_target, cohort) in enumerate(schedule):
        # Keep the nominal 64K/96K complete prefix below the chat-template
        # divergence. These extra tokens are real captured body content.
        length = shared_target + 64
        root = "natural-prefill-%02d" % index
        marker = list(tokenizer.encode("[natural-prefill-root-%02d]\n\n" % index, add_special_tokens=False))
        body_length = length-len(before)-len(producer_after)
        remaining = body_length-len(marker)
        if remaining <= 0: raise ValueError("template and marker exceed token budget")
        # Rotate three real captured content streams, repeat only if necessary,
        # then crop the body. No padding tokens or artificial GPU work are used.
        ordered_stages = [SOURCE_STAGES[(index+j) % len(SOURCE_STAGES)] for j in range(len(SOURCE_STAGES))]
        stream = [token for stage in ordered_stages for token in source_ids[stage]]
        body = marker + (stream * ((remaining+len(stream)-1)//len(stream)))[:remaining]
        producer = before + body + producer_after
        revisit = before + body + revisit_after
        if len(producer) != length or len(revisit)+64 > 131072:
            raise ValueError("exact prompt length or context capacity failed")
        pair = []
        for turn, (role, offset, ids) in enumerate((("producer", due, producer), ("revisit", due+revisit_delay, revisit))):
            identity = {"root": root, "turn": turn, "scenario": SCENARIO}
            if variant != "original":
                identity["workload_variant"] = variant
            rid = "rev18-target-" + hashlib.sha256(canonical(identity)).hexdigest()[:32]
            payload = {"input_ids": ids, "sampling_params": {"temperature": 0, "max_new_tokens": 64, "ignore_eos": True},
                       "stream": True, "rid": rid}
            row = {"root": root, "turn": turn, "role": role, "cohort": cohort, "offset_s": offset,
                   "shared_prefix_target_tokens": shared_target,
                   "rid": rid, "depends_on": pair[0]["rid"] if turn else None,
                   "input_tokens": len(ids), "input_ids_sha256": token_sha(ids),
                   "payload_sha256": hashlib.sha256(canonical(payload)).hexdigest(), "payload": payload,
                   "source_stages": ordered_stages,
                   "source_payload_sha256": [stages[s]["payload_sha256"] for s in ordered_stages]}
            pair.append(row); requests.append(row)
        prefix = lcp(producer, revisit)
        if prefix//PAGE_TOKENS*PAGE_TOKENS < shared_target:
            raise ValueError("template divergence truncated the intended shared complete prefix")
        roots.append({"root": root, "cohort": cohort, "producer_rid": pair[0]["rid"], "revisit_rid": pair[1]["rid"],
                      "shared_prefix_target_tokens": shared_target,
                      "producer_tokens": len(producer), "revisit_tokens": len(revisit),
                      "exact_input_lcp_tokens": prefix, "input_lcp_complete_page_upper_tokens": prefix//PAGE_TOKENS*PAGE_TOKENS,
                      "hybrid_endpoint_note": "Token-prefix upper bound only; actual complete KV/recurrent/conv endpoint and adoption require runtime evidence."})
    requests.sort(key=lambda r: (r["offset_s"], r["turn"], r["root"]))
    for index, row in enumerate(requests): row["dispatch_index"] = index
    producers = [r for r in requests if r["role"] == "producer"]
    cross = max(lcp(a["payload"]["input_ids"], b["payload"]["input_ids"])
                for i, a in enumerate(producers) for b in producers[i+1:])
    if cross >= PAGE_TOKENS: raise ValueError("cold roots unexpectedly share a complete page")
    pressure_start = {"stream16": 70, "stream24": 46}.get(variant, cold_offsets[0])
    data = {"schema": SCHEMA, "scenario": SCENARIO, "endpoint": "/generate", "requests": requests, "roots": roots,
            "measurement_seconds": 420, "grace_seconds": 90, "inflight_cap": 64,
            "dependency_policy": "wait_success", "revisit_think_s": 2, "finish_when_terminal": True,
            "tokenizer": tokenizer_evidence, "source_bytes_sha256": hashlib.sha256(canonical(source)).hexdigest(),
            "unique_producer_input_tokens": sum(r["input_tokens"] for r in producers),
            "maximum_cross_root_lcp_tokens": cross,
            "reference_nominal_kv_tokens": {"gpu": 393216, "host": 595712},
            "scope": "Controlled agent-style arrivals and synthetic continuation, not a natural AgentX arrival trace or quality evidence. Real captured prompt tokens are concatenated/cropped inside rendered chat-template boundaries; exact saved IDs are the wire input. Producer arrivals are fixed; revisit arrivals depend on actual producer success. No server scheduling/eviction intervention.",
            "construction": {"method": "separately tokenized rendered template prefix + root marker and captured content token body + rendered template suffix",
                             "token_boundary_note": "Exact native input_ids define this workload; retokenizing concatenated decoded text is not assumed identical.",
                             "producer_template_prefix_tokens": len(before), "producer_template_suffix_tokens": len(producer_after),
                             "producer_template_prefix_sha256": token_sha(before), "producer_template_suffix_sha256": token_sha(producer_after),
                             "revisit_template_suffix_sha256": token_sha(revisit_after),
                             "producer_count": len(roots), "revisit_count": len(roots), "output_tokens_per_request": 64,
                             "resident_shared_prefix_target_tokens": resident_tokens, "long_cold_shared_prefix_target_tokens": cold_tokens,
                             "resident_input_tokens": resident_tokens+64, "long_cold_input_tokens": cold_tokens+64,
                             "extra_captured_body_tokens": 64,
                             "extra_body_reason": "Keep nominal 64K/96K complete shared blocks before producer/revisit chat-template divergence; actual LCP and page upper bound are checked for every root. No padding.",
                             "planned_revisit_delay_s": revisit_delay},
            "phase_schedule": [{"label": "continuous_resident_arrivals", "start_s": 0, "end_s": pressure_start},
                               {"label": "long_cold_arrivals_and_native_drain", "start_s": pressure_start, "end_s": revisit_delay},
                               {"label": "dependent_revisits", "start_s": revisit_delay, "end_s": 420}],
            "opportunity_note": "Offered tokens exceeding a reference capacity do not prove eviction, encoding overlap or SSD restore. Keep native write_through, allocator and eviction; do not gate arrivals on GPU/cache state."}
    return validate_dataset(data)


def delay_cold_arrivals(data):
    """Keep the token IDs and revisit schedule while shifting the cold burst."""
    cold_offsets = dict(zip((r["root"] for r in data["roots"]
                             if r["cohort"] == "long_cold_producer"), (96, 104, 112, 120)))
    for row in data["requests"]:
        if row["role"] == "producer" and row["root"] in cold_offsets:
            row["offset_s"] = cold_offsets[row["root"]]
    data["requests"].sort(key=lambda r: (r["offset_s"], r["turn"], r["root"]))
    for index, row in enumerate(data["requests"]):
        row["dispatch_index"] = index
    data["phase_schedule"][0]["end_s"] = min(cold_offsets.values())
    data["phase_schedule"][1]["start_s"] = min(cold_offsets.values())
    data["construction"]["timing_variant"] = "frozen cold producer arrivals at 96/104/112/120s"
    data["construction"]["planned_revisit_delay_s"] = None
    data["construction"]["planned_revisit_rule"] = "same absolute planned offsets as interleaved; parent success still gates dispatch"
    return validate_dataset(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--variant", choices=("original", "interleaved", "delayed_cold", "stream16", "stream24"), default="original")
    a = p.parse_args()
    version = {"original": 1, "interleaved": 2, "delayed_cold": 3, "stream16": 4, "stream24": 5}[a.variant]
    default_name = f"natural-prefill-v{version}.json"
    output = a.output or a.root/"bench/workloads"/default_name
    manifest = a.manifest or output.with_name(output.stem+"-manifest.json")
    if output.exists() or manifest.exists(): raise ValueError("dataset/manifest already exists; select a new version path")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(a.model), local_files_only=True, trust_remote_code=False)
    evidence = {"class": type(tokenizer).__name__, "transformers": importlib.metadata.version("transformers"),
                "tokenizers": importlib.metadata.version("tokenizers"), "add_generation_prompt": True,
                "files": {name: hashlib.sha256((a.model/name).read_bytes()).hexdigest()
                          for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json")
                          if (a.model/name).is_file()}}
    source_path = a.root/"bench/workloads/short-inputs.json"
    variant = "interleaved" if a.variant == "delayed_cold" else a.variant
    data = make_dataset(json.loads(source_path.read_text()), tokenizer, evidence, variant)
    if a.variant == "delayed_cold":
        data = delay_cold_arrivals(data)
    data["captured_source_file_sha256"] = hashlib.sha256(source_path.read_bytes()).hexdigest()
    raw = canonical(data)+b"\n"
    summary = {k: v for k, v in data.items() if k != "requests"}
    summary["requests"] = [{k: v for k, v in r.items() if k != "payload"} for r in data["requests"]]
    summary.update(dataset_sha256=hashlib.sha256(raw).hexdigest(), dataset_bytes=len(raw))
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f: f.write(raw)
    with manifest.open("x") as f: f.write(json.dumps(summary, indent=2)+"\n")
    print(json.dumps({"dataset": str(output), "manifest": str(manifest), "sha256": summary["dataset_sha256"],
                      "bytes": len(raw), "requests": len(data["requests"]),
                      "producer_tokens": data["unique_producer_input_tokens"], "maximum_cross_root_lcp_tokens": data["maximum_cross_root_lcp_tokens"]}))


if __name__ == "__main__": main()
