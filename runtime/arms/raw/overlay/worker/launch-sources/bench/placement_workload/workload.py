"""Immutable token-ID placement workload. No server policy or CPU tuning."""
from __future__ import annotations
import copy
import hashlib
import json
import struct
from pathlib import Path

SCHEMA = "osdi_placement_workload_v1"
PAGE_TOKENS = 256
JOINT_ENDPOINT_SCENARIO = "joint_endpoints_v1"
DEPENDENCY_SCENARIOS = frozenset(("natural_prefill_v1", JOINT_ENDPOINT_SCENARIO))
SOURCE_STAGES = ("pressure0", "pressure1", "pressure2")


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def token_sha(ids):
    return hashlib.sha256(struct.pack("<%dI" % len(ids), *ids)).hexdigest()


def lcp(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def producer_offsets():
    return [0, 16, 32, 48] + [64 + 6 * i for i in range(28)]


def make_dataset(source, tokenizer, tokenizer_evidence):
    by_stage = {r["stage"]: r for r in source["items"]}
    for stage in SOURCE_STAGES:
        row = by_stage[stage]
        if hashlib.sha256(canonical(row["payload"])).hexdigest() != row["payload_sha256"]:
            raise ValueError("captured source body hash mismatch: " + stage)
    roots, requests = [], []
    for index, due in enumerate(producer_offsets()):
        source_row = by_stage[SOURCE_STAGES[index % 3]]
        base = copy.deepcopy(source_row["payload"]["messages"])
        if len(base) != 1 or base[0].get("role") != "user" or not isinstance(base[0].get("content"), str):
            raise ValueError("expected one captured text user prompt")
        root = "placement-%02d" % index
        base[0]["content"] = "[placement-root-%02d]\n\n" % index + base[0]["content"]
        continued = base + [
            {"role": "assistant", "content": "I have reviewed the supplied context."},
            {"role": "user", "content": "Continue the same analysis. Identify the next concrete implementation step and explain it briefly."},
        ]
        producer = list(tokenizer.apply_chat_template(base, tokenize=True, add_generation_prompt=True, return_dict=False))
        revisit = list(tokenizer.apply_chat_template(continued, tokenize=True, add_generation_prompt=True, return_dict=False))
        prefix = lcp(producer, revisit)
        if not producer or prefix // PAGE_TOKENS < 128:
            raise ValueError("captured long prompt did not produce a long exact reuse prefix")
        root_rows = []
        for turn, (role, offset, ids) in enumerate((("producer", due, producer), ("revisit", due + 144, revisit))):
            identity = {"root": root, "turn": turn, "schema": SCHEMA}
            rid = "rev18-target-" + hashlib.sha256(canonical(identity)).hexdigest()[:32]
            payload = {"input_ids": ids, "sampling_params": {"temperature": 0, "max_new_tokens": 64, "ignore_eos": True}, "stream": True, "rid": rid}
            row = {"root": root, "turn": turn, "role": role, "offset_s": offset, "rid": rid,
                   "depends_on": root_rows[0]["rid"] if turn else None,
                   "input_tokens": len(ids), "input_ids_sha256": token_sha(ids),
                   "payload_sha256": hashlib.sha256(canonical(payload)).hexdigest(), "payload": payload,
                   "source_stage": source_row["stage"], "source_payload_sha256": source_row["payload_sha256"]}
            root_rows.append(row); requests.append(row)
        roots.append({"root": root, "producer_rid": root_rows[0]["rid"], "revisit_rid": root_rows[1]["rid"],
                      "producer_tokens": len(producer), "revisit_tokens": len(revisit),
                      "exact_input_lcp_tokens": prefix, "input_lcp_complete_page_upper_tokens": prefix // PAGE_TOKENS * PAGE_TOKENS,
                      "hybrid_endpoint_note": "Token-prefix upper bound only; legal hybrid endpoint existence must be measured independently."})
    requests.sort(key=lambda r: (r["offset_s"], r["turn"], r["root"]))
    for index, row in enumerate(requests): row["dispatch_index"] = index
    producers = [r for r in requests if r["role"] == "producer"]
    cross = max(lcp(a["payload"]["input_ids"], b["payload"]["input_ids"]) for i, a in enumerate(producers) for b in producers[i + 1:])
    total = sum(r["input_tokens"] for r in producers)
    if cross >= PAGE_TOKENS or total <= 393216 + 595712:
        raise ValueError("working set or root independence qualification failed")
    return {"schema": SCHEMA, "endpoint": "/generate", "requests": requests, "roots": roots,
            "measurement_seconds": 420, "grace_seconds": 90, "inflight_cap": 64,
            "tokenizer": tokenizer_evidence, "source_bytes_sha256": hashlib.sha256(canonical(source)).hexdigest(),
            "unique_producer_input_tokens": total, "maximum_cross_root_lcp_tokens": cross,
            "reference_nominal_kv_tokens": {"gpu": 393216, "host": 595712},
            "scope": "Controlled exogenous arrivals; captured real long prompt content plus root markers and fixed synthetic continuation. Fixed64 output with ignore_eos. Not natural AgentX timing or task-quality evidence.",
            "phase_schedule": [{"label": "low_offered_prefill", "start_s": 0, "end_s": 64},
                               {"label": "high_offered_prefill", "start_s": 64, "end_s": 232},
                               {"label": "revisit_tail", "start_s": 232, "end_s": 420}],
            "opportunity_note": "No cache flush, forced eviction, artificial GPU kernels, state-slot cap, or CPU parameter change."}


def validate_dataset(data):
    if data.get("schema") != SCHEMA or data.get("endpoint") != "/generate":
        raise ValueError("wrong placement dataset schema or endpoint")
    rows = data["requests"]
    if not rows or len({r["rid"] for r in rows}) != len(rows):
        raise ValueError("duplicate or missing request identities")
    if [r["dispatch_index"] for r in rows] != list(range(len(rows))):
        raise ValueError("dispatch index is not sequential")
    if rows != sorted(rows, key=lambda r: (r["offset_s"], r["turn"], r["root"])):
        raise ValueError("unstable dispatch order")
    output_contract = data.get("output_contract", "fixed64")
    if output_contract not in ("fixed64", "source_count_v1"):
        raise ValueError("unknown output contract")
    seen = {}
    joint = data.get("scenario") == JOINT_ENDPOINT_SCENARIO
    for row in rows:
        p = row["payload"]; ids = p.get("input_ids")
        if not isinstance(ids, list) or any(type(x) is not int or x < 0 or x > 0xffffffff for x in ids):
            raise ValueError("invalid exact token IDs")
        if p.get("rid") != row["rid"] or token_sha(ids) != row["input_ids_sha256"] or len(ids) != row["input_tokens"]:
            raise ValueError("input identity mismatch")
        if hashlib.sha256(canonical(p)).hexdigest() != row["payload_sha256"]:
            raise ValueError("wire payload mismatch")
        budget = row.get("source_output_tokens") if output_contract == "source_count_v1" else 64
        if type(budget) is not int or budget < 1:
            raise ValueError("a positive integer source output count is required")
        expected = {"temperature": 0, "max_new_tokens": budget, "ignore_eos": True}
        if p.get("sampling_params") != expected or p.get("stream") is not True:
            raise ValueError("sampling does not match the declared output contract")
        append = row.get("append_parent_output", False)
        if type(append) is not bool:
            raise ValueError("append_parent_output must be an explicit boolean")
        if append and (output_contract != "source_count_v1" or row["depends_on"] is None):
            raise ValueError("generated history requires a declared parent and source count")
        if row["depends_on"] is not None:
            parent = seen.get(row["depends_on"])
            valid_parent = parent is not None and parent["root"] == row["root"]
            if not valid_parent or row["role"] != "revisit" or (
                    parent["turn"] != row["turn"] - 1 if joint else parent["role"] != "producer"):
                raise ValueError("invalid previous-request dependency")
            if append:
                pids = parent["payload"]["input_ids"]
                span_end = len(pids) + parent["source_output_tokens"]
                if len(ids) < span_end or ids[:len(pids)] != pids:
                    raise ValueError("generated history requires full parent prompt and output space")
        elif joint and row["turn"] != 0:
            raise ValueError("a continuation requires its previous request")
        seen[row["rid"]] = row
    for root in data["roots"]:
        a, b = seen[root["producer_rid"]], seen[root["revisit_rid"]]
        actual = lcp(a["payload"]["input_ids"], b["payload"]["input_ids"])
        if actual != root["exact_input_lcp_tokens"] or actual // PAGE_TOKENS * PAGE_TOKENS != root["input_lcp_complete_page_upper_tokens"]:
            raise ValueError("reuse bound changed")
    return data


def source_files(config, root=None):
    base = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    p = (base / config["placement_dataset"]).resolve(strict=True)
    p.relative_to(base.resolve())
    raw = p.read_bytes()
    if hashlib.sha256(raw).hexdigest() != config.get("placement_dataset_sha256"):
        raise ValueError("frozen placement dataset SHA mismatch")
    data = validate_dataset(json.loads(raw))
    if (data["measurement_seconds"] != config.get("measurement_s") or
            data["grace_seconds"] != config.get("grace_s") or
            data["inflight_cap"] != config.get("inflight_cap")):
        raise ValueError("profile and frozen dataset timing differ")
    if data.get("scenario") == JOINT_ENDPOINT_SCENARIO:
        if len({r["root"] for r in data["requests"]}) != config["target_count"]:
            raise ValueError("profile and frozen mixed cohort root count differ")
    return [p]
