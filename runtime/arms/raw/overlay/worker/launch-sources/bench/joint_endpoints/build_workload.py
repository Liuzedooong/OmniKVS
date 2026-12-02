"""Combine a frozen 24K stream and explicit Weka branches with literal wire LCP."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random

from placement_workload.workload import JOINT_ENDPOINT_SCENARIO, canonical, lcp, token_sha, validate_dataset

ROOT = Path(__file__).resolve().parents[2]
# Reserve five source groups for a held-out test if this diagnostic qualifies.
WAVES = (
    ("b2d88c63", "b699b717", "ac8484a3"),
    ("7cd243f4", "d829e6b6", "00ca01c4"),
)
STARTS = (0, 120)
BRANCH_CALLS = 7
BLOCK_TOKENS = 64


@lru_cache(maxsize=50_000)
def replay_block(namespace, key):
    # Ordinary IDs below the special-token range. Source-local namespaces keep
    # shared blocks inside a Weka root while separating different source roots.
    seed = hashlib.sha256(canonical([namespace, key])).digest()
    rand = random.Random(seed)
    return tuple(rand.randrange(10000, 99000) for _ in range(BLOCK_TOKENS))


def from_branch(group, root, start):
    if root["hash_id_scope"] != "local" or root["block_size"] != BLOCK_TOKENS:
        raise ValueError("unexpected Weka hash namespace or block size")
    model = group["model"]
    earliest = None
    branches = {}
    for outer in group["branch_outer_indices"]:
        entry = root["requests"][outer]
        if entry["type"] != "subagent":
            raise ValueError("source ordinal is not an explicit child agent")
        calls = []
        for inner, req in enumerate(entry["requests"]):
            hashes = req.get("hash_ids")
            if req["model"] != model or not hashes or len(hashes) * BLOCK_TOKENS < req["in"]:
                break
            t = req["t"] + (entry["t"] if req["t"] + 1e-3 < entry["t"] else 0)
            calls.append((t, inner, req))
        calls = sorted(calls)[:BRANCH_CALLS]
        if len(calls) < 2:
            raise ValueError("branch begins without at least two replayable calls")
        earliest = calls[0][0] if earliest is None else min(earliest, calls[0][0])
        branches[outer] = calls
    records, bounds, first_ids = [], [], []
    for outer, calls in branches.items():
        namespace = (root["id"], model)
        session = f"weka-{root['id'][:8]}-{outer}"
        preceding = None
        for j, (t, inner, req) in enumerate(calls):
            ids = [token for k in req["hash_ids"] for token in replay_block(namespace, k)][:req["in"]]
            rid = "rev18-target-" + hashlib.sha256(canonical([JOINT_ENDPOINT_SCENARIO, root["id"], outer, inner])).hexdigest()[:32]
            payload = {"input_ids": ids, "sampling_params": {"temperature": 0, "max_new_tokens": 64, "ignore_eos": True},
                       "stream": True, "rid": rid}
            stamp = round(start + (t - earliest), 6)
            if preceding is not None:
                stamp = max(stamp, preceding["offset_s"] + 0.000001)
            row = {"root": session, "turn": j, "role": "producer" if j == 0 else "revisit", "offset_s": stamp,
                   "rid": rid, "depends_on": preceding["rid"] if preceding else None,
                   "input_tokens": len(ids), "input_ids_sha256": token_sha(ids), "source_kind": "weka_explicit_subagent",
                   "source_trace_id": root["id"], "source_outer_idx": outer, "source_inner_idx": inner,
                   "payload_sha256": hashlib.sha256(canonical(payload)).hexdigest(), "payload": payload}
            if preceding is None:
                first_ids.append(ids)
            else:
                prefix = lcp(preceding["payload"]["input_ids"], ids)
                limit = prefix // 256 * 256
                bounds.append({"root": session, "producer_rid": preceding["rid"], "revisit_rid": rid,
                               "exact_input_lcp_tokens": prefix, "input_lcp_complete_page_upper_tokens": limit})
            preceding = row
            records.append(row)
    measured = min(lcp(first_ids[0], ids)//256*256 for ids in first_ids[1:])
    if measured != group["trunk_tokens"]:
        raise ValueError("actual wire shared trunk differs from audited Weka page prefix")
    return records, bounds, measured


def build(source, audit, stream):
    weka = {r["id"]: r for line in source.read_bytes().splitlines() if (r := json.loads(line))}
    verified = {g["root_id"][:8]: g for g in json.loads(audit.read_text())["groups"]}
    stream_data = json.loads(stream.read_text())
    rows = stream_data["requests"]
    roots = stream_data["roots"]
    # Two open arrival waves of existing long histories. Workload dependencies
    # can delay their own follow-ups. No scheduling branch reads autotune tags.
    for row in rows:
        index = int(row["root"].rsplit("-", 1)[1])
        row["offset_s"] = round(row["offset_s"] + (24 if index < 22 else 54), 6)
    trunks = {}
    for keys, wave_start in zip(WAVES, STARTS):
        for index, key in enumerate(keys):
            group = verified[key]
            branch_rows, bounds, shared = from_branch(group, weka[group["root_id"]], wave_start + 4*index)
            trunks[key] = shared
            rows.extend(branch_rows)
            roots.extend(bounds)
    rows.sort(key=lambda r: (r["offset_s"], r["turn"], r["root"]))
    if rows[-1]["offset_s"] >= stream_data["measurement_seconds"]:
        raise ValueError("a declared request exceeds the workload cutoff")
    for index, row in enumerate(rows):
        row["dispatch_index"] = index
    scenario = {
        **stream_data, "schema": stream_data["schema"], "scenario": JOINT_ENDPOINT_SCENARIO,
        "requests": rows, "roots": roots,
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (source,audit,stream)},
        "wire_trunk_tokens_by_weka_root": trunks,
        "phase_schedule": [
            {"label":"branch_warm_and_first_append", "start_s":0, "end_s":72},
            {"label":"append_followups", "start_s":72, "end_s":120},
            {"label":"second_branch_and_append", "start_s":120, "end_s":200},
            {"label":"followup_tail", "start_s":200, "end_s":420},
        ],
        "construction": {
            "weka_selected_groups_by_wave": WAVES, "maximum_initial_calls_per_branch": BRANCH_CALLS,
            "branch_timing": "Original relative source offsets within root, fixed wave start; same branch waits for previous success plus 2 seconds.",
            "cold_append": "44 original captured-content 24K pairs, fixed +24/+54 seconds by producer order; exact input fingerprints reused.",
            "scope": "Native serving. Real Weka source order, prefix-equality and source lengths, surrogate ordinary token IDs. Group starts and mix chosen for the experiment.",
        },
    }
    return validate_dataset(scenario)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    base = ROOT / "analysis/osdi-backup-directions-20261119/weka-shapes.json"
    data = build(ROOT/"data/rev2_e1_source64.jsonl", base, ROOT/"bench/workloads/natural-prefill-v5.json")
    encoded = canonical(data) + b"\n"
    with args.output.open("xb") as f:
        f.write(encoded)
    print(json.dumps({
        "sha256": hashlib.sha256(encoded).hexdigest(), "bytes": len(encoded),
        "root_count": len({r["root"] for r in data["requests"]}),
        "requests": dict(Counter(r.get("source_kind", "captured_24k") for r in data["requests"])),
        "latest_planned_arrival": data["requests"][-1]["offset_s"],
        "wire_trunks": data["wire_trunk_tokens_by_weka_root"],
        "programming_note": "One previous successful request per branch continuation; no cross-arm output feedback.",
    }, indent=2))
