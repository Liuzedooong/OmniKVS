"""Recompute performance from four complete, locally verified result journals.

Metadata-only output is provisional until the complete original Full archive is
verified. This does not run GPU work or modify any experimental data.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parents[1] / "outputs" / "omnikvs-h20-fa3-four-arm-20261203"
EVENT_FIELDS = {"start": "start_mono_ns", "first": "first_mono_ns", "end": "ended_mono_ns"}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def quantile(values, p):
    values = sorted(values)
    assert values
    return values[max(0, math.ceil(len(values) * p / 100) - 1)]


def stats(values):
    return {"n": len(values), "mean": sum(values) / len(values),
            "p50": quantile(values, 50), "p95": quantile(values, 95), "max": max(values)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    index_path = ROOT / "four-arm-valid-fa3-v05-index/INDEX.json"
    index = read(index_path)
    assert index["all_four_requests_complete"]
    if not args.metadata_only:
        assert index["all_four_original_logs_local_verified"], "Full original-log verification still pending"
    wire_path = index["frozen156_wire"]["path"]
    assert sha(wire_path) == index["frozen156_wire"]["sha256"]
    wire = read(wire_path)
    declared = {row["id"]: row for row in wire}
    assert len(declared) == len(wire) == 156
    expected = {name: {"rid": "smoke-" + name, "prompt_tokens": len(row["input_ids"]),
                       "input_sha256": hashlib.sha256(
                           json.dumps(row["input_ids"], separators=(",", ":")).encode()).hexdigest(),
                       "max_new_tokens": row["max_new_tokens"],
                       "salt": row.get("salt", "osdi122b-replay")}
                for name, row in declared.items()}
    fork_segments = {r["segment"] for r in wire if r.get("join")}
    ancestors_cache, depth_cache = {}, {}

    def ancestors(name, visiting=()):
        assert name not in visiting, "cycle in frozen request graph"
        if name not in ancestors_cache:
            result = {name}
            for edge in declared[name].get("after", []):
                result |= ancestors(edge["id"], (*visiting, name))
            ancestors_cache[name] = result
        return ancestors_cache[name]

    def depth(name):
        if name not in depth_cache:
            depth_cache[name] = 1 + max((depth(e["id"]) for e in declared[name].get("after", [])), default=-1)
        return depth_cache[name]

    arms, request_rows, branch_rows, cumulative, configurations, provenance = {}, [], [], {}, {}, []
    for arm_index in index["arms"]:
        arm, meta = arm_index["arm"], arm_index["metadata"]
        for key, record in meta.items():
            assert sha(record["path"]) == record["sha256"], (arm, key, "source hash")
            provenance.append({"arm": arm, "kind": key, **record})
        outputs, contract = read(meta["outputs.json"]["path"]), read(meta["requests.json"]["path"])
        assert contract == expected and set(outputs) == set(declared)
        arrivals = read(meta["replay-arrivals.json"]["path"])
        origin = arrivals["start_mono_s"]
        assert set(arrivals["requests"]) == set(outputs)
        start = min(r["start_mono_ns"] for r in outputs.values()) / 1e9
        end = max(r["ended_mono_ns"] for r in outputs.values()) / 1e9
        elapsed = end - start
        delays, groups = [], defaultdict(list)
        tier_tokens, tier_requests = defaultdict(int), defaultdict(int)
        sessions = defaultdict(list)
        for name, row in outputs.items():
            spec = declared[name]
            assert row["start_mono_ns"] <= row["first_mono_ns"] <= row["ended_mono_ns"]
            assert len(row["tokens"]) == spec["max_new_tokens"]
            assert row["meta"]["completion_tokens"] == len(row["tokens"])
            entry = arrivals["requests"][name]
            ready = max([spec["arrival_s"], *(outputs[e["id"]][EVENT_FIELDS[e["at"]]] / 1e9 - origin + e["delay_s"]
                                             for e in spec.get("after", []))])
            assert entry["planned_s"] == spec["arrival_s"]
            assert entry["offered_s"] + 1e-6 >= ready
            assert origin + entry["offered_s"] <= row["start_mono_ns"] / 1e9 + 1e-6
            delays.append(max(0, entry["offered_s"] - ready))
            ttft = (row["first_mono_ns"] - row["start_mono_ns"]) / 1e9
            jct = (row["ended_mono_ns"] - row["start_mono_ns"]) / 1e9
            decode = (row["ended_mono_ns"] - row["first_mono_ns"]) / 1e9
            kind = "fork_session" if spec.get("segment") in fork_segments else "nonfork_session"
            groups[kind].append((ttft, jct))
            sessions[spec.get("segment", name)].append(name)
            cache = row.get("cache_tokens", {})
            for tier in ("device", "host", "storage"):
                count = cache.get(tier, 0)
                tier_tokens[tier] += count
                tier_requests[tier] += int(count > 0)
            request_rows.append({"arm": arm, "node": arm_index["measurement_node"], "id": name,
                                 "segment": spec.get("segment"), "class": kind, "join": bool(spec.get("join")),
                                 "prompt_tokens": len(spec["input_ids"]), "output_tokens": len(row["tokens"]),
                                 "ttft_s": ttft, "jct_s": jct, "decode_elapsed_s": decode,
                                 "mean_decode_tokens_per_s": (len(row["tokens"]) - 1) / decode if decode else None,
                                 "start_from_replay_s": row["start_mono_ns"] / 1e9 - origin,
                                 "end_from_replay_s": row["ended_mono_ns"] / 1e9 - origin,
                                 "queue_s": row["meta"].get("queue_time"), "cached_device": cache.get("device", 0),
                                 "cached_host": cache.get("host", 0), "cached_storage": cache.get("storage", 0),
                                 "num_retractions": row["meta"].get("num_retractions")})
            if spec.get("join"):
                common = set.intersection(*(ancestors(e["id"]) for e in spec["after"]))
                parent = max(common, key=depth)
                branch_rows.append({"arm": arm, "id": name, "segment": spec.get("segment"),
                                    "common_parent": parent, "parent_start_to_join_complete_s":
                                    (row["ended_mono_ns"] - outputs[parent]["start_mono_ns"]) / 1e9,
                                    "join_jct_s": jct, "join_ttft_s": ttft,
                                    "join_complete_from_replay_s": row["ended_mono_ns"] / 1e9 - origin})
        current_requests = [r for r in request_rows if r["arm"] == arm]
        current_branches = [r for r in branch_rows if r["arm"] == arm]
        tokens = sum(len(r["tokens"]) for r in outputs.values())
        assert tokens == 225750
        drain = read(meta["physical-drain.json"]["path"])
        assert drain["after"] >= max(r["ended_ns"] for r in outputs.values()) / 1e9
        arms[arm] = {"node": arm_index["measurement_node"], "requests": len(outputs), "output_tokens": tokens,
                     "http_window_s": elapsed, "replay_window_s": end - origin, "output_tokens_per_s": tokens / elapsed,
                     "ttft_s": stats([r["ttft_s"] for r in current_requests]),
                     "jct_s": stats([r["jct_s"] for r in current_requests]),
                     "queue_s": stats([r["queue_s"] for r in current_requests]),
                     "branch_span_s": stats([r["parent_start_to_join_complete_s"] for r in current_branches]),
                     "by_class": {k: {"requests": len(v), "ttft_s": stats([x[0] for x in v]),
                                      "jct_s": stats([x[1] for x in v])} for k, v in groups.items()},
                     "cache_tokens_final_server_attribution": dict(tier_tokens),
                     "cache_requests_final_server_attribution": dict(tier_requests),
                     "dispatch_lag_s": stats(delays),
                     "num_retractions": sum(r["meta"].get("num_retractions", 0) for r in outputs.values()),
                     "complete_original_logs_local_verified": arm_index["complete_original_log_local_verified"]}
        cumulative[arm] = sorted(r["ended_mono_ns"] / 1e9 - origin for r in outputs.values())
        configurations[arm] = {"node": arm_index["measurement_node"], "profile": read(meta["profile.json"]["path"]),
                               "launch": read(meta["launch.json"]["path"]),
                               "command": read(meta["command.json"]["path"]),
                               "backend_patches": read(meta["backend-patches.json"]["path"])}
    ratios = {}
    for baseline in ("raw", "naive", "strong-gg"):
        b, f = arms[baseline], arms["full"]
        ratios[baseline] = {"throughput_full_over_baseline": f["output_tokens_per_s"] / b["output_tokens_per_s"],
                            "elapsed_change_pct": (f["http_window_s"] / b["http_window_s"] - 1) * 100,
                            "ttft_p50_change_pct": (f["ttft_s"]["p50"] / b["ttft_s"]["p50"] - 1) * 100,
                            "ttft_p95_change_pct": (f["ttft_s"]["p95"] / b["ttft_s"]["p95"] - 1) * 100,
                            "branch_span_mean_change_pct": (f["branch_span_s"]["mean"] / b["branch_span_s"]["mean"] - 1) * 100}
    OUT.mkdir(parents=True, exist_ok=True)
    def save(name, content):
        (OUT / name).write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n")
    save("four-arm.json", {"status": "provisional_metadata_only" if args.metadata_only else "complete_original_logs_verified",
                           "source_index": str(index_path), "source_index_sha256": sha(index_path),
                           "frozen_wire_sha256": sha(wire_path), "percentiles": "nearest rank; ceil(n*p/100)",
                           "throughput_definition": "225750 output tokens / first client request to last completion; causal and tool waits included",
                           "arms": arms, "full_relative": ratios})
    save("actual_configurations_full.json", configurations)
    save("analysis_sources.json", provenance)
    save("request_completion_times.json", cumulative)
    for filename, rows in (("per_request_metrics.csv", request_rows), ("branch_join_metrics.csv", branch_rows)):
        with (OUT / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({arm: {"output_tokens_per_s": round(r["output_tokens_per_s"], 3),
                            "window_s": round(r["http_window_s"], 3),
                            "ttft_p50_s": round(r["ttft_s"]["p50"], 3),
                            "ttft_p95_s": round(r["ttft_s"]["p95"], 3),
                            "jct_p95_s": round(r["jct_s"]["p95"], 3),
                            "branch_mean_s": round(r["branch_span_s"]["mean"], 3)} for arm, r in arms.items()}, indent=2))


if __name__ == "__main__":
    main()
