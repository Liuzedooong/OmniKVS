"""Account for where pre-registered source overlaps went on the actual worker."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from critical_path import require

MS = 1_000_000
SECOND = 1_000_000_000


def read_json(path):
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def read_clock(path, accepted, targets):
    digest = hashlib.sha256()
    shifts = {}
    origin = None
    with path.open("rb") as stream:
        for raw in stream:
            digest.update(raw)
            # Per-output timeline events are not needed for clock alignment.
            if b'"root_replay_start"' not in raw and b'"node_release"' not in raw:
                continue
            event = json.loads(raw)
            if event["event"] == "root_replay_start":
                require(origin is None, "multiple clock origins")
                origin = event["clock_ns"]
            if event["event"] == "node_release" and event["kind"] == "target":
                key = event["key"]
                require(key not in shifts and event["clock_mode"] == "real_time", "duplicate or virtual target")
                shifts[key] = event["clock_shift_ns"]
    require(digest.hexdigest() == accepted and shifts.keys() == targets and origin is not None,
            "timeline coverage or fingerprint mismatch")
    return origin, shifts


def joint_time(keys, intervals):
    return max(0, min(intervals[k][1] for k in keys) - max(intervals[k][0] for k in keys))


def active(intervals, now):
    return sorted(key for key, (start, end) in intervals.items() if start <= now < end)


def simultaneous(intervals, roots):
    stops = sorted({t for interval in intervals.values() for t in interval})
    elapsed = Counter()
    for start, end in zip(stops, stops[1:]):
        calls = active(intervals, start)
        if calls:
            elapsed[len({roots[key] for key in calls})] += end - start
    return {k: n / SECOND for k, n in sorted(elapsed.items())}


def analyze(contract_path, audit_path, run):
    spec, contract_sha = read_json(contract_path)
    arm, audit_sha = read_json(audit_path)
    require(arm["status"] == "NATURAL_SINGLE_SERVICE_ACCOUNTING_PASS" and arm["arm"] == "native"
            and arm["contract_sha256"] == contract_sha, "strict native receipts required")
    calls = arm["requests"]
    roots = {n["id"]: root for root, row in spec["roots"].items() for n in row["nodes"] if n["kind"] == "target"}
    origin_ms = spec["union"]["source_origin_ms"]
    source = {n["id"]: ((n["source_start_ms"] - origin_ms) * MS, (n["source_end_ms"] - origin_ms) * MS)
              for row in spec["roots"].values() for n in row["nodes"] if n["kind"] == "target"}
    require(calls.keys() == source.keys() == roots.keys(), "target coverage changed")
    timeline = "sessions/client-timeline.jsonl"
    origin, shifts = read_clock(run / timeline, arm["receipt_sha256"][timeline], calls.keys())
    actual = {k: (c["wire_ns"] + shifts[k] - origin, c["end_ns"] + shifts[k] - origin) for k, c in calls.items()}
    windows = {}
    for candidate in spec["union"]["windows"]:
        key = candidate["target"]
        peers = candidate["peers"]
        keys = [key, *peers]
        s0, a0 = source[key][0], actual[key][0]
        expected = (candidate["source_overlap_end_ms"] - candidate["source_start_ms"]) * MS
        require(joint_time(keys, source) == expected > 0 and set(active(source, s0)) == set(keys),
                "source overlap no longer reproduces " + key)
        all_active = active(actual, a0)
        observed = arm["windows"][key]
        require(set(peers) & set(all_active) == set(observed["observed_peers_inflight_at_wire"]),
                "actual overlap disagrees with strict native receipt " + key)
        relative = {}
        for peer in peers:
            s_start, s_end = source[peer]
            a_start, a_end = actual[peer]
            relative_shift = (a_start - a0) - (s_start - s0)
            duration_shift = (a_end - a_start) - (s_end - s_start)
            require((a_end - a0) - (s_end - s0) == relative_shift + duration_shift, "end shift identity")
            relative[peer] = {
                "source_start_end_from_trigger_ms": [(s_start - s0) / MS, (s_end - s0) / MS],
                "live_start_end_from_trigger_ms": [(a_start - a0) / MS, (a_end - a0) / MS],
                "live_minus_source_relative_arrival_ms": relative_shift / MS,
                "live_minus_source_peer_duration_ms": duration_shift / MS,
            }
        windows[key] = {
            "cohort": observed["cohort"], "source_three_stream_overlap_ms": expected / MS,
            "live_three_stream_overlap_ms": joint_time(keys, actual) / MS,
            "all_live_calls_at_trigger_wire": all_active,
            "same_three_roots_at_trigger": {roots[c] for c in keys} <= {roots[c] for c in all_active},
            "peers": relative, "capacity_rejections": len(calls[key]["actual_native_budget_rejections"]),
            "tier": calls[key]["first_endpoint"]["tier"], "adopted_tokens": calls[key]["first_endpoint"]["depth"],
            "prefill_tokens": calls[key]["actual_prefill_tokens"], "ttft_s": calls[key]["ttft_ns"] / SECOND,
            "jct_s": calls[key]["jct_ns"] / SECOND, "full_stream_p95_gap_s": calls[key]["full_flow_p95_gap_s"],
            "full_stream_max_gap_s": calls[key]["full_flow_max_gap_s"],
            "turn_path": observed["within_current_turn_path"]["classification"],
            "root_path": observed["root_completion_path"]["classification"],
        }
    pressure = {key: c["actual_native_budget_rejections"] for key, c in calls.items() if c["actual_native_budget_rejections"]}
    return {
        "status": "accounted", "scope": "five roots, client-stream intervals, with true budget rejections taken from the strict audit",
        "contract_sha256": contract_sha, "audit_sha256": audit_sha,
        "analyzer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "real_requests": len(calls), "real_output_tokens": sum(c["output_tokens"] for c in calls.values()),
        "source_busy_seconds_by_distinct_http_roots": simultaneous(source, roots),
        "live_busy_seconds_by_distinct_http_roots": simultaneous(actual, roots),
        "source_registered_three_way": len(windows),
        "live_same_three_call_overlap": sum(w["live_three_stream_overlap_ms"] > 0 for w in windows.values()),
        "live_same_three_roots_at_trigger": sum(w["same_three_roots_at_trigger"] for w in windows.values()),
        "actual_capacity_rejected_keys": list(pressure),
        "actual_capacity_rejected_keys_outside_registered_triggers": sorted(pressure.keys() - windows.keys()),
        "native_retractions": sum(c["retractions"] for c in calls.values()),
        "first_actual_tiers": dict(Counter(c["first_endpoint"]["tier"] for c in calls.values())),
        "total_prefill_tokens": sum(c["actual_prefill_tokens"] for c in calls.values()), "windows": windows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = analyze(args.contract, args.audit, args.run)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
