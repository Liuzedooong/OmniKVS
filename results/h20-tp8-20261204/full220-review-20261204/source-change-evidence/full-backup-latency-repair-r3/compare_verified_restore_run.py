"""Read two fully verified local fixed26 archives; perform no remote/GPU work."""
import argparse
import collections
import json
from pathlib import Path
import statistics

EXPECTED_SHA = "fbb7a726eabbf081d27e4dd855a0509f3312e1de07f0b6911e2e8234b540b2f7"
EVENTS = {
    "rev15_restore_prepare_queued", "osdi_restore_wave_verified",
    "rev15_restore_verification_submitted", "rev15_restore_representation",
    "rev15_restore_h2d_complete", "rev15_restore_bypass", "rev15_restore_failed",
    "rev15_restore_deferred", "osdi_restore_oversize_queued",
}


def read_json(path):
    return json.loads(path.read_text())


def pct(values, quantile):
    values = sorted(values)
    pos = (len(values) - 1) * quantile
    low = int(pos)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (pos - low)


def load(root):
    root = root.resolve()
    verification = read_json(root / "verified.json")
    if verification.get("payload_verified") is not True:
        raise ValueError("archive payload is not yet verified: " + str(root))
    lanes = list(root.glob("runs/*/full26"))
    if len(lanes) != 1:
        raise ValueError("expected exactly one complete full26 lane: " + str(root))
    lane = lanes[0]
    outputs, requests = read_json(lane / "outputs.json"), read_json(lane / "requests.json")
    rid_map = {row["meta"]["id"]: rid for rid, row in outputs.items()}
    per_request = {}
    for rid, row in outputs.items():
        meta = row["meta"]
        per_request[rid] = {
            "ttft_s": (row["first_mono_ns"] - row["start_mono_ns"]) / 1e9,
            "queue_s": meta["queue_time"],
            "forward_to_prefill_wall_s": meta["prefill_finished_time"] - meta["forward_entry_time"],
            "received_wall_s": meta["request_received_ts"],
            "forward_entry_wall_s": meta["forward_entry_time"],
            "cache_tokens": row["cache_tokens"],
            "output_tokens": len(row["tokens"]),
            "rank_extend": {}, "rank_restore": {},
        }
    timing = {}
    for path in sorted(lane.glob("h20-timing-*.jsonl")):
        samples = []
        pid = None
        for line in path.open():
            record = json.loads(line)
            if record.get("event") == "h20_control_timing" and record.get("stage") == "backup_action":
                pid = record["pid"]
                samples.append(record["elapsed_ns"] / 1e6)
        if samples:
            timing[str(pid)] = {"samples": len(samples), "p50_ms": statistics.median(samples),
                                "p95_ms": pct(samples, .95), "source": str(path)}
    pids = set(timing)
    for line_number, line in enumerate((lane / "rev16-metrics.jsonl").open(), 1):
        record = json.loads(line)
        pid = str(record.get("pid"))
        if pid not in pids or record.get("event") != "rev16_extend_submitted":
            continue
        for request in record["requests"]:
            rid = rid_map.get(request["rid"])
            if rid is None:
                continue
            item = per_request[rid]["rank_extend"].setdefault(pid, {
                "extend_tokens": 0, "batches": 0, "first_source_line": line_number,
                "first_record": request,
            })
            item["extend_tokens"] += request["extend_tokens"]
            item["batches"] += 1
    verified_modules = {}
    for line_number, line in enumerate((lane / "host-compression.jsonl").open(), 1):
        if "restore" not in line:
            continue
        record = json.loads(line)
        pid = str(record.get("pid"))
        if pid not in pids:
            continue
        event = record.get("event")
        if event == "osdi_restore_module_verified":
            verified_modules[pid] = {"line": line_number, "record": record}
        if event not in EVENTS:
            continue
        rid = rid_map.get(record.get("rid"))
        if rid is not None:
            per_request[rid]["rank_restore"].setdefault(pid, []).append({
                "source_line": line_number, "record": record,
            })
    command = read_json(lane / "command.json")
    gpu_credit = int(command["env"].get("REV15_RESTORE_GPU_CREDIT_MB", 0)) * 1024**2
    for rid, item in per_request.items():
        summaries = {}
        for pid, records in item["rank_restore"].items():
            rows = [x["record"] for x in records]
            events = collections.Counter(x["event"] for x in rows)
            waves = [x for x in rows if x["event"] == "osdi_restore_wave_verified"]
            queued = [x["logical_admission_bytes"] for x in rows if x["event"] == "rev15_restore_prepare_queued"]
            crc = [x["crc_verified_frames"] for x in rows if x["event"] == "rev15_restore_representation"]
            load_record = item["rank_extend"].get(pid, {}).get("first_record", {})
            by_attempt = collections.defaultdict(list)
            for entry in records:
                if entry["record"].get("attempt_id") is not None:
                    by_attempt[str(entry["record"]["attempt_id"])].append(entry)
            attempts = {}
            for attempt_id, entries in by_attempt.items():
                wave_entries = [x for x in entries if x["record"]["event"] == "osdi_restore_wave_verified"]
                plan_entries = [x for x in entries if x["record"]["event"] == "rev15_restore_representation"]
                done_entries = [x for x in entries if x["record"]["event"] == "rev15_restore_h2d_complete"]
                ordered = any(
                    wave_entries and max(x["source_line"] for x in wave_entries) < plan["source_line"] < done["source_line"]
                    and plan["record"].get("anchor") == done["record"].get("anchor")
                    for plan in plan_entries for done in done_entries)
                attempts[attempt_id] = {
                    "wave_source_lines": [x["source_line"] for x in wave_entries],
                    "plan_source_lines": [x["source_line"] for x in plan_entries],
                    "h2d_complete_source_lines": [x["source_line"] for x in done_entries],
                    "ordered_wave_crc_h2d_chain": ordered,
                    "wave_jobs_within_class_limit": all(
                        0 < x["record"]["job_bytes"] <= x["record"]["class_limit_bytes"]
                        for x in wave_entries) if wave_entries else None,
                    "single_plan_frame_count_reconciles": (
                        sum(x["record"]["frame_count"] for x in wave_entries)
                        == plan_entries[0]["record"]["crc_verified_frames"]
                        if wave_entries and len(plan_entries) == 1 else None),
                }
            summaries[pid] = {
                "event_counts": dict(events), "logical_admission_bytes": queued,
                "wave_job_bytes": [x["job_bytes"] for x in waves],
                "wave_frame_counts": [x["frame_count"] for x in waves],
                "wave_class_limits": [x["class_limit_bytes"] for x in waves],
                "successful_plan_crc_frame_counts": crc,
                "first_host_hit_tokens": load_record.get("host_hit_length"),
                "first_host_loaded_tokens": load_record.get("host_loaded_length"),
                "permanent_worker_bypass": any(x.get("reason") == "permanent_worker_oversize" for x in rows),
                "cpu_only_waves_observed": bool(waves and queued and gpu_credit > 0
                    and max(queued) <= gpu_credit and not events["osdi_restore_oversize_queued"]),
                "complete_wave_restore_observed": bool(
                    any(x["ordered_wave_crc_h2d_chain"] for x in attempts.values())
                    and load_record.get("host_loaded_length", 0) > 0),
                "attempts": attempts,
                "single_plan_wave_frame_reconciliation": (
                    sum(x["frame_count"] for x in waves) == crc[0]
                    if waves and len(crc) == 1 else None),
                "counting_note": "Wave totals may include retried preparations. Raw events retained; do not treat mismatched aggregate counts as unique frame coverage or fabricate offsets.",
            }
        item["restore_summary_by_pid"] = summaries
        cpu_only = {pid for pid, s in summaries.items() if s["cpu_only_waves_observed"]}
        completed = {pid for pid, s in summaries.items() if s["complete_wave_restore_observed"]}
        item["cpu_only_wave_coverage"] = (
            "observed_complete_on_all_8_ranks" if len(pids) == 8 and cpu_only == completed == pids
            else "observed_but_not_complete_on_all_8_ranks" if cpu_only
            else "not_exercised")
    ttfts = [x["ttft_s"] for x in per_request.values()]
    full26 = len(per_request) == 26
    return {
        "archive_root": str(root), "lane": str(lane), "verification": verification,
        "requests": requests, "profile": read_json(lane / "profile.json"),
        "request_count": len(per_request), "full26_complete": full26,
        "mean_ttft_all_requests_s": statistics.mean(ttfts),
        "ttft_p95_s": pct(ttfts, .95), "backup_action_by_pid": timing,
        "screen_backup_p50_lt_10ms": len(timing) == 8 and all(x["p50_ms"] < 10 for x in timing.values()),
        "screen_full26_mean_ttft_lt_6_4s": full26 and statistics.mean(ttfts) < 6.4,
        "verified_restore_modules": verified_modules,
        "gpu_credit_bytes": gpu_credit, "per_request": per_request,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-archive", type=Path, required=True)
    parser.add_argument("--new-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-restore-sha", default=EXPECTED_SHA)
    args = parser.parse_args()
    before, after = load(args.baseline_archive), load(args.new_archive)
    pids = set(after["backup_action_by_pid"])
    observed_sha = {pid: x["record"]["sha256"] for pid,x in after["verified_restore_modules"].items()}
    comparison = {}
    for rid, current in after["per_request"].items():
        previous = before["per_request"].get(rid)
        if previous is None:
            continue
        before_extend = [x["extend_tokens"] for x in previous["rank_extend"].values()]
        after_extend = [x["extend_tokens"] for x in current["rank_extend"].values()]
        comparison[rid] = {
            "same_request_payload": before["requests"].get(rid) == after["requests"].get(rid),
            "baseline_ttft_s": previous["ttft_s"], "new_ttft_s": current["ttft_s"],
            "ttft_delta_s": current["ttft_s"] - previous["ttft_s"],
            "baseline_queue_s": previous["queue_s"], "new_queue_s": current["queue_s"],
            "baseline_extend_tokens_by_pid": {k:v["extend_tokens"] for k,v in previous["rank_extend"].items()},
            "new_extend_tokens_by_pid": {k:v["extend_tokens"] for k,v in current["rank_extend"].items()},
            "cpu_only_wave_coverage": current["cpu_only_wave_coverage"],
            "all_ranks_equal_extend_before": len(before_extend) == 8 and len(set(before_extend)) == 1,
            "all_ranks_equal_extend_after": len(after_extend) == 8 and len(set(after_extend)) == 1,
        }
    result = {
        "scope": "Local read-only analysis of already verified complete archives. No new test, remote query, or GPU action.",
        "candidate_source_bound_on_all_8_ranks": len(pids) == 8 and set(observed_sha) == pids
            and all(x == args.expected_restore_sha for x in observed_sha.values()),
        "expected_restore_sha256": args.expected_restore_sha,
        "same_fixed_request_payload": before["requests"] == after["requests"],
        "same_profile": before["profile"] == after["profile"],
        "original_targets": {"backup_action_p50_ms_strictly_below": 10, "full26_mean_ttft_s_strictly_below": 6.4},
        "new_screen_targets_both_met": after["screen_backup_p50_lt_10ms"] and after["screen_full26_mean_ttft_lt_6_4s"],
        "comparison": comparison, "baseline": before, "new": after,
        "limits": ["A successful run without CPU-only waves does not cover the former branch.",
                   "Performance and branch coverage are independent; no endpoint subtraction or first20 substitution.",
                   "Different causal arrivals/cache trajectories remain possible; no complete TTFT causal attribution from this table.",
                   "Use Sol's existing SSE/numerical/drain/budget verification for health; this script does not replace it."],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    focus = comparison.get("session-4-r61", {})
    print(json.dumps({"output": str(args.output.resolve()),
                      "source_bound": result["candidate_source_bound_on_all_8_ranks"],
                      "mean_ttft_s": after["mean_ttft_all_requests_s"],
                      "original_screen_targets_met": result["new_screen_targets_both_met"],
                      "r61_coverage": focus.get("cpu_only_wave_coverage")}, indent=2))


if __name__ == "__main__":
    main()
