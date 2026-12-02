"""Strictly audit a drained five-root natural replay from frozen wire and raw receipts."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys

from audit_native_capacity import build_index, capacity_audit, other_native_no_token
from audit_root_graph import MS, audit_graph
from critical_path import require
from run_natural import CAP, CONTEXT, HERE, PREVIOUS, graph, load, wire_rows

REAL, IDLE, TAIL = "real_time", "analytical_external_idle", "analytical_external_tail"
CLIENT_STEPS = ("http_offer", "wire_complete", "first_token", "terminal")
MATCH_SETTINGS = ("model_path", "model_checksum", "dtype", "kv_cache_dtype", "tp_size", "pp_size",
                  "attention_backend", "prefill_attention_backend", "decode_attention_backend",
                  "disable_overlap_schedule", "cuda_graph_backend_decode", "cuda_graph_backend_prefill",
                  "chunked_prefill_size", "context_length", "max_running_requests")
CAPACITY_EVENT = "osdi_natural_prefill_budget"
IDLE_EVENT = "osdi_natural_native_idle"
QUIESCENCE_EVENT = "rev15_quiescence"
QUIESCENCE_COMPONENTS = frozenset(("native_ack_count", "native_ongoing_write", "gpu_captures_pending",
                                   "cpu_jobs_pending", "raw_leases_active", "raw_reserved_bytes", "raw_waiters",
                                   "ssd_backup_queued", "ssd_backup_inflight", "ssd_prefetch_queued", "ssd_prefetch_inflight"))


def verify_windows(spec):
    group_a, group_b = (spec["cohorts"][key] for key in ("A", "B"))
    a, b = (set(group["root_release_offsets_ms"]) for group in (group_a, group_b))
    require(len(a) == len(b) == 3 and len(a & b) == 1 and next(iter(a & b)).startswith("44ed8")
            and a | b == set(spec["roots"]), "cohort or shared root identity drift")
    windows = {window["id"]: window for window in spec["union"]["windows"]}
    require(len(windows) == len(spec["union"]["windows"]) == 9, "frozen window count or dedup drift")
    by_group = {}
    owner = {node["id"]: root for root, row in spec["roots"].items() for node in row["nodes"]}
    for key, group in spec["cohorts"].items():
        for window in group["windows"]:
            window_id = window["id"]
            require(window == windows[window_id] and window_id == window["target"] and window_id not in by_group
                    and len(window["peers"]) == 2
                    and {owner[n] for n in [window_id, *window["peers"]]} == set(group["root_release_offsets_ms"]),
                    "reused or reordered source window " + window_id)
            by_group[window_id] = key
    require(by_group.keys() == windows.keys(), "unaccounted source window")
    return windows, by_group, sorted(a & b)


def timeline_events(trace, digest, spec, roots, nodes, owner, target):
    events = trace.events("sessions/client-timeline.jsonl", (
        "root_replay_start", "root_offer", "root_terminal", "node_release", "node_terminal", "analytical_tail_start",
        "analytical_idle_start", "real_time_resume", "all_terminal", "step_failed", *CLIENT_STEPS), None)
    report = trace.doc("sessions/task_results.json")
    [begin] = events["root_replay_start"]
    [finish] = events["all_terminal"]
    origin = begin["clock_ns"]
    require(not events["step_failed"] and begin["source_origin_ms"] == spec["union"]["source_origin_ms"]
            and begin["mode"] == "five_root_natural_union"
            and begin["contract_sha256"] == report["contract_sha256"] == digest
            and begin["wire_set_sha256"] == report["wire_set_sha256"] == spec["wire_set_sha256"]
            and report["clock_ns"] == origin and report["target_calls_completed"] == len(target)
            and report["expected_nodes"] == report["completed_nodes"] == len(nodes)
            and report["roots"].keys() == roots.keys() and all(finish[field] == value for field, value in report.items()),
            "incomplete replay or run joins a different frozen source")
    [tail] = events["analytical_tail_start"]
    tail_begin = report["analytical_tail_start_ns"]
    require(tail["logical_ns"] == tail_begin <= tail["monotonic_ns"] + tail["clock_shift_ns"]
            and tail["positive_http_terminals"] == len(target),
            "analytical tail lacks worker-drain or client-completion proof")
    starts = exact_index(events["node_release"], "key", nodes)
    ends = exact_index(events["node_terminal"], "key", nodes)
    offers = exact_index(events["root_offer"], "id", roots)
    final = exact_index(events["root_terminal"], "root", roots)
    http = {kind: exact_index(events[kind], "key", target) for kind in CLIENT_STEPS}
    phase_changes = audit_clock_phases(events, report, target, starts, ends, tail)
    phase_ns = [row[0] for row in phase_changes]

    def phase(event):
        i = bisect_right(phase_ns, event["monotonic_ns"]) - 1
        return phase_changes[i][1:]

    observed = defaultdict(dict)
    live = {}
    for key, node in nodes.items():
        start, end = starts[key], ends[key]
        require(start["root"] == end["root"] == owner[key] and start["kind"] == end["kind"] == node["kind"]
                and start["rid"] == node.get("rid")
                and start["source_start_ms"] == node["source_start_ms"]
                and end["source_end_ms"] == node["source_end_ms"]
                and start["source_floor_ms"] == node.get("absolute_floor_ms")
                and start["deps"] == [dict(edge, predecessor_completion_ns=ends[edge["id"]]["logical_ns"])
                                      for edge in node["deps"]]
                and start["logical_ns"] <= end["logical_ns"] and start["monotonic_ns"] <= end["monotonic_ns"],
                "node receipts do not bind frozen DAG " + key)
        for event in (start, end):
            mode, shift = phase(event)
            require(event["clock_mode"] == mode and event["clock_shift_ns"] == shift, "inconsistent clock phase " + key)
            if mode == REAL:
                require(event["logical_ns"] <= event["monotonic_ns"] + shift,
                        "unrecorded analytical clock shift " + key)
            else:
                require(node["kind"] != "target", "target work under analytical phase " + key)
        if start["clock_mode"] != REAL:
            require(start["logical_ns"] == start["due_ns"], "analytical external release added wall lag " + key)
        observed[owner[key]][key] = {"start_ns": start["logical_ns"], "end_ns": end["logical_ns"],
                                     "due_ns": start["due_ns"]}
        if node["kind"] != "target":
            require(end["end_monotonic_ns"] is None, "modelled call carries a GPU completion " + key)
            continue
        record = trace.doc("sessions/" + key + ".json")
        http_times = [http[k][key]["monotonic_ns"] for k in CLIENT_STEPS]
        transport = http["wire_complete"][key]["wire"]
        last_http = http["terminal"][key]
        require(all(http[k][key]["rid"] == node["rid"] for k in CLIENT_STEPS)
                and start["monotonic_ns"] <= http_times[0] <= record["wire_monotonic_ns"] <= http_times[1] <= http_times[2]
                and http_times[2] < record["end_monotonic_ns"] <= http_times[3] <= end["monotonic_ns"]
                and http["http_offer"][key]["input_tokens"] == node["input"]
                and transport["wire_start_monotonic_ns"] == record["wire_monotonic_ns"]
                and transport["wire_start_wall_ns"] == record["wire_wall_ns"] and transport["wire_drain_complete"]
                and start["clock_shift_ns"] == end["clock_shift_ns"]
                and end["end_monotonic_ns"] == record["end_monotonic_ns"] <= tail["monotonic_ns"]
                and end["logical_ns"] == end["end_monotonic_ns"] + end["clock_shift_ns"]
                and last_http["output_sha256"] == record["output_sha256"] and last_http["output_tokens"] == node["output"],
                "HTTP receipt does not bind actual target interval " + key)
        live[key] = record
    for root_id, root in roots.items():
        offer, row, closure = offers[root_id], report["roots"][root_id], final[root_id]
        intended = origin + spec["union"]["root_release_offsets_ms"][root_id] * MS
        terminal = ends[root["terminal_id"]]
        require((offer["clock_mode"], offer["clock_shift_ns"]) == phase(offer)
                and offer["logical_ns"] == offer["intended_monotonic_ns"] == intended
                and (offer["clock_mode"] != REAL or intended <= offer["monotonic_ns"] + offer["clock_shift_ns"])
                and offer["source_start_ms"] == root["source_start_ms"]
                and row["completed"] and row["root"] == root_id and row["offered_ns"] == intended
                and row["source_span_ms"] == root["source_span_ms"] and row["nodes_planned"] == len(root["nodes"])
                and row["logical_jct_ns"] == row["end_ns"] - intended and row["end_ns"] == terminal["logical_ns"]
                and row["analytical_terminal"] == (terminal["clock_mode"] == TAIL)
                and all(closure[field] == value for field, value in row.items()), "root accounting drift " + root_id)
    require(max(row["end_ns"] for row in report["roots"].values()) == report["logical_end_ns"]
            and report["actual_end_ns"] >= tail["monotonic_ns"], "duration clocks differ from observed endpoints")
    return report, tail, events["analytical_idle_start"], observed, live


def audit_clock_phases(events, report, target, starts, ends, tail):
    jumps = sorted(events["analytical_idle_start"], key=lambda row: row["monotonic_ns"])
    resumes = sorted(events["real_time_resume"], key=lambda row: row["monotonic_ns"])
    require(len(jumps) == len(resumes) == len(report["analytical_idle_intervals"]), "incomplete analytical idle phase")
    changes = [(report["clock_ns"], REAL, 0)]
    starts_physical = sorted(starts[key]["monotonic_ns"] for key in target)
    ends_physical = sorted(ends[key]["monotonic_ns"] for key in target)
    for jump, resume, stated in zip(jumps, resumes, report["analytical_idle_intervals"]):
        _, _, prior = changes[-1]
        at, after = jump["monotonic_ns"], resume["monotonic_ns"]
        shift = resume["clock_shift_ns"]
        next_key = resume["first_target_key"]
        completed = bisect_left(ends_physical, at)
        require(all(jump[field] == value for field, value in stated.items())
                and completed == bisect_left(starts_physical, at) == bisect_left(starts_physical, after)
                == jump["targets_completed"] and next_key in target and starts[next_key]["monotonic_ns"] >= after
                and starts[next_key]["due_ns"] == jump["to_logical_ns"] == resume["intended_target_logical_ns"]
                and changes[-1][0] <= at <= after <= tail["monotonic_ns"]
                and jump["prior_clock_shift_ns"] == resume["prior_clock_shift_ns"] == prior <= shift
                and jump["from_logical_ns"] <= at + prior < jump["to_logical_ns"]
                <= resume["logical_ns"] <= after + shift,
                "idle phase crossed a target stream or changed logical release")
        changes.extend(((at, IDLE, prior), (after, REAL, shift)))
    require(len(target) == bisect_left(ends_physical, tail["monotonic_ns"])
            and tail["clock_shift_ns"] == report["final_clock_shift_ns"] == changes[-1][2],
            "tail started before final real stream or clock did not close")
    changes.append((tail["monotonic_ns"], TAIL, tail["clock_shift_ns"]))
    return changes


def exact_index(rows, field, expected):
    index = {row[field]: row for row in rows}
    require(len(index) == len(rows) and index.keys() == expected.keys(), "missing, unexpected or repeated " + field)
    return index


def verify_idle_proofs(trace, tail, jumps, idle_rows, pid, cap):
    quiet_rows = trace.events("quiescence.jsonl", (QUIESCENCE_EVENT,), pid)[QUIESCENCE_EVENT]
    idle_by_time = {row["monotonic_ns"]: row for row in idle_rows}
    quiet_by_time = {row["time_unix"]: row for row in quiet_rows}
    for marker in [*jumps, tail]:
        proof = marker["physical_quiescence"]
        quiet, idle = proof["quiescence"], proof["scheduler_idle"]
        require(quiet_by_time.get(quiet["time_unix"]) == quiet and idle_by_time.get(idle["monotonic_ns"]) == idle
                and quiet["event"] == QUIESCENCE_EVENT and idle["event"] == IDLE_EVENT
                and quiet["pid"] == idle["pid"] == pid and quiet["mode"] == "GG" and quiet["server_running"]
                and idle["monotonic_ns"] <= marker["monotonic_ns"]
                and max(quiet["time_unix"], idle["time_unix"]) <= marker["wall_ns"] / 10**9
                and 0 <= idle["free_tokens"] + idle["full_evictable_tokens"] <= cap,
                "analytical clock receipt not backed by live worker logs")
        applicable = [row for row in quiet["components"].values() if row["applicable"]]
        require(QUIESCENCE_COMPONENTS <= {k for k, row in quiet["components"].items() if row["applicable"]}
                and all(row["known"] is True and row["count"] == 0 for row in applicable),
                "queuing/I/O/CUDA work could persist during logical clock jump")
        if marker is not tail:
            require(idle["cache_type"] == "UnifiedRadixCache" and idle["physical_cache_ttl"] is None
                    and 0 <= proof["ssd_allocated_bytes"] < proof["ssd_high_bytes"] == 40 * 1024**3,
                    "analytical idle jump could change the future cache")


def imports():
    sys.path.insert(0, str(PREVIOUS / "freeinference"))
    import audit_service
    sys.path.insert(0, str(PREVIOUS / "weka"))
    import audit_weka
    return audit_service, audit_weka


def audit(run, contract_path):
    require((run / "arm-drained").is_file(), "no drained natural service to audit " + str(run))
    old, w = imports()

    class Trace(w.p.Trace):
        def events(self, name, names, pid):
            if name == "host-compression.jsonl":
                names = (*names, CAPACITY_EVENT, IDLE_EVENT)
            return super().events(name, names, pid)

    trace = Trace(run)
    manifest = trace.doc("natural-contract.json")
    contract_path = contract_path or Path(manifest["input_contract"])
    spec, digest = load(contract_path)
    roots, nodes, owner, _, _ = g = graph(spec)
    targets, _ = wire_rows(spec, g, contract_path, old.token_sha, keep_bodies=False)
    windows, grouping, shared = verify_windows(spec)
    require(manifest["mode"] == "five_root_natural_union" and manifest["contract_sha256"] == digest
            and manifest["source_sha256"] == spec["source_sha256"] and manifest["wire_set_sha256"] == spec["wire_set_sha256"]
            and manifest["target_calls"] == len(targets) and manifest["native_context_tokens"] == CONTEXT,
            "source or runtime receipt binds mismatched contract")
    ready, variant, info = (trace.doc(name + ".json") for name in ("ready", "variant", "server-info"))
    profile, lifecycle, arena = w.resident_metadata(run, trace, info)
    arm = profile["mode"]
    require(arm in ("native", "keep", "promote") and profile["total_cap_equivalent_tokens"] == CAP
            and info["max_total_tokens"] == profile["native_cap_tokens"] == manifest["native_cap_tokens"]
            and (arm != "native" or profile["native_cap_tokens"] == CAP)
            and profile["worker_execution"] == "production-overlap-graphs-native-rows"
            and ready["gpu_uuid"] == manifest["gpu_uuid"] and info["context_length"] == CONTEXT
            and info["served_model_name"] == "Qwen/Qwen3.8-27B" and info["tp_size"] == info["pp_size"] == 1
            and info["max_running_requests"] == 64 and info["chunked_prefill_size"] == 4096
            and info["prefill_attention_backend"] == "fa3" and not info["disable_overlap_schedule"]
            and info["dtype"] in ("auto", "bfloat16") and info["kv_cache_dtype"] in ("auto", "bfloat16")
            and ready["admission"]["gpu_timing"] == "1" and ready["budget"]["budget_pass"]
            and ready["budget"]["mode"] == "GG" and variant["delivery"] == "grid"
            and variant["incremental_streaming_output"] and info["incremental_streaming_output"]
            and trace.doc("sse-probe/pass.json")["status"] == "PASS", "weakened native path or incorrect physical/runtime budget")
    for path, key in (("launch-sources/bench/observability/observe_weka.py", "weka_observation_sha256"),
                      ("launch-sources/bench/observability/observe_native_capacity.py", "native_capacity_observer_sha256"),
                      ("launch-sources/natural-schedule-policy.py", "native_policy_sha256")):
        require(old.file_hash(run / path) == variant[key], "native observation source drift " + path)
    report, tail, jumps, intervals, live = timeline_events(trace, digest, spec, roots, nodes, owner, targets)
    native, cuda, lookup, decode, host, telemetry = old.indexes(trace, ready["wave"]["pid"])
    verify_idle_proofs(trace, tail, jumps, host[IDLE_EVENT], ready["wave"]["pid"], profile["native_cap_tokens"])
    rids = {node["rid"]: key for key, node in targets.items()}
    gates = build_index(host[CAPACITY_EVENT], rids)
    outer = build_index(host["osdi_weka_native_admission"], rids)
    snapshots = host["osdi_weka_native_snapshot"]
    require(snapshots and all(0 <= row["free_tokens"] <= profile["native_cap_tokens"] for row in snapshots),
            "no actual worker-side availability observations")
    work = {}
    for key, node in targets.items():
        rec, rid = live[key], node["rid"]
        body = gzip.decompress((contract_path.parent / "wire" / (key + ".json.gz")).read_bytes())
        ids = json.loads(body)["input_ids"]
        text_digest = old.verify_sse(run / "sessions" / (key + ".sse"), node, rec)
        verified = old.verified_compute(w, node, rec, ids, old.page_chain(ids), native, cuda, lookup, decode, host,
                                        telemetry, lifecycle.get(rid, ()), arena)
        require(verified["gpu_prefill_steps"] > 0 and verified["request_inclusive_gpu_prefill_ms"] > 0
                and any(item.get("committed") is True and rec["wire_monotonic_ns"] <= item["monotonic_ns"]
                        <= verified["first_gpu_launch_ns"] for item in outer[rid]),
                "missing corresponding committed actual native scheduler admission " + key)
        flow = w.sse_stalls(rec, rec["wire_monotonic_ns"])
        first_proof = verified["first_tier_proof"]
        work[rid] = {"rid": rid, "key": key, "root": owner[key], "wire_ns": rec["wire_monotonic_ns"],
                     "end_ns": rec["end_monotonic_ns"], "first_token_ns": rec["first_token_monotonic_ns"],
                     "ttft_ns": rec["first_token_monotonic_ns"] - rec["wire_monotonic_ns"],
                     "jct_ns": rec["end_monotonic_ns"] - rec["wire_monotonic_ns"],
                     "full_flow_p95_gap_s": flow[0], "full_flow_max_gap_s": flow[1], "full_flow_stalls": flow[2],
                     "output_tokens": node["output"], "output_sha256": rec["output_sha256"],
                     "output_text_sha256": text_digest, "raw_sse_sha256": rec["response_sha256"],
                     "planned_input_ids_sha256": node["input_ids_sha256"], "planned_payload_sha256": node["payload_sha256"],
                     "gpu_prefill_steps": verified["gpu_prefill_steps"],
                     "request_inclusive_gpu_prefill_ms": verified["request_inclusive_gpu_prefill_ms"],
                     "first_gpu_launch_ns": verified["first_gpu_launch_ns"],
                     "wire_to_first_gpu_ns": verified["first_gpu_launch_ns"] - rec["wire_monotonic_ns"],
                     "first_endpoint": {"tier": first_proof["tier"], "digest": first_proof["digest"],
                                        "depth": verified["prefill_source_by_attempt"][0]["cached_start"]},
                     "actual_prefill_tokens": verified["observed_prefill_tokens"],
                     "retractions": verified["retractions"], "prefill_source_by_attempt": verified["prefill_source_by_attempt"]}
    root_results = {}
    for root_id, root in roots.items():
        keys = [key for key in targets if owner[key] == root_id]
        row = audit_graph(root_id, root, keys, report["roots"][root_id]["offered_ns"], intervals[root_id])
        row["source_span_ms"] = root["source_span_ms"]
        row["real_target_requests"] = len(keys)
        row["latest_real_target_terminal_ns"] = max(live[key]["end_monotonic_ns"] for key in keys)
        row["off_route_analytical_root_terminal"] = report["roots"][root_id]["analytical_terminal"]
        root_results[root_id] = row
    for rid, record in work.items():
        record["actual_native_budget_rejections"] = capacity_audit(record, gates[rid], outer[rid], work, profile["native_cap_tokens"])
        record["other_actual_uncommitted_no_token"] = other_native_no_token(outer[rid], record["actual_native_budget_rejections"])
        record["outer_no_token_after_commit"] = sum(row["decision"] == "NO_TOKEN" and row["committed"] for row in outer[rid])
        record["root_path"] = root_results[record["root"]]["window_paths"][record["key"]]
    all_output = sum(row["output_tokens"] for row in work.values())
    start_real = report["clock_ns"]
    first_end = max(r["end_ns"] for r in work.values())
    require(all_output == 204207, "actual output budget differs from frozen union")
    snapshots = sorted(snapshots, key=lambda row: row["monotonic_ns"])
    snapshot_index = ([row["monotonic_ns"] for row in snapshots], snapshots)
    observed_windows = {key: window_audit(window, grouping[key], work, rids, owner, root_results, snapshot_index)
                        for key, window in windows.items()}
    for root in root_results.values():
        del root["window_paths"]
    return {"status": "NATURAL_SINGLE_SERVICE_ACCOUNTING_PASS", "arm": arm,
            "source_sha256": spec["source_sha256"], "contract_sha256": digest, "wire_set_sha256": spec["wire_set_sha256"],
            "roots": root_results, "shared_roots": shared, "all_distinct_frozen_windows": len(windows),
            "real_gpu_requests": len(targets), "real_output_tokens": all_output,
            "modeled_external_requests": Counter(n["kind"] for n in nodes.values())["external"],
            "latest_real_client_completion_after_start_ns": first_end - start_real,
            "actual_client_elapsed_ns": report["actual_end_ns"] - start_real,
            "logical_client_elapsed_ns": report["logical_end_ns"] - start_real,
            "analytical_idle_gap_count": len(jumps), "analytical_idle_clock_shift_ns": report["final_clock_shift_ns"],
            "off_route_tail_drain": tail["physical_quiescence"],
            "runtime": {"gpu_uuid": ready["gpu_uuid"], "image": manifest["image"],
                        "source_manifest_sha256": manifest["source_manifest_sha256"], "model_config_sha256": manifest["model_config_sha256"],
                        "physical_hbm_token_equiv": profile["total_cap_equivalent_tokens"],
                        "native_hbm_slots": profile["native_cap_tokens"], "scheduled_model": {k: info[k] for k in MATCH_SETTINGS},
                        "host_budget": {k: ready["budget"][k] for k in old.HOST_FIELDS},
                        "replay_clients": {k: manifest[k] for k in ("weka_send_sha256", "http_response_sha256")}},
            "actual_native_rejected_requests": sum(bool(row["actual_native_budget_rejections"]) for row in work.values()),
            "other_uncommitted_no_token_requests": sum(bool(row["other_actual_uncommitted_no_token"]) for row in work.values()),
            "frozen_cohort_window_coverage": {cohort: {"total": sum(value == cohort for value in grouping.values()),
                "with_actual_native_budget_rejection": [key for key, window in observed_windows.items()
                    if window["cohort"] == cohort and window["actual_native_budget_rejections"]]}
                for cohort in spec["cohorts"]},
            "matched_service_pair": False, "windows": observed_windows, "requests": {row["key"]: row for row in work.values()},
            "receipt_sha256": trace.hashes}


def window_audit(window, group, work, rids, owner, roots, snapshot_index):
    calls = {key: work[rid] for rid, key in rids.items()}
    key = window["target"]
    target = calls[key]
    peers = [calls[peer] for peer in window["peers"]]
    at_wire = [row["key"] for row in peers if row["wire_ns"] <= target["wire_ns"] < row["end_ns"]]
    at_gpu = [row["key"] for row in peers if row["first_gpu_launch_ns"] <= target["first_gpu_launch_ns"] < row["end_ns"]]
    overlaps = {row["key"]: max(0, min(row["end_ns"], target["end_ns"]) - max(row["wire_ns"], target["wire_ns"]))
                for row in peers}
    near_launch = worker_snapshot(target, peers, snapshot_index)
    paths = roots[owner[key]]["window_paths"][key]
    return {"cohort": group, "source_window": window, "observed_peers_inflight_at_wire": at_wire,
            "observed_peers_started_gpu_and_inflight_at_target_gpu": at_gpu, "observed_client_overlap_ns": overlaps,
            "worker_sample_bound_to_target_prefill": near_launch,
            **paths, "actual_native_budget_rejections": target["actual_native_budget_rejections"],
            "other_actual_uncommitted_no_token": target["other_actual_uncommitted_no_token"],
            "actual_first_endpoint": target["first_endpoint"], "request_ttft_ns": target["ttft_ns"], "request_jct_ns": target["jct_ns"]}


def worker_snapshot(target, peers, index):
    times, rows = index
    launch = target["first_gpu_launch_ns"]
    # Only a dispatch whose observed issued list contains this target can confirm
    # same-worker concurrency at its prefill. A client stream can outlive execution.
    radius = 300 * MS
    nearby = rows[bisect_left(times, launch - radius):bisect_right(times, launch + radius)]
    matched = [row for row in nearby if row["sample_kind"] == "launch"
               and any(req["rid"] == target["rid"] for req in row["issued"])]
    if not matched:
        return None
    event = min(matched, key=lambda row: abs(row["monotonic_ns"] - launch))
    observed = {req["rid"]: req for req in event["active"] + event["issued"]}
    return {"sample_offset_from_gpu_ns": event["monotonic_ns"] - launch,
            "active_peer_flows": [{"key": peer["key"], "output_done": observed[peer["rid"]]["output_done"]}
                                  for peer in peers if peer["rid"] in observed
                                  and peer["wire_ns"] <= event["monotonic_ns"] < peer["end_ns"]],
            "free_tokens": event["free_tokens"], "evictable_tokens": event["evictable_tokens"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--contract", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        result = audit(args.run.resolve(), args.contract)
    except (OSError, ImportError, ValueError, AssertionError, KeyError, TypeError) as exc:
        result = {"status": "INFRASTRUCTURE_FAIL_CLOSED", "error": repr(exc)}
    encoded = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(encoded)
    else:
        print(encoded, end="")
    return 0 if result["status"] == "NATURAL_SINGLE_SERVICE_ACCOUNTING_PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
