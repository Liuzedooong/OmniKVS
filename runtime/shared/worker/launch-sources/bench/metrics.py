#!/usr/bin/env python3
"""Offline, mode-neutral benchmark audit. Missing evidence is unknown, never zero.

No hit-count or speedup gate is used for execution validity. All expected,
ready, dispatched, failed and censored requests are retained. The primary
latency cohort is fixed by the plan, not by completion or cache-hit outcome.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

SCHEMA = "osdi-bench-metrics-v1"


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def stats(values):
    vals = sorted(float(x) for x in values if number(x) and x >= 0)
    return {"n": len(vals), "mean": statistics.mean(vals) if vals else None,
            "p50": statistics.median(vals) if vals else None,
            "p95": vals[math.ceil(.95 * len(vals)) - 1] if vals else None,
            "max": vals[-1] if vals else None}


def _key(row):
    conv = row.get("conversation_id") or row.get("source_trace_id") or row.get("root")
    turn = row.get("turn_index", row.get("turn"))
    if conv is not None and turn is not None:
        return str(conv) + ":" + str(turn)
    return row.get("expected_rid") or row.get("rid") or row.get("stage")


def _ns(row):
    for key in ("wall_ns", "time_unix_ns", "start_ns"):
        if type(row.get(key)) is int:
            return row[key]
    for key in ("end_unix", "time_unix"):
        if number(row.get(key)):
            return round(row[key] * 1e9)
    return None


class Sources:
    def __init__(self, root):
        self.root, self.errors, self.fingerprints = Path(root), [], {}

    def read(self, name, jsonl=False):
        path = self.root / name
        if not path.is_file():
            self.fingerprints[name] = None
            return [] if jsonl else None
        raw = path.read_bytes()
        self.fingerprints[name] = hashlib.sha256(raw).hexdigest()
        if jsonl and raw and not raw.endswith(b"\n"):
            self.errors.append("truncated JSONL: " + name)
        try:
            return [json.loads(x) for x in raw.splitlines() if x.strip()] if jsonl else json.loads(raw)
        except (ValueError, UnicodeError) as exc:
            self.errors.append("invalid JSON: " + name + ": " + str(exc))
            return [] if jsonl else None


def _tier_dict(value):
    if not isinstance(value, dict):
        return None
    # The server extension calls the third tier either storage or ssd.
    result = {"device": value.get("device"), "host": value.get("host"),
              "storage": value.get("storage", value.get("ssd"))}
    return result if all(type(v) is int and v >= 0 for v in result.values()) else None


def cache_evidence(rid, terminal, telemetry, compressed_trace):
    """Adopted cache counts, not physical reads or lookup hits.

    Repeated chunked-prefill observations must not multiply cached tokens.
    Retraction makes the initial tier attribution unknown.
    """
    rows = (list(telemetry.get(rid, [])) if isinstance(telemetry, dict) else
            [(e, r) for e in telemetry if e.get("event") == "rev16_extend_submitted"
             for r in e.get("requests", []) if rid is not None and r.get("rid") == rid])
    rows.sort(key=lambda x: (_ns(x[0]) or 0))
    meta = _tier_dict((terminal or {}).get("cached_tokens_details"))
    tier, source, notes = None, None, []
    first = rows[0][1] if rows else None
    if first:
        values = {k: first.get("cached_" + k) for k in ("device", "host", "storage")}
        if (first.get("breakdown_computed") is True
                and all(r.get("retracted_stain") is False for _, r in rows)
                and all(type(v) is int and v >= 0 for v in values.values())
                and sum(values.values()) == first.get("cached_tokens")):
            tier, source = values, "rev16_first_submitted_extend"
        else:
            notes.append("scheduler cache breakdown incomplete, inconsistent or retracted")
    elif meta is not None:
        tier, source = meta, "response_cached_tokens_details"
    if tier is not None and meta is not None and tier != meta:
        notes.append("response and scheduler cache attribution disagree")
        tier, source = None, None
    lengths = [r.get("extend_tokens") for _, r in rows]
    computed = sum(lengths) if lengths and all(type(x) is int and x >= 0 for x in lengths) else None
    # Stronger identity evidence is separate from the server's adopted counters.
    def identity(e):
        return e.get("pid"), e.get("rid"), e.get("attempt_id"), e.get("anchor")
    if isinstance(compressed_trace, dict):
        done, representations = compressed_trace["done"], compressed_trace["representations"]
    else:
        done = {identity(e) for e in compressed_trace if e.get("event") == "rev15_restore_h2d_complete"}
        representations = {identity(e) for e in compressed_trace if e.get("event") == "rev15_restore_representation"}
    proof = None
    if tier and (tier["host"] or tier["storage"]):
        proof = any(None not in k and k[1] == rid and first is not None
                    and k[0] == rows[0][0].get("pid") and k[2] == first.get("attempt_id")
                    for k in done & representations) or None
    return {"adopted_tokens": tier, "source": source, "notes": notes,
            "submitted_prefill_tokens": computed, "restore_identity_verified": proof,
            "prefill_submission_count": len(rows) if telemetry else None,
            "queue_at_first_prefill": rows[0][0].get("queue_depth") if rows else None,
            "request_gpu_ms": None, "gpu_timing_status": "NOT_INSTRUMENTED"}


def counter_window(samples, start_ns, end_ns):
    """Use actual in-window counter samples; no interpolation or completed-token proxy."""
    by_metric = defaultdict(list)
    sample_errors = 0
    for row in samples:
        stamp = _ns(row)
        if stamp is None or not start_ns <= stamp <= end_ns:
            continue
        if row.get("error"):
            sample_errors += 1
        vals = defaultdict(list)
        for line in row.get("lines", []):
            try:
                name = line.split("{", 1)[0].split(" ", 1)[0]
                value = float(line.split()[-1])
                if not number(value) or value < 0:
                    continue
                labels = dict(re.findall(r'([a-zA-Z_][\w]*)="((?:[^"\\]|\\.)*)"', line))
                if name == "sglang:realtime_tokens_total":
                    name += ":" + labels.get("mode", "unknown")
                vals[name].append(value)
            except (ValueError, IndexError, AttributeError):
                continue
        for name, values in vals.items():
            by_metric[name].append((stamp, values[0] if len(values) == 1 else None))
    counters = {}
    for mode in ("decode", "prefill_compute", "prefill_cache"):
        values = sorted(by_metric.get("sglang:realtime_tokens_total:" + mode, []))
        valid = (len(values) >= 2 and all(v is not None for _, v in values)
                 and all(b[0] > a[0] and b[1] >= a[1] for a, b in zip(values, values[1:])))
        span = (values[-1][0] - values[0][0]) / 1e9 if len(values) >= 2 else None
        delta = values[-1][1] - values[0][1] if valid else None
        counters[mode] = {"status": "MEASURED" if valid else "UNKNOWN", "samples": len(values),
                          "tokens_delta": delta, "tokens_per_second": delta / span if valid and span else None,
                          "sample_span_s": span,
                          "window_coverage_fraction": span / ((end_ns-start_ns)/1e9) if span is not None and end_ns > start_ns else None,
                          "first_sample_ns": values[0][0] if values else None,
                          "last_sample_ns": values[-1][0] if values else None,
                          "reason": None if valid else "missing, ambiguous, reset or non-increasing-time counter series"}
    gauges = {}
    for name, key in (("queue", "sglang:num_queue_reqs"), ("running", "sglang:num_running_reqs")):
        vals = [v for _, v in by_metric.get(key, []) if v is not None]
        gauges[name] = {**stats(vals), "positive_fraction": sum(v > 0 for v in vals)/len(vals) if vals else None}
    return {"start_ns": start_ns, "end_ns": end_ns, "counters": counters,
            "gauges": gauges, "sampling_errors": sample_errors,
            "note": "Counter deltas use actual first-to-last in-window sample span; no completed-response output counting."}


def summarize_cohort(rows):
    successful = [r for r in rows if r["status"] == "success"]
    known = [r for r in rows if r["cache"]["adopted_tokens"] is not None]
    return {"cohort_size": len(rows), "outcomes": dict(Counter(r["status"] for r in rows)),
            "successful_requests": len(successful),
            "ttft_ms_success": stats(r["ttft_ms"] for r in successful),
            "ready_to_first_token_ms_success": stats(r["ready_to_first_token_ms"] for r in successful),
            "eligible_to_first_token_ms_success": stats(r.get("eligible_to_first_token_ms") for r in successful),
            "client_wait_ms": stats(r["client_wait_ms"] for r in rows),
            "eligible_to_dispatch_ms": stats(r.get("eligible_to_dispatch_ms") for r in rows),
            "experimental_phase_gate_wait_ms": stats(r.get("phase_gate_wait_ms") for r in rows),
            "tpot_ms_success": stats(r["tpot_ms"] for r in successful),
            "latency_missing_success": sum(r["ttft_ms"] is None for r in successful),
            "cache_known_requests": len(known), "cache_unknown_requests": len(rows)-len(known),
            "adopted_tokens_known_subset": {k: sum(r["cache"]["adopted_tokens"][k] for r in known) if known else None
                                            for k in ("device", "host", "storage")},
            "adopted_requests_known_subset": {k: sum(r["cache"]["adopted_tokens"][k] > 0 for r in known) if known else None
                                              for k in ("host", "storage")},
            "latency_scope": "Successful requests with observed latency; failures, timeouts and missing terminals remain in the fixed cohort denominator."}


def audit_run(run_dir, plan=None, expected_host_cap_bytes=None):
    src = Sources(run_dir)
    stored_plan = src.read("workload-plan.json") or src.read("short-plan.json") or {}
    # A normalized profile may be supplied alongside the per-run workload
    # plan. Preserve the latter's immutable cohort unless explicitly replaced.
    plan = {**stored_plan, **(plan or {})}
    events = src.read("workload-events.jsonl", True)
    telemetry = src.read("rev16-metrics.jsonl", True)
    compression = src.read("host-compression.jsonl", True)
    periodic = src.read("rev16-periodic-metrics.jsonl", True)
    controls = src.read("workload-control-history.jsonl", True)
    probe = src.read("probe-summary.json")
    client_end = src.read("client-end.json")
    runner_exit = src.read("exit")
    elapsed = src.read("elapsed.json")
    drain = src.read("background-drain.json")
    mode_check = src.read("mode-before-stop.json")
    mode_start = src.read("mode-startup.json")
    src.read("workload-manifest.json")
    if plan.get("manifest_sha256") and plan["manifest_sha256"] != src.fingerprints["workload-manifest.json"]:
        src.errors.append("workload manifest differs from recorded plan fingerprint")
    cache_index = defaultdict(list)
    for batch in telemetry:
        if batch.get("event") == "rev16_extend_submitted":
            for request in batch.get("requests", []):
                cache_index[request.get("rid")].append((batch, request))
    restore_index = {"done": set(), "representations": set()}
    for row in compression:
        event = row.get("event")
        if event in ("rev15_restore_h2d_complete", "rev15_restore_representation"):
            name = "done" if event == "rev15_restore_h2d_complete" else "representations"
            restore_index[name].add(tuple(row.get(k) for k in ("pid", "rid", "attempt_id", "anchor")))
    grouped = defaultdict(list)
    for row in events:
        if row.get("event", "").startswith("request_"):
            key = _key(row)
            if key is None:
                src.errors.append("request event missing stable identity")
            else:
                grouped[key].append(row)
    # The legacy S probe has no first-content timestamps. Preserve that fact.
    if not events:
        for row in src.read("short-records.jsonl", True):
            grouped[_key(row)].append({**row, "event": "request_terminal"})
    expected = {}
    for row in plan.get("expected_requests", []):
        key = _key(row)
        if key:
            expected[key] = row
            grouped[key]
    if not expected and plan.get("target_roots"):
        turn = plan.get("target_turn_index", plan.get("config", {}).get("warm_turns", 2))
        for root in plan["target_roots"]:
            key = str(root) + ":" + str(turn)
            expected[key] = {"root": root, "turn": turn, "role": "target"}
            grouped[key]
    if not expected and plan.get("stages"):
        for row in plan["stages"]:
            stage = row.get("stage")
            if stage and "revisit" in stage:
                expected[stage] = {"stage": stage, "role": "target"}
                grouped[stage]
    requests = []
    for key, rows in sorted(grouped.items()):
        terminals = [r for r in rows if r.get("event") == "request_terminal"]
        dispatches = [r for r in rows if r.get("event") == "request_dispatch"]
        eligible_rows = [r for r in rows if r.get("event") == "request_eligible"]
        eligible = min(eligible_rows, key=lambda r: _ns(r) or 0) if eligible_rows else {}
        terminals.sort(key=lambda r: _ns(r) or 0)
        terminal = terminals[-1] if terminals else {}
        dispatch = dispatches[0] if dispatches else {}
        exemplar = terminal or dispatch or (rows[0] if rows else expected.get(key, {}))
        if len(terminals) > 1 or len(dispatches) > 1:
            src.errors.append("duplicate dispatch/terminal: " + key)
        names = {r.get("event") for r in rows}
        status = terminal.get("status") if terminal else (
            "exception" if "request_exception" in names else "censored_before_dispatch" if any("censored" in str(n) for n in names)
            else "unfinished" if dispatches else "ready_not_dispatched" if rows else "not_observed")
        rid = terminal.get("server_rid") or terminal.get("rid") or exemplar.get("expected_rid")
        if terminal.get("server_rid") and terminal.get("expected_rid") and terminal["server_rid"] != terminal["expected_rid"]:
            src.errors.append("response RID mismatch: " + key)
        first, start, last = (terminal.get(k) for k in ("first_content_perf_ns", "request_start_perf_ns", "last_content_perf_ns"))
        ttft = (first-start)/1e6 if all(type(v) is int for v in (first, start)) and first >= start else None
        usage = terminal.get("usage") or {}
        count = usage.get("completion_tokens")
        tpot = ((last-first)/1e6/(count-1) if all(type(v) is int for v in (last, first, count))
                and count > 1 and last > first and terminal.get("content_chunks", 0) > 1 else None)
        def ms(field):
            value = terminal.get(field, dispatch.get(field))
            return value/1e6 if number(value) and value >= 0 else None
        exp = expected.get(key)
        if exp and terminal:
            for declared, observed in (("budget", "output_budget"), ("outer", "source_outer_idx")):
                if exp.get(declared) is not None and terminal.get(observed) != exp[declared]:
                    src.errors.append("request differs from declared " + declared + ": " + key)
        fixed_target = bool(exp and exp.get("role", exp.get("group", "target")) == "target")
        if plan.get("primary_rule") == "all_requests_eligible_during_measurement":
            is_primary = any(r.get("phase") == "measure" for r in eligible_rows)
        else:
            is_primary = fixed_target if expected else (
                exemplar.get("group") == "target" and exemplar.get("turn_index", -1) >= 2)
        eligible_ns = terminal.get("eligible_ready_wall_ns", dispatch.get("eligible_ready_wall_ns", eligible.get("eligible_ready_wall_ns")))
        start_wall = terminal.get("request_start_ns")
        first_wall = start_wall + first - start if all(type(v) is int for v in (start_wall, first, start)) else None
        dispatched_ns = terminal.get("dispatch_wall_ns", _ns(dispatch))
        eligible_ttft = (first_wall-eligible_ns)/1e6 if all(type(v) is int for v in (first_wall, eligible_ns)) and first_wall >= eligible_ns else None
        eligible_dispatch = (dispatched_ns-eligible_ns)/1e6 if all(type(v) is int for v in (dispatched_ns, eligible_ns)) and dispatched_ns >= eligible_ns else None
        requests.append({"key": key, "rid": rid, "root": exemplar.get("source_trace_id", exemplar.get("root")),
                         "group": exemplar.get("group", (exp or {}).get("role")), "primary": is_primary,
                         "fixed_target": fixed_target, "status": status or "unknown", "expected": exp,
                         "phase": eligible.get("phase_label", dispatch.get("phase_label", dispatch.get("phase"))),
                         "ready_ns": terminal.get("ready_wall_ns", dispatch.get("ready_wall_ns")),
                         "eligible_ns": eligible_ns, "eligible_to_first_token_ms": eligible_ttft,
                         "eligible_to_dispatch_ms": eligible_dispatch, "phase_gate_wait_ms": ms("phase_gate_wait_ns"),
                         "start_ns": terminal.get("request_start_ns", terminal.get("start_ns", _ns(dispatch))),
                         "end_ns": terminal.get("request_end_ns", terminal.get("end_ns")),
                         "ttft_ms": ttft, "tpot_ms": tpot, "ready_to_first_token_ms": ms("ready_to_first_token_ns"),
                         "client_wait_ms": ms("client_wait_ns"), "prompt_tokens": usage.get("prompt_tokens"),
                         "completion_tokens": count, "payload_sha256": terminal.get("payload_sha256", terminal.get("request_sha256")),
                         "cache": cache_evidence(rid, terminal, cache_index, restore_index)})
    primary = [r for r in requests if r["primary"]]
    fixed_targets = [r for r in requests if r["fixed_target"]]
    windows = []
    sorted_controls = sorted([r for r in controls if type(_ns(r)) is int], key=_ns)
    for left, right in zip(sorted_controls, sorted_controls[1:]):
        if left.get("phase") in ("target", "measure") and _ns(right) > _ns(left):
            windows.append({"phase": left.get("phase_label") or left["phase"],
                            **counter_window(periodic, _ns(left), _ns(right))})
    verified = [e for e in compression if e.get("event") == "rev15_runtime_verified"]
    mode = verified[0].get("mode") if len(verified) == 1 else (mode_start or {}).get("mode")
    budgets = [e for e in compression if e.get("event") == "rev15_cache_budget_verified"]
    budget = budgets[0] if len(budgets) == 1 else None
    budget_ok = None
    if budget:
        cap, used = budget.get("host_total_cap_bytes"), budget.get("cache_data_and_reservations_bytes")
        if type(cap) is int and type(used) is int:
            budget_ok = cap > 0 and 0 <= used <= cap and budget.get("budget_pass") is True
            if expected_host_cap_bytes is not None:
                budget_ok = budget_ok and cap == expected_host_cap_bytes
    checks = {"event_integrity": not src.errors,
              "request_evidence_present": bool(events or requests),
              "mode_verified": len(verified) == 1,
              "host_budget": budget_ok,
              "probe_protocol_completed": (probe.get("status") == "PASS") if probe else None,
              "client_exit": (client_end.get("probe_returncode") == 0 and client_end.get("probe_timed_out") is False) if client_end else None,
              "runner_exit": runner_exit == 0 if type(runner_exit) is int else None,
              "hard_deadline": elapsed.get("deadline_met") if isinstance(elapsed, dict) else None,
              "final_mode_audit": (mode_check.get("status") == "PASS") if mode_check else None,
              "background_drain": (drain.get("status") == "PASS") if drain else None}
    observer_errors = [e for e in events + telemetry + compression if "observation_error" in e.get("event", "") or e.get("event") == "observer_error"]
    if observer_errors:
        checks["event_integrity"] = False
        src.errors.append("observer errors: " + str(len(observer_errors)))
    status = "FAIL" if False in checks.values() else "UNKNOWN" if None in checks.values() else "PASS"
    summary = summarize_cohort(primary)
    fixed_summary = summarize_cohort(fixed_targets)
    recorded_finite_cohort = (probe or {}).get("finite_cohort")
    if isinstance(recorded_finite_cohort, dict):
        finite_cohort = dict(recorded_finite_cohort)
        finite_cohort.setdefault("recording_status", "recorded")
    else:
        finite_cohort = {"recording_status": "not_recorded",
                         "scope": "No finite-cohort summary recorded in probe-summary.json; no makespan or drain interval inferred."}
    workload_kind = (plan.get("config", {}).get("kind") or plan.get("kind")
                     or plan.get("workload", {}).get("kind"))
    if workload_kind is None and plan.get("primary_rule") == "all_requests_eligible_during_measurement":
        workload_kind = "continuous"
    # Older revisit probes emitted False simply because config.phases was
    # absent. A phase schedule is only a qualification for continuous runs.
    # Keep the original value visible without rewriting the source artifact.
    recorded_phase_coverage = (probe or {}).get("phase_schedule_complete")
    phase_applicable = workload_kind == "continuous"
    phase_coverage = recorded_phase_coverage if phase_applicable else None
    if phase_applicable:
        from dynamic_audit import audit_dynamic
        dynamic_qualification = audit_dynamic(run_dir, config=plan.get("config", plan.get("workload", plan)))
    else:
        dynamic_qualification = {"status": "NOT_APPLICABLE", "reason": "This is not a dynamic continuous workload."}
    coverage = {"status": "MEASURED" if fixed_targets and fixed_summary["cache_unknown_requests"] == 0 and phase_coverage is not False else "PARTIAL_OR_UNKNOWN",
                "protocol_completed": (probe.get("status") == "PASS") if probe else None,
                "protocol_failure_kind": (probe or {}).get("failure_kind"),
                "protocol_failure": (probe or {}).get("failure"),
                "phase_schedule_applicable": phase_applicable,
                "recorded_phase_schedule_complete": recorded_phase_coverage,
                "phase_schedule_complete": phase_coverage,
                "completed_phase_labels": (probe or {}).get("completed_phase_labels"),
                "phase_elapsed_s": (probe or {}).get("phase_elapsed_s", (probe or {}).get("phase_elapsed")),
                "scope": "predeclared fixed revisit targets; continuous later requests remain in performance.primary",
                "fixed_target_count": len(fixed_targets), "observed_target_count": sum(r["status"] != "not_observed" for r in fixed_targets),
                "host_adopted_requests": fixed_summary["adopted_requests_known_subset"]["host"],
                "ssd_adopted_requests": fixed_summary["adopted_requests_known_subset"]["storage"],
                "adopted_tokens_known_subset": fixed_summary["adopted_tokens_known_subset"],
                "cache_unknown_requests": fixed_summary["cache_unknown_requests"],
                "eligibility_rule": "No codec-specific hit minimum. Host hits may legitimately avoid SSD; no gain is required."}
    return {"schema": SCHEMA, "run_dir": str(Path(run_dir).resolve()), "mode": mode,
            "execution_validity": {"status": status, "valid": True if status == "PASS" else False if status == "FAIL" else None,
                                   "checks": checks, "errors": src.errors, "observed_budget": budget,
                                   "expected_host_cap_bytes": expected_host_cap_bytes, "probe_status": (probe or {}).get("status"),
                                   "probe_failure_kind": (probe or {}).get("failure_kind"),
                                   "client_end": client_end, "runner_exit": runner_exit,
                                   "note": "A protocol/coverage timeout is retained separately from infrastructure failure. Individual measured request failures and negative gains do not fail these execution checks."},
            "coverage": coverage, "dynamic_qualification": dynamic_qualification,
            "performance": {"primary": summary, "all_observed": summarize_cohort(requests),
                "finite_cohort": finite_cohort,
                "primary_rule": plan.get("primary_rule", "fixed_expected_targets"),
                "arrival_phase_cohorts": {phase: summarize_cohort([r for r in primary if r["phase"] == phase])
                                          for phase in sorted({r["phase"] for r in primary if r["phase"] is not None})},
                "phase_windows": windows, "request_gpu_timing": "NOT_INSTRUMENTED",
                "notes": ["Avg TTFT is the mean of all observed successful requests in the predeclared cohort, with missing/failed counts alongside.",
                          "No completed-output-token throughput is reported. Failed and unfinished requests are retained.",
                          "Finite-cohort makespan and child-drain/export intervals are copied from the probe when recorded; finite-window token rate is not steady-state throughput.",
                          "eligible-to-first-token includes HTTP/client-credit waiting but excludes the explicit experimental warm/pressure gate; dependency-ready-to-first-token is retained separately.",
                          "Cache adoption is server evidence; it does not by itself prove every dependency's physical lifecycle or model quality."]},
            "requests": requests, "input_sha256": src.fingerprints}


def compare_runs(candidate, reference):
    """All-cohort summaries are primary; matched successful requests are supplementary."""
    a = {r["key"]: r for r in candidate["requests"] if r["primary"]}
    b = {r["key"]: r for r in reference["requests"] if r["primary"]}
    matched = [k for k in a.keys() & b.keys() if a[k]["status"] == b[k]["status"] == "success"
               and a[k]["payload_sha256"] is not None and a[k]["payload_sha256"] == b[k]["payload_sha256"]]
    return {"candidate": candidate["run_dir"], "reference": reference["run_dir"],
            "same_declared_cohort": set(a) == set(b),
            "primary_all_cohorts": {"candidate": candidate["performance"]["primary"], "reference": reference["performance"]["primary"]},
            "matched_success_supplement_only": {"keys": sorted(matched), "count": len(matched),
                "candidate_ttft_ms": stats(a[k]["ttft_ms"] for k in matched),
                "reference_ttft_ms": stats(b[k]["ttft_ms"] for k in matched)},
            "note": "A matched-success subset is never used to exclude failures or to decide experiment validity."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--expected-host-cap-bytes", type=int)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text()) if args.plan else None
    result = audit_run(args.run_dir, plan, args.expected_host_cap_bytes)
    if args.reference:
        ref = audit_run(args.reference, plan, args.expected_host_cap_bytes)
        result = {"candidate": result, "reference": ref, "comparison": compare_runs(result, ref)}
    text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(text)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
