"""Offline qualification of a declared low/high/low replay, without speedup gates.

The four verdicts deliberately answer different questions. A timer transition
does not prove admission, server pressure, or repeated use of restored cache.
All phase attribution below uses observation/completion wall time, never the
phase label retained from a request's earlier eligibility event.

Run as ``python bench/dynamic_audit.py RUN_DIR`` or call ``audit_dynamic``.
The function is read-only and uses only the Python standard library.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

NS = 1_000_000_000
PARTS = ("protocol", "admission", "server_pressure", "reuse")


def _ns(row):
    for key in ("wall_ns", "time_unix_ns"):
        if type(row.get(key)) is int:
            return row[key]
    for key in ("end_unix", "time_unix"):
        value = row.get(key)
        if type(value) in (float, int) and math.isfinite(value):
            return round(value * NS)
    return None


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _status(checks):
    states = [x["status"] for x in checks.values()]
    return "FAIL" if "FAIL" in states else "UNKNOWN" if "UNKNOWN" in states else "PASS"


def _check(status, **evidence):
    return {"status": status, **evidence}


def _part(checks, **evidence):
    return {"status": _status(checks), "checks": checks, **evidence}


def _summary(values):
    return {"samples": len(values), "mean": sum(values) / len(values) if values else None,
            "peak": max(values) if values else None,
            "positive_fraction": sum(v > 0 for v in values) / len(values) if values else None}


class _Sources:
    def __init__(self, root):
        self.root, self.info = root, {}

    def read(self, name, lines=False):
        path = self.root / name
        info = {"path": str(path), "present": path.is_file(), "errors": []}
        self.info[name] = info
        if not info["present"]:
            return [] if lines else {}
        try:
            raw = path.read_bytes()
            info.update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            if not lines:
                value = json.loads(raw)
                if not isinstance(value, dict):
                    raise ValueError("expected JSON object")
                return value
            rows = []
            for index, line in enumerate(raw.splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("expected JSON object")
                    rows.append(row)
                except (ValueError, UnicodeDecodeError) as exc:
                    info["errors"].append({"line": index, "error": str(exc)})
            info["rows"] = len(rows)
            return rows
        except (OSError, ValueError, UnicodeDecodeError) as exc:
            info["errors"].append({"error": str(exc)})
            return [] if lines else {}

    def good(self, name):
        row = self.info[name]
        return row["present"] and not row["errors"]


def _root(row):
    return row.get("source_trace_id", row.get("root"))


def _main(row):
    # Do not turn a child into a main task just because its source root matches.
    return row.get("source_kind") == "weka_main" or row.get("main") is True


def _key(row):
    conv, turn = row.get("conversation_id"), row.get("turn_index")
    return (conv, turn) if isinstance(conv, str) and type(turn) is int else None


def _end(row):
    if type(row.get("request_end_ns")) is int:
        return row["request_end_ns"]
    vals = [row.get(k) for k in ("request_start_ns", "request_start_perf_ns", "request_end_perf_ns")]
    return vals[0] + vals[2] - vals[1] if all(type(v) is int for v in vals) else None


def _phase_at(stamp, phases):
    if stamp is None:
        return None
    return next((p["label"] for p in phases if p.get("start_ns") is not None
                 and p.get("end_ns") is not None and p["start_ns"] <= stamp < p["end_ns"]), None)


def _segments(intervals, start, end):
    changes = defaultdict(int)
    changes[start] = changes[end] = 0
    for left, right in intervals:
        left, right = max(start, left), min(end, right)
        if right > left:
            changes[left] += 1
            changes[right] -= 1
    count, previous, out = 0, start, []
    for stamp in sorted(changes):
        if stamp > previous:
            out.append((previous, stamp, count))
        count += changes[stamp]
        previous = stamp
    return out


def _runs(segments, predicate):
    out = []
    for left, right, count in segments:
        if not predicate(count):
            continue
        if out and out[-1][1] == left:
            out[-1] = (out[-1][0], right)
        else:
            out.append((left, right))
    return out


def _occupancy(segments, cap):
    duration = sum(b - a for a, b, _ in segments)
    above = _runs(segments, lambda n: n > cap)
    return {"time_weighted_mean": sum((b-a)*n for a, b, n in segments) / duration if duration else None,
            "peak": max((n for _, _, n in segments), default=None),
            "above_low_cap_cumulative_seconds": sum(b-a for a, b in above) / NS,
            "above_low_cap_longest_seconds": max((b-a for a, b in above), default=0) / NS}


def _schedule(config, controls, events, plan, probe, sources):
    planned = config["phases"]
    timed = sorted([r for r in controls if _ns(r) is not None], key=_ns)
    measured = [r for r in timed if r.get("phase") == "measure"]
    phases, checks = [], {}
    labels = [r.get("phase_label") for r in measured]
    stopped = any(r.get("phase") == "stop" for r in timed)
    valid_source = sources.good("workload-control-history.jsonl") and len(timed) == len(controls)
    checks["control_history_readable"] = _check("PASS" if valid_source else "UNKNOWN")
    checks["ordered_phase_labels"] = _check(
        "PASS" if labels == [p["label"] for p in planned] else "FAIL" if stopped else "UNKNOWN",
        expected=[p["label"] for p in planned], observed=labels)
    by_label = defaultdict(list)
    for index, row in enumerate(timed):
        if row.get("phase") != "measure":
            continue
        following = timed[index+1] if index+1 < len(timed) else None
        by_label[row.get("phase_label")].append((row, following))
    caps, durations, clocks = [], [], []
    for want in planned:
        matches = by_label[want["label"]]
        phase = {"label": want["label"], "planned_seconds": want["seconds"],
                 "inflight_cap": want["inflight_cap"], "start_ns": None, "end_ns": None,
                 "actual_seconds": None}
        if len(matches) == 1:
            row, following = matches[0]
            phase["start_ns"] = _ns(row)
            phase["end_ns"] = _ns(following) if following else None
            caps.append(row.get("inflight_cap") == want["inflight_cap"])
            if following:
                wall_seconds = (_ns(following) - _ns(row)) / NS
                mono = [r.get("monotonic_ns") for r in (row, following)]
                seconds = (mono[1]-mono[0]) / NS if all(type(v) is int for v in mono) else wall_seconds
                phase.update(actual_seconds=seconds, wall_seconds=wall_seconds)
                # replay.py polls its fixed schedule every 0.2 seconds. This
                # bounds scheduling jitter, not request timestamp uncertainty.
                durations.append(seconds > 0 and abs(seconds-want["seconds"]) <= 1.0)
                clocks.append(abs(wall_seconds-seconds) <= config["dynamic_qualification"]["timestamp_tolerance_ms"] / 1000
                              if all(type(v) is int for v in mono) else None)
        phases.append(phase)
    checks["declared_caps"] = _check("PASS" if len(caps) == len(planned) and all(caps)
                                     else "FAIL" if caps and not all(caps) else "UNKNOWN")
    checks["phase_durations"] = _check("PASS" if len(durations) == len(planned) and all(durations)
                                       else "FAIL" if durations and not all(durations) else "UNKNOWN",
                                       schedule_poll_tolerance_seconds=1.0)
    checks["wall_monotonic_consistency"] = _check("PASS" if len(clocks) == len(planned) and all(v is True for v in clocks)
                                                  else "UNKNOWN", note="Wall time bins requests and server observations.")
    completed = any(r.get("phase") == "stop" and r.get("reason") == "predeclared phase schedule complete" for r in timed)
    checks["scheduled_stop"] = _check("PASS" if completed else "FAIL" if stopped else "UNKNOWN")
    if probe.get("phase_schedule_complete") is False or probe.get("failure_kind"):
        checks["probe_summary"] = _check("FAIL", failure_kind=probe.get("failure_kind"),
                                          phase_schedule_complete=probe.get("phase_schedule_complete"))
    roots = plan.get("target_roots")
    start = phases[0]["start_ns"]
    warm = {(r, t): None for r in roots or [] for t in (0, 1)}
    for row in events:
        key = (_root(row), row.get("turn_index"))
        if row.get("event") == "request_terminal" and _main(row) and key in warm:
            stamp = _end(row)
            if stamp is not None and start is not None and stamp <= start:
                warm[key] = row.get("status") == "success"
    checks["fixed_warm_prerequisites"] = _check(
        "FAIL" if any(v is False for v in warm.values()) else "PASS" if warm and all(v is True for v in warm.values()) else "UNKNOWN",
        expected=len(warm), completed_success=sum(v is True for v in warm.values()),
        missing=[{"root": r, "turn": t} for (r, t), v in warm.items() if v is None])
    checks["client_events_readable"] = _check("PASS" if sources.good("workload-events.jsonl") else "UNKNOWN")
    if any(r.get("event") == "observer_error" for r in events):
        checks["client_observer"] = _check("UNKNOWN", reason="client observer_error was recorded")
    return phases, _part(checks)


def _requests(events, tolerance_ns):
    by_rid, key_to_rid = defaultdict(lambda: defaultdict(list)), {}
    issues, duplicate_rids = [], []
    for row in events:
        if row.get("event") not in ("request_dispatch", "request_terminal", "request_exception"):
            continue
        rid = row.get("expected_rid") or row.get("server_rid")
        if not isinstance(rid, str) or not rid:
            issues.append("request event lacks RID")
            continue
        by_rid[rid][row["event"]].append(row)
        key = _key(row)
        if key is not None:
            if key in key_to_rid and key_to_rid[key] != rid:
                issues.append("conversation/turn maps to multiple RIDs: " + repr(key))
            else:
                key_to_rid[key] = rid
    requests = {}
    for rid, kinds in by_rid.items():
        dispatches, terminals, exceptions = [kinds[k] for k in ("request_dispatch", "request_terminal", "request_exception")]
        if any(len(rows) > 1 for rows in (dispatches, terminals)):
            duplicate_rids.append(rid)
        if not dispatches:
            if terminals:
                issues.append("terminal without dispatch: " + rid)
            # Cancellation before admission emits an exception without a dispatch.
            continue
        dispatch, terminal = dispatches[0], terminals[0] if terminals else None
        identity = lambda r: (_root(r), r.get("source_kind"), r.get("conversation_id"),
                              r.get("turn_index"), r.get("source_outer_idx"), r.get("source_inner_idx"))
        if any(identity(row) != identity(dispatch) for row in terminals + exceptions):
            issues.append("dispatch and terminal/exception source identities disagree: " + rid)
        if terminal and terminal.get("server_rid") is not None and terminal["server_rid"] != rid:
            issues.append("response server RID differs from dispatched RID: " + rid)
        start = _ns(dispatch)
        if terminal and type(terminal.get("dispatch_wall_ns")) is int:
            actual = terminal["dispatch_wall_ns"]
            if start is not None and abs(actual-start) > tolerance_ns:
                issues.append("dispatch observation lag exceeds tolerance: " + rid)
            start = actual
        end, end_upper, end_source = None, None, "missing_terminal"
        if terminal:
            end, end_upper, end_source = _end(terminal), _ns(terminal), "request_end_ns"
            if end is None:
                end_source = "terminal_timestamp_missing"
        elif exceptions:
            end = end_upper = _ns(exceptions[0])
            end_source = "exception_observation"
        if (terminal or exceptions) and end_upper is None:
            issues.append("terminal/exception observation timestamp missing: " + rid)
        if start is not None and end_upper is not None and end_upper < start:
            issues.append("terminal/exception observation precedes dispatch: " + rid)
        if start is None or (end is not None and end < start):
            issues.append("invalid request interval: " + rid)
            end = None
        if end is not None and end_upper is not None and end > end_upper+tolerance_ns:
            issues.append("request end follows terminal observation: " + rid)
        requests[rid] = {"rid": rid, "dispatch": dispatch, "terminal": terminal,
                         "start_ns": start, "end_ns": end, "end_upper_ns": end_upper,
                         "end_source": end_source, "root": _root(dispatch), "main": _main(dispatch),
                         "turn": dispatch.get("turn_index"), "key": _key(dispatch)}
    return requests, key_to_rid, issues, duplicate_rids


def _admission(phases, requests, events, q, readable, interval_issues, duplicate_rids, phase_time_status="PASS"):
    low_cap = next(p["inflight_cap"] for p in phases if p["label"] == q["low_phases"][0])
    start, end = phases[0]["start_ns"], phases[-1]["end_ns"]
    checks, unknown, violations, mismatches = {}, [], [], []
    relevant = [r for r in requests.values() if r["start_ns"] is not None and r["start_ns"] < end
                and (r["end_ns"] is None or r["end_ns"] > start)]
    complete = [(r["start_ns"], r["end_ns"]) for r in relevant if r["end_ns"] is not None]
    upper = [(r["start_ns"], r["end_ns"] if r["end_ns"] is not None else r["end_upper_ns"] or end)
             for r in relevant]
    missing = [r["rid"] for r in relevant if r["end_ns"] is None]
    tolerance = round(q["timestamp_tolerance_ms"] * 1_000_000)
    for request in relevant:
        stamp, row = request["start_ns"], request["dispatch"]
        label = _phase_at(stamp, phases)
        if label is None:
            continue
        cap, occupancy = row.get("admission_cap"), row.get("admission_occupancy")
        if type(cap) is not int or type(occupancy) is not int or cap <= 0 or occupancy <= 0:
            unknown.append(request["rid"])
            continue
        if occupancy > cap:
            violations.append({"rid": request["rid"], "cap": cap, "occupancy": occupancy})
        allowed = {p["inflight_cap"] for p in phases if p["start_ns"]-tolerance <= stamp <= p["end_ns"]+tolerance}
        if cap not in allowed:
            violations.append({"rid": request["rid"], "declared_phase_cap": sorted(allowed), "dispatch_cap": cap})
        # The ledger acquires before dispatch is logged and releases before the
        # terminal record is emitted. Bound possible credit occupancy; comparing
        # terminal event time as an exact HTTP end creates false cap violations.
        lower, possible = 1, 1
        for other in relevant:
            if other is request:
                continue
            if other["start_ns"] < stamp-tolerance and other["end_ns"] is not None and other["end_ns"] > stamp+tolerance:
                lower += 1
            upper_end = other["end_upper_ns"] if other["end_upper_ns"] is not None else other["end_ns"]
            if other["start_ns"] <= stamp+tolerance and (upper_end is None or upper_end >= stamp-tolerance):
                possible += 1
        if not lower <= occupancy <= possible:
            mismatches.append({"rid": request["rid"], "reported_occupancy": occupancy,
                               "possible_occupancy_min": lower, "possible_occupancy_max": possible})
    integrity = "FAIL" if duplicate_rids else "UNKNOWN" if interval_issues or not readable else "PASS"
    checks["event_intervals"] = _check(integrity, issues=interval_issues, duplicate_rids=duplicate_rids,
                                       scope="Interval identity, timestamps and source readability; completeness is separate.")
    checks["event_interval_completeness"] = _check("UNKNOWN" if missing or not readable else "PASS",
        qualification_gate=False, missing_terminal_rids=missing,
        unknown_ends=[{"rid": r["rid"], "start_ns": r["start_ns"], "end_upper_ns": r["end_upper_ns"],
                       "end_source": r["end_source"]} for r in relevant if r["end_ns"] is None],
        note="Unknown ends remain unknown. Qualification may pass only when bounds prove its inequalities for every compatible completion.")
    checks["phase_time_integrity"] = _check(phase_time_status)
    checks["dispatch_cap_compliance"] = _check("FAIL" if violations else "UNKNOWN" if unknown else "PASS",
                                               violations=violations, missing_snapshot_rids=unknown,
                                               note="Old inflight work may exceed the new low cap while it drains; only new admissions are capped.")
    checks["occupancy_snapshot_crosscheck"] = _check("UNKNOWN" if mismatches or unknown else "PASS",
                                                    mismatches=mismatches, timestamp_tolerance_ms=q["timestamp_tolerance_ms"])
    bounds_valid = (integrity == "PASS" and phase_time_status == "PASS"
                    and checks["dispatch_cap_compliance"]["status"] == "PASS"
                    and checks["occupancy_snapshot_crosscheck"]["status"] == "PASS")
    segments, upper_segments = {}, {}
    for phase in phases:
        seg = _segments(complete, phase["start_ns"], phase["end_ns"])
        segments[phase["label"]] = seg
        upper_segments[phase["label"]] = _segments(upper, phase["start_ns"], phase["end_ns"])
        lo = _occupancy(seg, low_cap)
        hi = _occupancy(upper_segments[phase["label"]], low_cap)
        affected = [r["rid"] for r in relevant if r["end_ns"] is None and r["start_ns"] < phase["end_ns"]
                    and (r["end_upper_ns"] or end) > phase["start_ns"]]
        exact_values = {key: lo[key] if lo[key] == hi[key] else None for key in lo}
        phase["http_occupancy"] = {
            "status": "UNKNOWN" if not bounds_valid else "BOUNDED" if affected else "MEASURED",
            **exact_values, "bounds": {"lower": lo, "upper": hi},
            "time_weighted_mean_interval": [lo["time_weighted_mean"], hi["time_weighted_mean"]],
            "uncertainty_upper_bound": hi if affected else None, "uncertain_rids": affected,
            "low_cap_reference": low_cap,
            "bounds_basis": "Known intervals count in both bounds; an unknown end contributes zero to lower and remains active to its observed terminal upper bound or measurement cutoff in upper."}
    high = next(p for p in phases if p["label"] == q["high_phase"])
    seen_lower, seen_upper = [high["http_occupancy"]["bounds"][side]["above_low_cap_cumulative_seconds"]
                              for side in ("lower", "upper")]
    high_status = ("UNKNOWN" if not bounds_valid else "PASS" if seen_lower >= q["above_low_cap_seconds"]
                   else "FAIL" if seen_upper < q["above_low_cap_seconds"] else "UNKNOWN")
    checks["high_above_low_cap"] = _check(high_status, basis="cumulative",
        observed_seconds=seen_lower if seen_lower == seen_upper else None,
        seconds_interval=[seen_lower, seen_upper], required_seconds=q["above_low_cap_seconds"], low_cap=low_cap,
        proof_rule="PASS if lower occupancy exceeds low cap for the required cumulative duration; FAIL if even upper occupancy cannot; otherwise UNKNOWN.")
    low2 = next(p for p in phases if p["label"] == q["low_phases"][1])
    possible_holds = _runs(segments[low2["label"]], lambda n: n <= low_cap)
    guaranteed_holds = _runs(upper_segments[low2["label"]], lambda n: n <= low_cap)
    required = round(q["downshift_settle_seconds"] * NS)
    settled = next(((a, b) for a, b in guaranteed_holds if b-a >= required), None)
    possible = next(((a, b) for a, b in possible_holds if b-a >= required), None)
    hold_lower = max((b-a for a, b in guaranteed_holds), default=0)/NS
    hold_upper = max((b-a for a, b in possible_holds), default=0)/NS
    settle = {"hold_basis": "continuous", "required_seconds": q["downshift_settle_seconds"],
              "hold_start_ns": settled[0] if settled else None,
              "hold_end_ns": settled[1] if settled else None,
              "confirmed_ns": settled[0]+required if settled else None,
              "delay_to_hold_start_seconds": (settled[0]-low2["start_ns"])/NS if settled else None,
              "delay_to_confirmation_seconds": (settled[0]+required-low2["start_ns"])/NS if settled else None,
              "longest_hold_seconds": hold_lower if hold_lower == hold_upper else None,
              "longest_hold_seconds_interval": [hold_lower, hold_upper],
              "earliest_possible_hold_start_ns": possible[0] if possible else None,
              "hold_timestamp_semantics": "A guaranteed witness interval, not an imputed terminal or necessarily the earliest actual settling time.",
              "proof_rule": "PASS if upper occupancy remains <= low cap continuously for the required hold; FAIL if even lower occupancy has no such hold; otherwise UNKNOWN."}
    settle_status = "UNKNOWN" if not bounds_valid else "PASS" if settled else "FAIL" if not possible else "UNKNOWN"
    low2["downshift"] = {"status": settle_status, **settle}
    checks["downshift_settled"] = _check(settle_status, **settle)
    # Dependency-ready / eligible backlog is a separate client frontier; it is
    # not added to server waiting, and unissued requests remain visible.
    eligible, dispatch_by_key = {}, {r["key"]: r["start_ns"] for r in requests.values() if r["key"] is not None}
    for row in events:
        if row.get("event") == "request_eligible" and _key(row) is not None and _ns(row) is not None:
            eligible.setdefault(_key(row), _ns(row))
    waiting = [(a, dispatch_by_key.get(key) or end) for key, a in eligible.items()]
    for phase in phases:
        phase["client_eligible_waiting"] = _occupancy(_segments(waiting, phase["start_ns"], phase["end_ns"]), low_cap)
        phase["dispatch_count"] = sum(_phase_at(r["start_ns"], phases) == phase["label"] for r in requests.values())
        for name in ("request_ready", "request_eligible", "request_censored_before_issue", "request_censored_before_dispatch"):
            phase[name+"_count"] = sum(r.get("event") == name and _phase_at(_ns(r), phases) == phase["label"] for r in events)
        delays = [(r["start_ns"]-r["dispatch"]["eligible_ready_wall_ns"])/NS for r in requests.values()
                  if _phase_at(r["start_ns"], phases) == phase["label"] and type(r["dispatch"].get("eligible_ready_wall_ns")) is int]
        phase["eligible_to_dispatch_seconds"] = _summary(delays)
    result = _part({key: value for key, value in checks.items() if value.get("qualification_gate", True)},
        scope="All admitted HTTP requests, including children; intervals are [dispatch, terminal/exception).",
        status_basis="Qualification gates only. Event interval completeness remains an independent diagnostic and never implies request success.")
    result["checks"] = checks
    return result


def _scheduler_window(rows, start, end, q):
    selected = [r for r in rows if _ns(r) is not None and start <= _ns(r) < end]
    valid, bad = [], 0
    for row in selected:
        names = ("foreground_waiting_rids", "foreground_running_rids", "foreground_executing_rids")
        if not all(isinstance(row.get(k), list) and all(isinstance(x, str) and x for x in row[k]) for k in names):
            bad += 1
            continue
        waiting, running, executing = [set(row[k]) for k in names]
        valid.append({"stamp": _ns(row), "active": len(waiting | running | executing), "waiting": len(waiting),
                      "running": len(running), "executing": len(executing), "rids": waiting | running | executing})
    valid.sort(key=lambda r: r["stamp"])
    stamps = [start] + [r["stamp"] for r in valid] + [end]
    gap = max((b-a for a, b in zip(stamps, stamps[1:])), default=end-start)/NS
    adequate = len(valid) >= q["min_scheduler_samples_per_phase"] and gap <= q["max_scheduler_gap_seconds"] and not bad
    return {"status": "MEASURED" if adequate else "UNKNOWN", "sample_count": len(valid), "invalid_samples": bad,
            "max_gap_including_boundaries_seconds": gap, "window_seconds": (end-start)/NS,
            "unique_active": _summary([r["active"] for r in valid]),
            "waiting": _summary([r["waiting"] for r in valid]),
            "running": _summary([r["running"] for r in valid]),
            "executing": _summary([r["executing"] for r in valid]),
            "distinct_rids_observed": len(set().union(*(r["rids"] for r in valid))) if valid else 0,
            "mean_basis": "arithmetic mean of actual snapshots; no interpolation",
            "active_basis": "unique union of waiting, running and executing RID sets"}


def _periodic_window(rows, start, end):
    values = {"queue": [], "running": []}
    bad = 0
    for row in rows:
        stamp = _ns(row)
        if stamp is None or not start <= stamp < end:
            continue
        bad += bool(row.get("error"))
        for key, name in (("queue", "sglang:num_queue_reqs"), ("running", "sglang:num_running_reqs")):
            found = []
            for line in row.get("lines", []):
                if not isinstance(line, str) or not (line.startswith(name+" ") or line.startswith(name+"{")):
                    continue
                try:
                    value = float(line.split()[-1])
                    if math.isfinite(value) and value >= 0:
                        found.append(value)
                except (ValueError, IndexError):
                    pass
            # Multiple labelled series are ambiguous, not silently summed.
            if len(found) == 1:
                values[key].append(found[0])
    return {**{key: _summary(v) for key, v in values.items()}, "sampling_errors": bad,
            "role": "corroboration only; gauges cannot replace the unique-RID scheduler evidence"}


def _server_pressure(phases, scheduler, periodic, q, readable, known_rids):
    snapshots = [r for r in scheduler if r.get("event") == "rev19_scheduler_snapshot"]
    unknown_stamps = sum(_ns(r) is None for r in snapshots)
    errors = [r for r in scheduler if r.get("event") == "rev19_observation_error"]
    unmatched = set()
    for row in snapshots:
        if _phase_at(_ns(row), phases) is None:
            continue
        for name in ("foreground_waiting_rids", "foreground_running_rids", "foreground_executing_rids"):
            if isinstance(row.get(name), list):
                unmatched.update(rid for rid in row[name] if isinstance(rid, str) and rid not in known_rids)
    for phase in phases:
        phase["server"] = _scheduler_window(snapshots, phase["start_ns"], phase["end_ns"], q)
        phase["periodic_gauges"] = _periodic_window(periodic, phase["start_ns"], phase["end_ns"])
    lookup = {p["label"]: p for p in phases}
    low1, high, low2 = [lookup[label] for label in (q["low_phases"][0], q["high_phase"], q["low_phases"][1])]
    settled = low2.get("downshift", {}).get("hold_start_ns") if low2.get("downshift", {}).get("status") == "PASS" else None
    settled_end = low2.get("downshift", {}).get("hold_end_ns")
    low2_steady = _scheduler_window(snapshots, settled, settled_end, q) if settled is not None and settled_end is not None else None
    if low2_steady is not None:
        low2_steady.update(start_ns=settled, end_ns=settled_end,
                           interval_basis="Upper HTTP occupancy proves <= low cap throughout this interval.")
    low2["server_after_http_settle"] = low2_steady
    all_known = readable and not unknown_stamps and not errors and not unmatched and all(p["server"]["status"] == "MEASURED" for p in phases)
    comparison_known = all_known and low2_steady is not None and low2_steady["status"] == "MEASURED"
    deltas, changed = {}, []
    # One whole request in the sample mean avoids declaring a tiny sampling
    # fluctuation or a single transient peak to be a load transition. This is
    # an explicit evidence rule, not a throughput/latency effect-size gate.
    for metric in ("unique_active", "waiting"):
        if comparison_known:
            high_mean = high["server"][metric]["mean"]
            deltas[metric] = {"high_minus_low_1": high_mean-low1["server"][metric]["mean"],
                              "high_minus_settled_low_2": high_mean-low2_steady[metric]["mean"]}
            if all(v >= 1.0 for v in deltas[metric].values()):
                changed.append(metric)
    checks = {
        "scheduler_coverage": _check("PASS" if all_known else "UNKNOWN", unknown_timestamp_samples=unknown_stamps,
                                      observer_errors=len(errors), min_samples_per_phase=q["min_scheduler_samples_per_phase"],
                                      max_gap_seconds=q["max_scheduler_gap_seconds"], foreign_or_unmatched_rids=sorted(unmatched),
                                      identity_scope="Measurement snapshots only; any RID dispatched by this run, including warm work, is attributable."),
        "high_pressure_change": _check("PASS" if changed else "FAIL" if comparison_known else "UNKNOWN",
                                        metrics_with_change=changed, mean_deltas= deltas,
                                        minimum_mean_difference_requests=1.0,
                                        comparison="high versus low_1 and the guaranteed continuous low_2 HTTP hold interval"),
    }
    return _part(checks, note="GPU utilization and HTTP cap settings alone cannot pass this part. Peaks are reported but cannot alone qualify it.")


def _reuse(phases, requests, events, telemetry, plan, q, readable):
    targets = set(plan.get("target_roots") or [])
    roots_by_phase = defaultdict(set)
    unknown_completions = []
    unknown_identities = [r["rid"] for r in requests.values() if r["root"] is None
                          or r["dispatch"].get("source_kind") not in ("weka_main", "weka_flat", "weka_subagent")]
    for request in requests.values():
        terminal = request["terminal"]
        if not request["main"] or request["root"] not in targets:
            continue
        if type(request["turn"]) is not int or request["turn"] < 2:
            continue
        if (terminal is None and request["end_source"] == "missing_terminal"
                or terminal is not None and terminal.get("status") is None):
            unknown_completions.append(request["rid"])
            continue
        if not terminal or terminal.get("status") != "success":
            continue
        stamp = _end(terminal)
        label = _phase_at(stamp, phases)
        if stamp is None:
            unknown_completions.append(request["rid"])
        elif label is not None:
            roots_by_phase[label].add(request["root"])
    submitted = defaultdict(list)
    malformed = 0
    for event in telemetry:
        if event.get("event") != "rev16_extend_submitted":
            continue
        if not isinstance(event.get("requests"), list) or _ns(event) is None:
            malformed += 1
            continue
        for row in event["requests"]:
            if not isinstance(row, dict) or not isinstance(row.get("rid"), str):
                malformed += 1
                continue
            submitted[row["rid"]].append((event, row))
    restored, unknown, considered = defaultdict(list), defaultdict(list), defaultdict(int)
    for rid, rows in submitted.items():
        request = requests.get(rid)
        if request is None or request["root"] not in targets:
            continue
        rows.sort(key=lambda pair: _ns(pair[0]))
        event, first = rows[0]
        label = _phase_at(_ns(event), phases)
        if label is None:
            continue
        considered[label] += 1
        tiers = {name: first.get("cached_"+name) for name in ("device", "host", "storage")}
        valid = (first.get("breakdown_computed") is True and all(r.get("retracted_stain") is False for _, r in rows)
                 and all(type(v) is int and v >= 0 for v in tiers.values()) and sum(tiers.values()) == first.get("cached_tokens"))
        response = (request["terminal"] or {}).get("cached_tokens_details")
        if isinstance(response, dict):
            response_tiers = {"device": response.get("device"), "host": response.get("host"),
                              "storage": response.get("storage", response.get("ssd"))}
            if all(type(v) is int and v >= 0 for v in response_tiers.values()) and response_tiers != tiers:
                valid = False
        if not valid:
            unknown[label].append(rid)
        elif tiers["host"] + tiers["storage"] > 0:
            restored[label].append({"rid": rid, "root": request["root"], "observation_ns": _ns(event), **tiers})
    for rid, request in requests.items():
        label = _phase_at(request["start_ns"], phases)
        if label is not None and request["root"] in targets and rid not in submitted:
            unknown[label].append(rid)
    root_checks = {}
    for phase in phases:
        label = phase["label"]
        roots = sorted(roots_by_phase[label])
        rows = restored[label]
        phase["reuse"] = {"completed_main_roots_turn_ge_2": len(roots), "completed_roots": roots,
                          "required_completed_roots": q["min_completed_roots_per_phase"],
                          "cache_breakdown_request_count": considered[label],
                          "lower_tier_adopted_requests": len(rows), "host_adopted_tokens": sum(r["host"] for r in rows),
                          "storage_adopted_tokens": sum(r["storage"] for r in rows),
                          "adopted_rids": [r["rid"] for r in rows], "cache_unknown_rids": sorted(set(unknown[label]))}
        root_checks[label] = _check("UNKNOWN" if not readable[0] else "PASS" if len(roots) >= q["min_completed_roots_per_phase"] and targets
                                    else "UNKNOWN" if unknown_completions or unknown_identities or not targets else "FAIL",
                                    observed=len(roots), required=q["min_completed_roots_per_phase"])
    restored_phases = [p["label"] for p in phases if restored[p["label"]]]
    restore_known = readable[1] and readable[0] and bool(targets) and not malformed
    restore_state = "PASS" if len(restored_phases) >= q["min_restore_phases"] and restore_known else (
        "UNKNOWN" if not restore_known or any(unknown.values()) or unknown_identities else "FAIL")
    fixed_third = {}
    for root in sorted(targets):
        rows = [r for r in events if _root(r) == root and r.get("turn_index") == 2 and _main(r)]
        fixed_third[root] = {
            "ready": any(r.get("event") == "request_ready" for r in rows),
            "eligible": any(r.get("event") == "request_eligible" for r in rows),
            "dispatched": any(r.get("event") == "request_dispatch" for r in rows),
            "completed_in_measurement": any(r.get("event") == "request_terminal" and r.get("status") == "success"
                                             and _phase_at(_end(r), phases) is not None for r in rows),
            "completed_after_cutoff": any(r.get("event") == "request_terminal" and r.get("status") == "success"
                                           and _end(r) is not None and _end(r) >= phases[-1]["end_ns"] for r in rows),
        }
    checks = {
        "main_root_completion_each_phase": _check(_status(root_checks), phases=root_checks,
                                                   unknown_completion_time_rids=unknown_completions,
                                                   unknown_identity_rids=unknown_identities),
        "real_lower_tier_adoption_in_multiple_phases": _check(restore_state, observed_phases=restored_phases,
                                                               required_phases=q["min_restore_phases"], malformed_records=malformed),
    }
    return _part(checks, fixed_third_round=fixed_third,
                 phase_basis={"completion": "actual request_end_ns of successful main continuation, turn_index >= 2",
                              "cache_adoption": "first submitted extend observation time; first breakdown only, all chunks must be unretracted"},
                 note="Host or SSD adoption qualifies real reuse. This does not assert both tiers in every phase, codec benefit, or page-identity proof.")


def audit_dynamic(run_dir, config=None):
    """Audit a completed run; ``config`` may be its workload dict or profile.

    Incomplete or uninstrumented evidence is UNKNOWN, not zero. Applicable
    qualification requires the predeclared ``dynamic_qualification`` object.
    """
    root = Path(run_dir)
    sources = _Sources(root)
    plan = sources.read("workload-plan.json")
    config = config if config is not None else plan.get("config", {})
    if isinstance(config, dict) and isinstance(config.get("workload"), dict):
        config = config["workload"]
    output = {"schema": "osdi_dynamic_qualification_v2", "run_dir": str(root),
              "scope": "Protocol, pressure, and recovery coverage only; no causal phase-performance or codec-speedup claim.",
              "reanalysis_scope": {
                  "change": "Offline occupancy bounds replace a blanket completeness veto for admission inequalities.",
                  "thresholds_source": "The same predeclared dynamic_qualification configuration; no thresholds are relaxed.",
                  "method": "Lower <= actual <= upper pointwise. High-duration proof uses lower; low-hold proof uses upper. Bounds crossing a threshold remain UNKNOWN.",
                  "unknown_end_treatment": "Retained as UNKNOWN completeness; no terminal, success, cancellation, exact mean, or request outcome is imputed.",
                  "integrity": "Identity, duplicate, clock, snapshot and parsing problems still block qualification; only valid dispatch intervals with unknown ends are bounded.",
                  "audit_function_is_read_only": True},
              "phase_table": [], "sources": sources.info}
    kind = config.get("kind") if isinstance(config, dict) else None
    declared = config.get("phases") if isinstance(config, dict) else None
    if kind is not None and (kind != "continuous" or isinstance(declared, list) and len(declared) == 1):
        output.update(status="NOT_APPLICABLE", reason="Dynamic qualification requires continuous replay with multiple phases.")
        output.update({part: {"status": "NOT_APPLICABLE"} for part in PARTS})
        return output
    q = config.get("dynamic_qualification") if isinstance(config, dict) else None
    required = ("high_phase", "low_phases", "above_low_cap_seconds", "above_low_cap_basis", "downshift_settle_seconds",
                "min_completed_roots_per_phase", "min_restore_phases", "timestamp_tolerance_ms",
                "min_scheduler_samples_per_phase", "max_scheduler_gap_seconds")
    valid = (kind == "continuous" and isinstance(declared, list) and len(declared) > 1 and isinstance(q, dict)
             and all(k in q for k in required))
    if valid:
        valid = (all(isinstance(p, dict) and isinstance(p.get("label"), str) and _number(p.get("seconds")) and p["seconds"] > 0
                     and type(p.get("inflight_cap")) is int and p["inflight_cap"] > 0 for p in declared)
                 and all(_number(q[k]) and q[k] > 0 for k in required if k not in ("high_phase", "low_phases", "above_low_cap_basis"))
                 and isinstance(q["low_phases"], list) and len(q["low_phases"]) == 2
                 and q["above_low_cap_basis"] == "cumulative")
    if valid:
        labels = [p["label"] for p in declared]
        valid = len(labels) == len(set(labels)) and labels == [q["low_phases"][0], q["high_phase"], q["low_phases"][1]]
        valid = valid and declared[0]["inflight_cap"] == declared[2]["inflight_cap"] < declared[1]["inflight_cap"]
    if not valid:
        output.update(status="UNKNOWN", reason="Missing or invalid predeclared continuous low/high/low qualification configuration.")
        output.update({part: {"status": "UNKNOWN"} for part in PARTS})
        return output
    output["thresholds"] = dict(q)
    controls = sources.read("workload-control-history.jsonl", True)
    events = sources.read("workload-events.jsonl", True)
    scheduler = sources.read("rev19-scheduler.jsonl", True)
    telemetry = sources.read("rev16-metrics.jsonl", True)
    periodic = sources.read("rev16-periodic-metrics.jsonl", True)
    probe = sources.read("probe-summary.json")
    context_name = "qualification-context.json" if (root/"qualification-context.json").is_file() else "../qualification-context.json"
    output["qualification_context"] = sources.read(context_name)
    phases, protocol = _schedule(config, controls, events, plan, probe, sources)
    output.update(phase_table=phases, protocol=protocol)
    if any(p["start_ns"] is None or p["end_ns"] is None or p["end_ns"] <= p["start_ns"] for p in phases):
        for part in PARTS[1:]:
            output[part] = {"status": "UNKNOWN", "reason": "Actual phase intervals are incomplete or ambiguous."}
    else:
        requests, _, issues, duplicates = _requests(events, round(q["timestamp_tolerance_ms"]*1_000_000))
        if any(row.get("event") == "observer_error" for row in events):
            issues.append("client observer_error was recorded")
        event_readable = sources.good("workload-events.jsonl") and bool(events)
        phase_time_status = _status({name: protocol["checks"][name] for name in ("control_history_readable", "wall_monotonic_consistency")})
        output["admission"] = _admission(phases, requests, events, q, event_readable, issues, duplicates, phase_time_status)
        output["server_pressure"] = _server_pressure(phases, scheduler, periodic, q, sources.good("rev19-scheduler.jsonl"), set(requests))
        output["reuse"] = _reuse(phases, requests, events, telemetry, plan, q,
                                  (event_readable, sources.good("rev16-metrics.jsonl")))
    output["status"] = _status({part: output[part] for part in PARTS})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    result = audit_dynamic(args.run_dir)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0 if result["status"] in ("PASS", "NOT_APPLICABLE") else 2


if __name__ == "__main__":
    raise SystemExit(main())
