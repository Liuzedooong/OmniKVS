"""Deterministic first-frontier releases for bounded mixed AgentX replay.

Only independent session/frontier releases are scheduled. Native within-session
dependencies, child dispatch, and response-derived continuation remain intact.
"""
from __future__ import annotations

from collections import Counter
import math


def validate_offsets(config):
    offsets = config.get("session_release_offsets_s")
    if offsets is None:
        return None
    if config.get("kind") != "continuous" or not isinstance(offsets, dict):
        raise ValueError("session release offsets require continuous replay")
    if set(offsets) != {"target", "pressure"}:
        raise ValueError("explicit target and pressure release offsets required")
    if config.get("warm_turns", 2) != 2:
        raise ValueError("scheduled mixed replay requires the existing two warm turns")
    horizon = sum(p["seconds"] for p in config["phases"])
    for group, count in (("target", config["target_count"]),
                         ("pressure", config.get("pressure_count", 0))):
        values = offsets[group]
        if not isinstance(values, list) or len(values) != count:
            raise ValueError("release count differs from " + group + " roots")
        if any(type(v) not in (int, float) or not math.isfinite(v) or
               v < 0 or v >= horizon for v in values):
            raise ValueError("release offset must be finite and inside measurement")
        if values != sorted(values):
            raise ValueError("release offsets must be ordered within each group")
    return offsets


def planned_frontiers(config, selected):
    offsets = validate_offsets(config)
    if offsets is None:
        return []
    counters = {"target": 0, "pressure": 0}
    result = []
    for group, source in selected:
        index = counters[group]
        counters[group] += 1
        turn = 2 if group == "target" else 0
        result.append({"root": source["root"], "group": group, "turn": turn,
                       "offset_ns": round(offsets[group][index] * 1e9),
                       "outer": source["first_five_parent_outer_indices"][turn],
                       "budget": source["first_five_original_out_tokens"][turn]})
    if any(counters[g] != len(offsets[g]) for g in counters):
        raise ValueError("selected roots differ from release schedule")
    return result


def release_due(options, control, root, group, main, turn):
    """Return an absolute due time only for a scheduled first main frontier."""
    entry = options.get("session_release_frontiers", {}).get(root)
    if entry is None or not main or turn != entry["turn"]:
        return None
    if entry["group"] != group:
        raise ValueError("session release root/group mismatch")
    if control["phase"] != "measure":
        return None
    wall = control.get("measurement_start_wall_ns")
    mono = control.get("measurement_start_monotonic_ns")
    if type(wall) is not int or type(mono) is not int:
        raise ValueError("session release requires the shared measurement epoch")
    return {"scheduled_due_wall_ns": wall + entry["offset_ns"],
            "scheduled_due_monotonic_ns": mono + entry["offset_ns"]}


def eligibility_times(ready, due, observed_wall_ns, observed_monotonic_ns):
    """Native readiness and planned due must both precede effective eligibility."""
    if due is None:
        return {"eligible_wall_ns": observed_wall_ns,
                "eligible_monotonic_ns": observed_monotonic_ns}
    if observed_monotonic_ns < due["scheduled_due_monotonic_ns"]:
        raise ValueError("scheduled frontier is not due")
    return {"eligible_wall_ns": max(ready["wall_ns"], due["scheduled_due_wall_ns"]),
            "eligible_monotonic_ns": max(ready["monotonic_ns"], due["scheduled_due_monotonic_ns"]),
            "eligibility_observed_wall_ns": observed_wall_ns,
            "eligibility_observed_monotonic_ns": observed_monotonic_ns,
            **due}


def audit_releases(frontiers, controls, events):
    """Keep all due first frontiers visible, including ones with no request events."""
    if not frontiers:
        return {"status": "NOT_APPLICABLE", "scheduled_frontier_count": 0}
    measures = [x for x in controls if x.get("phase") == "measure"]
    if not measures:
        return {"status": "UNKNOWN", "reason": "measurement epoch not observed",
                "scheduled_frontier_count": len(frontiers), "records": frontiers}
    epochs = {(x.get("measurement_start_wall_ns"),
               x.get("measurement_start_monotonic_ns")) for x in measures}
    if len(epochs) != 1 or any(type(v) is not int for v in next(iter(epochs))):
        raise ValueError("missing or changing measurement epoch")
    epoch_wall, epoch_mono = next(iter(epochs))
    stops = [x["monotonic_ns"] for x in controls
             if x.get("phase") == "stop" and type(x.get("monotonic_ns")) is int]
    cutoff_mono = min(stops) if stops else None
    records = []
    for frontier in frontiers:
        root, turn = frontier["root"], frontier["turn"]
        rows = [x for x in events
                if x.get("source_trace_id", x.get("root")) == root
                and x.get("turn_index") == turn
                and (x.get("main") is True or x.get("conversation_id") == root)]
        ready = [x for x in rows if x.get("event") == "request_ready"]
        eligible = [x for x in rows if x.get("event") == "request_eligible"]
        dispatched = [x for x in rows if x.get("event") == "request_dispatch"]
        terminal = [x for x in rows if x.get("event") in ("request_terminal", "request_exception")]
        if any(len(v) > 1 for v in (ready, eligible, dispatched, terminal)):
            raise ValueError("duplicate scheduled frontier lifecycle")
        due_mono = epoch_mono + frontier["offset_ns"]
        is_due = due_mono <= cutoff_mono if cutoff_mono is not None else None
        effective_eligible_mono = None
        if ready:
            effective_eligible_mono = max(due_mono, ready[0]["ready_monotonic_ns"])
        for event in eligible + dispatched:
            observed_mono = event.get("monotonic_ns")
            if effective_eligible_mono is None or type(observed_mono) is not int:
                raise ValueError("scheduled eligibility/dispatch lacks native readiness or timing")
            if observed_mono < effective_eligible_mono:
                raise ValueError("scheduled frontier became eligible or dispatched before readiness/due")
        rid = (terminal[0] if terminal else dispatched[0] if dispatched else {}).get("expected_rid")
        terminal_mono = terminal[0].get("monotonic_ns") if terminal else None
        if is_due is not True:
            outcome = "outside_observed_window" if is_due is False else "cutoff_unknown"
        elif terminal:
            outcome = terminal[0].get("status", "exception")
        elif dispatched:
            outcome = "issued_without_terminal"
        elif eligible:
            outcome = "eligible_not_dispatched"
        elif not ready or effective_eligible_mono > cutoff_mono:
            outcome = "due_dependency_not_ready"
        else:
            outcome = "due_ready_not_eligible"
        records.append({**frontier, "key": f"{root}:{turn}", "expected_rid": rid,
                        "payload_sha256": terminal[0].get("payload_sha256") if terminal else None,
                        "terminal_monotonic_ns": terminal_mono,
                        "terminal_before_cutoff": terminal_mono <= cutoff_mono if type(terminal_mono) is int and cutoff_mono is not None else None,
                        "terminal_error": terminal[0].get("error") if terminal else None,
                        "scheduled_due_wall_ns": epoch_wall + frontier["offset_ns"],
                        "scheduled_due_monotonic_ns": due_mono,
                        "due_before_cutoff": is_due,
                        "dependency_ready_monotonic_ns": ready[0]["ready_monotonic_ns"] if ready else None,
                        "effective_eligible_monotonic_ns": effective_eligible_mono,
                        "eligibility_observed_wall_ns": eligible[0].get("wall_ns") if eligible else None,
                        "dispatch_wall_ns": dispatched[0].get("wall_ns") if dispatched else None,
                        "outcome": outcome})
    due_records = [x for x in records if x["due_before_cutoff"] is True]
    return {"status": "MEASURED" if cutoff_mono is not None else "UNKNOWN",
            "scheduled_frontier_count": len(frontiers),
            "due_frontier_count": len(due_records),
            "due_outcomes": dict(Counter(x["outcome"] for x in due_records)),
            "measurement_start_wall_ns": epoch_wall,
            "measurement_start_monotonic_ns": epoch_mono,
            "measurement_cutoff_monotonic_ns": cutoff_mono,
            "records": records,
            "scope": "Scheduled first main frontiers only; all naturally eligible parent and child requests remain in the main audit. Due frontiers lacking readiness, eligibility, dispatch or terminal evidence remain explicit. This is bounded mixed replay, not a stationary open-loop request stream."}
