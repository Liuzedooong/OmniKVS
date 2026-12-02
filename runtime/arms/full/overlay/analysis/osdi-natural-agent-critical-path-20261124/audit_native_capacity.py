"""Join observed native prefill rejection to real commitments and owner state."""
from collections import defaultdict
from math import isclose

from critical_path import require


def build_index(rows, identities):
    result = defaultdict(list)
    for row in rows:
        rid = row["rid"]
        if rid not in identities:
            continue
        result[rid].append(row)
    for same in result.values():
        same.sort(key=lambda row: row["monotonic_ns"])
    return result


def owners_by_id(event):
    owners = event["active"] + event["pending"]
    result = {}
    for row in owners:
        key = row["rid"], row["attempt_id"]
        require(key not in result or result[key] == row, "inconsistent owner at native budget check")
        result[key] = row
    return result


def validate_budget(row, cap):
    require(row["budget_type"] == "PrefillBudget" and row["page_size"] == 256
            and row["stage"] == "candidate_capacity_check_before_commit",
            "unexpected native FULL budget equation")
    remaining = row["free_tokens"] + row["full_evictable_tokens"] - row["total_offset_tokens"]
    require(0 <= row["free_tokens"] + row["full_evictable_tokens"] <= cap
            and isclose(row["remaining_total_tokens"], remaining, abs_tol=1e-6, rel_tol=0)
            and row["passed"] is (row["demand_total_tokens"] < remaining),
            "native FULL predicate disagrees with physical budget snapshot")


def owner_change(reject, passed, service):
    before = owners_by_id(reject)
    after = owners_by_id(passed) if passed else {}
    candidates = []
    for identity, owner in sorted(before.items()):
        rid, attempt = identity
        peer = service.get(rid)
        if not peer or not (peer["first_gpu_launch_ns"] <= reject["monotonic_ns"] < peer["end_ns"]):
            continue
        candidates.append({"key": peer["key"], "rid": rid, "attempt_id": attempt,
                           "output_tokens_when_rejected": owner["output_done"],
                           "kv_protected_tokens": owner["kv_protected_tokens"],
                           "kv_allocated_tokens": owner["kv_allocated_tokens"],
                           "decode_headroom_tokens": owner["decode_headroom_tokens"],
                           "left_owner_set_before_budget_pass": identity not in after if passed else None,
                           "client_terminal_from_first_reject_ns": peer["end_ns"] - reject["monotonic_ns"]})
    if not passed:
        return candidates, []
    # Offset attribution is an exact observation only when no other recorded term changed.
    # A physical free/evictable increase requires an independent owner-scoped release receipt.
    gone = before.keys() - after.keys()
    if (len(gone) != 1 or not after.keys() <= before.keys()
            or any(before[key]["decode_headroom_tokens"] != after[key]["decode_headroom_tokens"] for key in after)
            or any(reject[key] != passed[key] for key in ("demand_total_tokens", "free_tokens", "full_evictable_tokens",
                    "matched_device_tokens", "host_hit_tokens", "candidate_extend_tokens"))):
        return candidates, []
    sole, = gone
    observed = next((owner for owner in candidates if (owner["rid"], owner["attempt_id"]) == sole), None)
    released = reject["total_offset_tokens"] - passed["total_offset_tokens"]
    if (not observed or released <= 0 or not isclose(released, observed["decode_headroom_tokens"], abs_tol=1e-6)):
        return candidates, []
    return candidates, [dict(observed, offset_released_tokens=released,
                             proof="single active owner departed and only its exact native decode reservation changed",
                             evidence_scope="scheduler budget offset, not physically freed KV slots")]


def capacity_audit(record, gates, outer, service, cap):
    rid = record["rid"]
    launches = {step["attempt"]: step["first_launch_ns"] for step in record["prefill_source_by_attempt"]}
    releases = defaultdict(list)
    for event in outer:
        require("committed" in event, "legacy outer result cannot establish actual admission")
        if event["committed"]:
            releases[event["attempt_id"]].append(event["monotonic_ns"])
    pending = defaultdict(list)
    intervals = []
    for event in gates:
        attempt = event["attempt_id"]
        when = event["monotonic_ns"]
        require(record["wire_ns"] <= when <= record["end_ns"], "budget attempt outside full client stream " + rid)
        validate_budget(event, cap)
        if not event["passed"]:
            pending[attempt].append(event)
            continue
        require(pending[attempt], "logged budget pass lacks corresponding recorded rejection " + rid)
        intervals.append(interval(attempt, pending.pop(attempt), event, releases[attempt], launches.get(attempt), service))
    for attempt, rejects in pending.items():
        intervals.append(interval(attempt, rejects, None, releases[attempt], launches.get(attempt), service))
    return sorted(intervals, key=lambda item: item["first_reject_monotonic_ns"])


def other_native_no_token(outer, exact_intervals):
    """Keep actual uncommitted refusals outside the instrumented FULL predicate visible."""
    result = []
    for row in outer:
        if row["decision"] != "NO_TOKEN" or row["committed"]:
            continue
        attempt, when = row["attempt_id"], row["monotonic_ns"]
        matched = any(interval["attempt_id"] == attempt and interval["first_reject_monotonic_ns"] <= when
                      and (interval["budget_pass_monotonic_ns"] is None or when <= interval["budget_pass_monotonic_ns"])
                      for interval in exact_intervals)
        if matched:
            continue
        later = next((event["monotonic_ns"] for event in outer if event["attempt_id"] == attempt
                      and event["committed"] and event["monotonic_ns"] > when), None)
        result.append({"attempt_id": attempt, "uncommitted_no_token_ns": when,
                       "first_later_commit_ns": later, "observation_to_commit_ns": later - when if later is not None else None,
                       "classification": "actual_uncommitted_no_token_gate_unresolved"})
    return result


def interval(attempt, rejects, passed, commitments, gpu, service):
    first, last = rejects[0], rejects[-1]
    start, last_reject = first["monotonic_ns"], last["monotonic_ns"]
    accepted_budget = passed["monotonic_ns"] if passed else None
    committed = next((t for t in commitments if last_reject <= t and (gpu is None or t <= gpu)), None)
    if accepted_budget is not None and committed is not None and committed < accepted_budget:
        committed = None
    candidates, proven = owner_change(last, passed, service)
    return {
        "attempt_id": attempt,
        "first_reject_monotonic_ns": start,
        "last_reject_monotonic_ns": last_reject,
        "rejected_states_observed": len(rejects),
        "reject_observation_span_ns": last_reject - start,
        "first_reject_demand_tokens": first["demand_total_tokens"],
        "first_reject_unavailable_tokens": first["demand_total_tokens"] - first["remaining_total_tokens"],
        "budget_pass_monotonic_ns": accepted_budget,
        "first_reject_to_budget_pass_ns": accepted_budget - start if accepted_budget is not None else None,
        "native_commit_monotonic_ns": committed,
        "first_reject_to_commit_ns": committed - start if committed is not None else None,
        "attempt_first_gpu_launch_ns": gpu,
        "first_reject_to_attempt_gpu_ns": gpu - start if gpu is not None and gpu >= start else None,
        "same_card_owners_at_last_reject": candidates,
        "same_card_owners_at_first_reject": owner_change(first, None, service)[0],
        "attributable_scheduler_reservation_owners": proven,
        "classification": "rejection_and_owner_offset_resolved" if proven else "actual_rejection_blocker_unresolved",
    }
