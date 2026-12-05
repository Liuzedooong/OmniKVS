"""Keep raw witnesses and exact source counters distinct; missing is unknown."""
from collections import Counter, defaultdict
import importlib
import json
from pathlib import Path

DEFAULT_FILES = ["host-compression.jsonl", "residency.jsonl", "prefetch-timing.jsonl",
                 "rev16-metrics.jsonl", "rev17-telemetry.jsonl", "rev18-ssd.jsonl",
                 "rev19-scheduler.jsonl", "quiescence.jsonl"]
DEFAULT_GROUPS = {
    "rolling_admit": ["missing_suffix_admitted"],
    "rolling_bind": ["missing_suffix_bound"],
    "cpu_prepare": ["rev15_restore_prepare_queued"],
    "restore_queued": ["tp2_native_restore_queued"],
    "abandoned": ["rev9_restore_abandoned"],
    "credit_deferred": ["rev15_restore_deferred"],
    "debt_lost": ["osdi_frontier_debt_lost"],
    "backfill_admitted": ["timing_backfill_admitted"],
}


def rows(path):
    if path.is_file():
        with path.open() as stream:
            for number, line in enumerate(stream, 1):
                if line.strip():
                    yield number, json.loads(line)


def report(lane, contract=None):
    contract = contract or {}
    ready = json.loads((lane / "ready.json").read_text())
    ranks = {r["pid"]: str(rank) for rank, r in ready["ranks"].items()}
    raw, request_ids, witnesses = defaultdict(Counter), defaultdict(set), defaultdict(list)
    existing, missing = [], []
    by_file = defaultdict(lambda: defaultdict(Counter))
    for name in contract.get("raw_files", DEFAULT_FILES):
        path = lane / name
        (existing if path.is_file() else missing).append(name)
        for line, row in rows(path):
            rank = ranks.get(row.get("pid"))
            if rank is None:
                continue
            event = row.get("event", "<missing>")
            raw[rank][event] += 1
            by_file[name][rank][event] += 1
            if isinstance(row.get("rid"), str):
                request_ids[event].add(row["rid"])
            if event in set(sum(DEFAULT_GROUPS.values(), [])) or any(
                    token in event for token in ("lifetime", "lifecycle", "head", "ticket", "log_summary", "log_counter")):
                witnesses[event].append(dict(file=name, line=line, record=row))
    exact, summaries, problems = defaultdict(dict), [], []
    logical_host = defaultdict(Counter)
    entry = contract.get("logical_event_reader")
    if entry:
        reader = getattr(importlib.import_module(entry["module"]), entry["function"])
        for name in entry["files"]:
            decoded = (row for _, row in rows(lane / name))
            for row in reader(decoded):
                rank = ranks.get(row.get("pid"))
                if rank is not None:
                    logical_host[rank][row["event"]] += 1
    outputs_path = lane / "outputs.json"
    final_output = max((r["ended_mono_ns"] for r in json.loads(outputs_path.read_text()).values()),
                       default=None) if outputs_path.exists() else None
    drain = json.loads((lane / "physical-drain.json").read_text()) if (lane / "physical-drain.json").exists() else {}
    # The actual sealed source supplies this adapter. No default file/event name
    # or absent-key-zero policy is guessed before Astra delivers its contract.
    for spec in contract.get("summary_sources", []):
        found = list(lane.glob(spec["glob"]))
        for path in found:
            iterator = rows(path) if path.suffix == ".jsonl" else [(1, json.loads(path.read_text()))]
            for line, row in iterator:
                if spec.get("event") is not None and row.get("event") != spec["event"]:
                    continue
                pid = row.get(spec.get("pid_field", "pid"))
                rank = ranks.get(pid) if spec.get("rank_from_ready_pid") else str(row.get(spec.get("rank_field", "tp_rank")))
                if rank not in ready["ranks"] or pid != ready["ranks"][rank]["pid"]:
                    continue
                flag = spec.get("complete_field")
                complete = flag is not None and row.get(flag) == spec.get("complete_value", True)
                if spec.get("schema") is not None:
                    complete = complete and row.get("schema") == spec["schema"]
                for key, expected in spec.get("required_equal_fields", {}).items():
                    complete = complete and row.get(key) == expected
                if spec.get("after_monotonic_field"):
                    complete = complete and final_output is not None and row.get(spec["after_monotonic_field"], 0) >= final_output
                if "last_event_monotonic_ns" in row:
                    complete = complete and row["last_event_monotonic_ns"] <= row.get("monotonic_ns", -1)
                if spec.get("require_fresh_physical_drain"):
                    d = drain.get("ranks", {}).get(rank, {})
                    complete = complete and d.get("pid") == pid and d.get("time_unix", 0) >= drain.get("after", float("inf"))
                    complete = complete and all(c["known"] and c["count"] == 0 for c in d.get("components", {}).values() if c["applicable"])
                watermark = spec.get("after_field")
                if watermark is not None:
                    complete = complete and row.get(watermark, 0) >= json.loads(
                        (lane / "physical-drain.json").read_text())["after"]
                counts = row.get(spec["counts_field"])
                mismatches = {}
                if complete and spec.get("verify_counts_against_logical_host_rows") and isinstance(counts, dict):
                    skipped = set(spec.get("skip_raw_comparison", []))
                    mismatches = {event: dict(census=value, logical_host_rows=logical_host[rank][event])
                                  for event, value in counts.items()
                                  if event not in skipped and value != logical_host[rank][event]}
                    if mismatches:
                        problems.append(dict(reason="logical_host_census_mismatch", rank=rank, values=mismatches))
                        complete = False
                summaries.append(dict(file=path.name, line=line, rank=rank, pid=pid,
                                      complete=complete, census_mismatches=mismatches, record=row))
                if not complete or not isinstance(counts, dict):
                    continue
                events = set(counts) | set(spec.get("covered_events", []))
                for event in events:
                    value = counts.get(event, 0 if spec.get("absent_key_means_zero", False) else None)
                    if value is not None:
                        if type(value) is not int or value < 0:
                            problems.append(dict(reason="invalid_counter", rank=rank, event=event, value=value))
                        else:
                            exact[rank][event] = value
    # Only the explicitly documented unfiltered full-file events can use raw
    # file absence as a zero count; arbitrary absent event names stay unknown.
    for name, events in contract.get("raw_only_exact_full_file_events", {}).items():
        if name not in existing:
            continue
        for rank in map(str, range(8)):
            for event in events:
                exact[rank][event] = by_file[name][rank][event]
    groups = dict(DEFAULT_GROUPS)
    groups.update(contract.get("groups", {}))
    result = {}
    for label, names in groups.items():
        by_rank = {}
        for rank in map(str, range(8)):
            known = all(name in exact[rank] for name in names)
            by_rank[rank] = dict(raw_rows=sum(raw[rank][name] for name in names),
                                 exact_total=sum(exact[rank][name] for name in names) if known else None,
                                 status="exact" if known else "unknown_total")
        complete = bool(names) and all(r["status"] == "exact" for r in by_rank.values())
        ids = sorted(set().union(*(request_ids[name] for name in names)))
        result[label] = dict(events=names, by_rank=by_rank,
                             all_rank_exact_total=sum(r["exact_total"] for r in by_rank.values()) if complete else None,
                             exact_coverage_complete=complete,
                             observed_unique_RIDs=ids, observed_unique_RID_count=len(ids),
                             unit="8-rank event rows and unique observed RID witnesses reported separately")
    return dict(groups=result, raw_event_rows_by_rank={r:dict(c) for r,c in raw.items()},
                exact_counters_by_rank=dict(exact), source_summaries=summaries,
                expanded_host_event_counts_by_rank={rank:dict(c) for rank,c in logical_host.items()},
                critical_raw_witnesses=dict(witnesses), summary_problems=problems,
                existing_raw_files=existing, missing_raw_files=missing,
                source_counter_contract_supplied=bool(contract),
                limitations=["No raw absence is converted to zero.",
                             "Exact counters require actual source-declared complete rank summaries.",
                             "Raw rows are not added to inclusive summary totals.",
                             "Eight-rank event counts are not independent requests.",
                             "Lifecycle/head timing rows remain raw until their actual source identity/time fields are supplied."])
