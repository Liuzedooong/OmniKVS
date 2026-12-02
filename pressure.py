"""Select and diagnose one bounded AgentX pressure window."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys
import time

from assemble import digest, write_json
from evidence import (host_pairs, read_json, rows, ssd_pairs, verified_sse,
                      verify_replay_arrivals, wait_drain)
from osdi_tp8_geometry import PAGE, require
from workload import replay, validate_replay

# Development time budget, unrelated to the target's serving concurrency.
MAX_REQUESTS = 24


def ancestors(by_id, targets):
    pending, seen = list(targets), set()
    while pending:
        key = pending.pop()
        if key not in seen:
            seen.add(key)
            pending.extend(edge["id"] for edge in by_id[key].get("after", []))
    return seen


def check_focus(wire):
    require(bool(wire), "empty pressure window")
    limit = wire[0].get("pressure_request_limit", MAX_REQUESTS)
    require(type(limit) is int and 0 < len(wire) <= limit, f"pressure window exceeds its {limit} request budget")
    focus = wire[0].get("pressure_focus", {})
    keys = {"producer", "readers", "peer", "join", "return_seed", "revisit"}
    require(set(focus) == keys and len(focus["readers"]) == 2, "missing pilot role identities")
    a, b = focus["readers"]
    producer, peer, join, seed, revisit = (focus[k] for k in ("producer", "peer", "join", "return_seed", "revisit"))
    by_id = {r["id"]: r for r in wire}
    ids = {a, b, producer, peer, join, seed, revisit}
    require(len({a, b, producer, peer, join}) == 5 and seed != revisit and ids <= by_id.keys(),
            "invalid pressure request identities")
    join_rows = ancestors(by_id, [join])
    require(by_id[join].get("join") and {a, b} <= join_rows and
            a not in ancestors(by_id, [b]) and b not in ancestors(by_id, [a]) and
            not (join_rows & ancestors(by_id, [peer])), "need independent readers, their join and a separate peer")
    for group in ([a, b, producer], [seed, revisit]):
        parts = [by_id[k]["input_ids"][:PAGE] for k in group]
        require(len(parts[0]) == PAGE and all(p == parts[0] for p in parts) and
                len({by_id[k].get("salt", "osdi122b-replay") for k in group}) == 1,
                "producer and consumers need a reusable cache page in the same namespace")
    return focus


def slice_wire(wire, focus, include=(), limit=MAX_REQUESTS):
    by_id = {r["id"]: r for r in wire}
    targets = [*focus["readers"], *(v for k, v in focus.items() if k != "readers"), *include]
    require(set(targets) <= by_id.keys(), "unknown pressure target")
    keep = ancestors(by_id, targets)
    origin = min(r["arrival_s"] for r in wire if r["id"] in keep)
    selected = [dict(r, arrival_s=r["arrival_s"] - origin) for r in wire if r["id"] in keep]
    selected[0]["pressure_focus"] = focus
    selected[0]["pressure_request_limit"] = limit
    check_focus(selected)
    return selected


def assess(run, contract, ranks):
    focus = check_focus(contract)
    outputs = read_json(run / "outputs.json")
    requests = read_json(run / "requests.json")
    require(set(outputs) == set(requests) == {r["id"] for r in contract}, "pilot response set changed")
    require(all(verified_sse(run / "sse" / f"{k}.sse", requests[k], v) for k, v in outputs.items()),
            "incomplete pilot SSE")
    verify_replay_arrivals(read_json(run / "replay-arrivals.json"), contract, outputs)
    reader_a, reader_b = focus["readers"]
    trio = [outputs[k] for k in (reader_a, reader_b, focus["peer"])]
    overlap = min(x["ended_mono_ns"] for x in trio) - max(x["start_mono_ns"] for x in trio)
    produced = outputs[focus["producer"]]["ended_mono_ns"] <= min(x["start_mono_ns"] for x in trio[:2])
    seed = outputs[focus["return_seed"]]["ended_mono_ns"]
    ret = outputs[focus["revisit"]]
    gap = (ret["start_mono_ns"] - seed) / 1e9
    segments = {r["id"]: r.get("segment") for r in contract}
    intervening = [k for k, r in outputs.items() if segments[k] != segments[focus["revisit"]]
                   and seed < r["ended_mono_ns"] <= ret["start_mono_ns"]]
    rids = {v["rid"] for v in requests.values()}
    ret_rid = requests[focus["revisit"]]["rid"]
    by_pid = {v["pid"]: rank for rank, v in ranks.items()}
    restores = defaultdict(list)
    waits = defaultdict(set)
    files = ("prefetch-timing.jsonl", "host-compression.jsonl")
    for name in files:
        for row in rows(run / name):
            rank = by_pid.get(row.get("pid"))
            if rank is None:
                continue
            event = row.get("event")
            if event in {"tp2_native_restore_queued", "tp2_native_restore_h2d_ack",
                         "tp2_ssd_native_host_commit", "tp2_ssd_native_span_taken"}:
                restores[rank].append(row)
            if row.get("rid") in rids:
                if event == "timing_adder_break" and row.get("verdict") == "NO_TOKEN" and row.get("committed") is False:
                    waits[rank].add(("admission_no_token", row["rid"]))
                if event == "rev15_restore_deferred" and row.get("reason") == "credits":
                    waits[rank].add(("restore_credits", row["rid"]))
    tiers = {}
    for tier, pairs in (("host", host_pairs), ("storage", ssd_pairs)):
        common = set.intersection(*({r for r in pairs(restores[rank]) if r[0] == ret_rid} for rank in ranks))
        if ret["cache_tokens"].get(tier, 0) > 0 and common:
            tiers[tier] = sorted(common)
    peer_updates = read_json(run / "peer-progress.json")
    in_readers = sum(max(x["start_mono_ns"] for x in trio[:2]) <= t <= min(x["ended_mono_ns"] for x in trio[:2])
                     for t in peer_updates)
    joined = outputs[focus["join"]]["start_mono_ns"] >= max(x["ended_mono_ns"] for x in trio[:2])
    constrained = {rid for signals in waits.values() for _, rid in signals}
    passed = bool(overlap > 0 and in_readers and produced and joined and gap > 0
                  and intervening and tiers and any(waits.values()))
    return dict(status="qualified" if passed else "insufficient_evidence", focus=focus,
                reader_peer_inflight_overlap_s=max(0, overlap) / 1e9, producer_completed_before_readers=produced,
                peer_output_updates_during_readers=in_readers, return_gap_s=gap,
                completed_other_segment_in_gap=intervening, adopted_tiers=tiers,
                constrained_request_fraction=len(constrained) / len(outputs),
                capacity_signals_by_rank={i: sorted(waits[i]) for i in ranks},
                completed_requests=len(outputs), join_after_readers=joined)


def probe(run, port, wire, profile, ranks, seconds, *, alive):
    # A separate client lets the parent bound an open HTTP read and stop the owned server.
    started = time.monotonic()
    pinned = run / "pilot-wire.json"
    pinned.write_bytes(wire.read_bytes())
    contract = validate_replay(pinned.read_bytes(), profile)
    focus = check_focus(contract)
    summary = dict(status="interrupted", focus=focus, workload_sha256=digest(pinned),
                   request_limit=contract[0].get("pressure_request_limit", MAX_REQUESTS),
                   native_slots_per_replica=profile["native_slots"],
                   measurement_limit_s=seconds, physical_drain=False)
    try:
        remaining = max(0, started + seconds - time.monotonic())
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "client", str(run),
                        str(pinned), str(port)], check=True, timeout=remaining)
        outputs = read_json(run / "outputs.json")
        after = max(o["ended_ns"] for o in outputs.values()) / 1e9
        remaining = max(0, started + seconds - time.monotonic())
        drain = wait_drain(run, ranks, after, timeout=remaining, alive=alive)
        write_json(run / "physical-drain.json", {"after": after, "ranks": drain})
        summary.update(physical_drain=True, **assess(run, contract, ranks))
    except (subprocess.TimeoutExpired, TimeoutError) as exc:
        summary.update(status="time_limit", reason=str(exc))
    except Exception as exc:
        summary.update(status="failed", reason=str(exc))
        raise
    finally:
        summary["elapsed_since_ready_s"] = time.monotonic() - started
        write_json(run / "pressure.json", summary)
        print(run / "pressure.json", summary["status"], flush=True)
    return summary["status"] == "qualified"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    ops = parser.add_subparsers(dest="action", required=True)
    cut = ops.add_parser("slice", help="extract named witnesses and all their causal ancestors")
    cut.add_argument("wire", type=Path)
    for key in ("producer", "peer", "join", "return-seed", "revisit"):
        cut.add_argument("--" + key, required=True)
    cut.add_argument("--readers", nargs=2, required=True)
    cut.add_argument("--include", nargs="+", default=[], help="additional independent load or turnover IDs to retain")
    cut.add_argument("--max-requests", type=int, default=MAX_REQUESTS, help="explicit request budget for this window")
    cut.add_argument("--out", type=Path, required=True)
    client = ops.add_parser("client", help=argparse.SUPPRESS)
    client.add_argument("run", type=Path)
    client.add_argument("wire", type=Path)
    client.add_argument("port", type=int)
    args = parser.parse_args()
    if args.action == "slice":
        focus = {k: getattr(args, k) for k in ("producer", "peer", "join", "return_seed", "revisit", "readers")}
        selected = slice_wire(json.loads(args.wire.read_bytes()), focus, args.include, args.max_requests)
        with args.out.open("x") as out:
            json.dump(selected, out, separators=(",", ":"))
    else:
        replay(args.run, args.port, read_json(args.run / "profile.json"), args.wire,
               on_complete=lambda: None, pressure=True)
