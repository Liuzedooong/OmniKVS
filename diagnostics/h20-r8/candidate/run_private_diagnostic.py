#!/usr/bin/env python3
"""Run a bounded Full private-path diagnostic after this exact source preflight.

This is not a complete mechanism qualification. It never writes audit.json,
qualification.json or READY_FOR_FORMAL. Run it under the existing GPU-stage
controller, which owns the GPU lock and restoration of the original holder.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
from uuid import uuid4

sys.dont_write_bytecode = True

import run as runtime
import evidence
from assemble import PACKAGE, RUN, digest, materialize, release_signature, write_json
from osdi_tp8_geometry import GIB, Geometry, profile_geometry, require
from private_branch_fixture import private_branches

SCHEMA = "omnikvs_private_diagnostic_v1"
SCOPE = "geometry_private_diagnostic"
RESIDENT = "analysis/osdi-agent-resident-service-20261123/engine/resident.py"
NOT_COVERED = ["ssd_return_adoption", "host_return_adoption", "successor_endpoint",
               "complete_mechanism_qualification", "formal_four_arm_comparison"]


def validate_preflight(args, profile):
    """Keep run.launch_smoke's complete source/runtime/model/device boundary."""
    info = evidence.read_json(args.out / "preflight/preflight.json")
    require(info["pass"] and info["profile"] == profile
            and info["model"]["model_path"] == str(args.model)
            and info.get("prices_sha256") == (digest(args.prices) if args.prices else None)
            and info.get("bundle_source") == release_signature()
            and info["cpu_affinity"] == runtime.host_cpu_ids() and info["port"] == args.port
            and info["runtime_env"] == (str(args.runtime_env) if args.runtime_env else None)
            and info["image_id"] == runtime.runtime_identity(args)
            and [(d["uuid"], d["pci"]) for d in runtime.gpu_inventory(args.gpus)] ==
                [(d["uuid"], d["pci"]) for d in info["devices"]]
            and info["ssd"]["mount"] == runtime.command(
                "findmnt", "--target", str(args.ssd), "--noheadings", "--output", "SOURCE,FSTYPE,OPTIONS"),
            "diagnostic model, budget, source, runtime, CPU affinity or hardware changed after preflight")
    Geometry.from_bytes((args.model / "config.json").read_bytes(), 8, pinned=True)
    require(digest(args.model / "model.safetensors.index.json") == info["model"]["index_sha256"],
            "model index changed after preflight")
    return info


def expected_names(labels, turns):
    names = set()
    for label in labels:
        names.update(f"{label}-seed-{i}" for i in range(2))
        names.update(f"{label}-turn-{i}" for i in range(turns))
        names.update(f"{label}-peer-{i}" for i in range(4))
        names.update(f"{label}-reader-{i}" for i in range(2))
        if label == "mixed":
            names.add("mixed-native-head")
    return names


def peer_overlap(admitted, label, outcomes):
    """Use server wall-clock intervals, not client buffering or file mtimes."""
    moment = admitted.get("wall_ns", 0) / 1e9
    peers = []
    for i in range(4):
        key = f"{label}-peer-{i}"
        meta = outcomes[key].get("meta", {})
        start, end = meta.get("prefill_finished_time"), meta.get("request_finished_ts")
        if isinstance(start, (int, float)) and isinstance(end, (int, float)) and start <= moment < end:
            peers.append(meta.get("id"))
    return peers


def rank_diagnostic(events, report, labels, outcomes, drain, after, *, independent=False):
    geometry = profile_geometry()
    dense = len(geometry.dense_ids)
    problems, private = [], {}
    admitted = evidence.items(events, "missing_suffix_admitted")
    forwards = evidence.items(events, "missing_suffix_strict_multi_forward")
    graphs = evidence.items(events, "missing_suffix_decode_graph_replay")
    batches, violations = evidence.mixed_graph_witnesses(events, dense)
    if violations:
        problems.append(dict(check="single_owner_graph_invariants", count=len(violations),
                             examples=violations[:4]))
    bad_numbers = [row for row in events if row.get("event") in {
        "tp8_native_peer_numerics", "tp8_shared_row_numerics"} and row.get("passed") is not True]
    if bad_numbers:
        problems.append(dict(check="numerical_failure", examples=bad_numbers[:4]))
    if tuple(report.get("dense_layers", ())) != geometry.dense_ids:
        problems.append(dict(check="ready_dense_layer_geometry"))
    if report.get("head_replica") != geometry.head_ids(report["rank"]):
        problems.append(dict(check="ready_head_geometry"))

    for label in labels:
        qualified = []
        for auth in evidence.items(events, "missing_suffix_authenticated"):
            rid = auth.get("rid", "")
            head, missing = auth.get("head_tokens", -1), auth.get("missing_tokens", 0)
            if (rid not in {f"smoke-{label}-reader-0", f"smoke-{label}-reader-1"}
                    or (head != 0 if label == "pure" else head <= 0)
                    or missing <= 0 or not auth.get("anchor_hash")
                    or auth.get("proved_host_pages", 0) <= 0
                    or {c.get("kind") for c in auth.get("state_components", [])} != {"temporal", "conv"}):
                continue
            for take in admitted:
                if (take.get("rid") != rid or take.get("missing_tokens") != missing
                        or not 0 < auth.get("wall_ns", 0) <= take.get("wall_ns", 0)):
                    continue
                peers = peer_overlap(take, label, outcomes)
                # All four ordinary peers must already be decoding and still live.
                if len(peers) != 4:
                    continue
                phases = {row.get("phase") for row in forwards
                          if rid in row.get("private_rids", []) and row.get("host_expanded_pages", 0) > 0}
                real_graphs = [row for row in graphs if row.get("rid") == rid
                               and row.get("layer_calls") == dense and row.get("unchanged_gdn_graph") is True
                               and row.get("private_rids") == [rid] and row.get("private_owner_count") == 1
                               and 1 <= row.get("batch_size", 0) <= row.get("graph_batch_size", 0) <= 8]
                if not {"extend", "decode"} <= phases or not real_graphs:
                    continue
                qualified.append(dict(logical=[rid, str(auth["anchor_hash"]), head, missing],
                                      admitted_wall_ns=take["wall_ns"], native_peers_inflight=peers,
                                      phases=sorted(phases), graph_replays=len(real_graphs)))
        private[label] = qualified
        if not qualified:
            problems.append(dict(check="private_branch_execution", label=label,
                                 reason="no authenticated/admitted reader with four live peers, private extend/decode and 12-layer graph"))
    reference_installation = None
    if independent:
        disabled = evidence.items(events, "full_tp2_online_cohort_disabled")
        installed = evidence.items(events, "full_tp2_online_cohort_installed")
        reference_installation = dict(disabled_events=len(disabled), installed_events=len(installed))
        if len(disabled) != 1 or disabled[0].get("policy") != "off" or installed:
            problems.append(dict(check="reference_installer_disabled_once", **reference_installation))
        wanted_readers = {f"smoke-{label}-reader-{i}" for label in labels for i in range(2)}
        proved_readers = {row["logical"][0] for group in private.values() for row in group}
        if proved_readers != wanted_readers:
            problems.append(dict(check="both_reference_readers_execute_private"))
        forbidden = [row for row in events if row.get("event") in {
            "partial_native_allocated", "partial_native_attach", "elastic_native_prefix", "history_ready_view_join"}
            or row.get("event") == "missing_suffix_strict_multi_forward" and (
                row.get("packed_cache_gpu_source_pages", 0) > 0 or row.get("native_direct_pages", 0) > 0)]
        if forbidden:
            problems.append(dict(check="reference_optimization_leak", count=len(forbidden)))
    if (drain.get("pid") != report["pid"] or drain.get("tp_rank") != report["rank"]
            or drain.get("time_unix", 0) < after or not evidence.drain_ok(drain)):
        problems.append(dict(check="fresh_physical_drain"))
    return dict(**{"pass": not problems}, private=private, numeric_graph_witnesses=list(batches),
                shared_fp32_checks=len(evidence.items(events, "tp8_shared_row_numerics")),
                reference_installation=reference_installation, problems=problems)


def audit_diagnostic(lane, labels, independent=False):
    """Use existing SSE/drain/graph joins; deliberately no complete-audit result."""
    reports = evidence.rank_receipts(lane)
    pids = {row["pid"]: rank for rank, row in reports.items()}
    per_rank = defaultdict(list)
    for name in evidence.TRACE_FILES:
        for event in evidence.rows(lane / name):
            rank = pids.get(event.get("pid"))
            if rank is None:
                continue
            require(event.get("tp_rank", rank) == rank, f"rank identity mismatch in {name}")
            per_rank[rank].append(event)
    contract = evidence.read_json(lane / "requests.json")
    outcomes = evidence.read_json(lane / "outputs.json")
    plan = evidence.read_json(lane / "private-branch-plan.json")
    profile = evidence.read_json(lane / "profile.json")
    turns = (profile["native_slots"] + plan["branch_seed_tokens"] - 1) // plan["branch_seed_tokens"]
    wanted = expected_names(labels, turns)
    require(set(contract) == set(outcomes) == wanted, "diagnostic request set is incomplete or changed")
    for name in sorted(contract):
        require(evidence.verified_sse(lane / "sse" / f"{name}.sse", contract[name], outcomes[name]),
                f"diagnostic SSE/output/hash mismatch: {name}")
    drain = evidence.read_json(lane / "physical-drain.json")
    require(drain["after"] >= max(row["ended_ns"] for row in outcomes.values()) / 1e9,
            "diagnostic drain predates final SSE")
    mounts = evidence.read_json(lane / "mounts.json")
    env = evidence.read_json(lane / "command.json")["env"]
    require(mounts["arm"] == "full" and mounts["independent"] is independent
            and env["OSDI_TP8_SHARED_NUMERICS"] == "1", "diagnostic numerical/reference mode drift")
    if independent:
        validate_reference_environment(env)
    require(digest(lane / "work" / RESIDENT) == mounts["effective"][RESIDENT]
            == digest(runtime.HERE / "runtime/arms/full/overlay" / RESIDENT),
            "materialized resident differs from the frozen source")
    rank_results = {rank: rank_diagnostic(per_rank[rank], reports[rank], labels, outcomes,
                                        drain["ranks"].get(str(rank), {}), drain["after"], independent=independent)
                    for rank in sorted(evidence.RANKS)}
    common_private = {label: sorted(set.intersection(*[
        {tuple(row["logical"]) for row in rank_results[rank]["private"][label]}
        for rank in sorted(evidence.RANKS)])) for label in labels}
    common_numeric = sorted(set.intersection(*[
        set(rank_results[rank]["numeric_graph_witnesses"]) for rank in sorted(evidence.RANKS)]))
    good = all(row["pass"] for row in rank_results.values()) and all(common_private.values()) and bool(common_numeric)
    return dict(schema=SCHEMA, scope=SCOPE, **{"pass": good}, labels=list(labels),
                reference_mode=independent, native_view_coverage_claimed=False if independent else None,
                complete_mechanism_qualification=False, formal_ready=False,
                requests=dict(expected=len(wanted), completed=len(outcomes), sse_hashes_verified=True),
                common_private=common_private, common_stock_peer_numeric_graph=common_numeric,
                ranks=rank_results, not_covered=NOT_COVERED,
                evidence_sha256={name: digest(lane / name) for name in (
                    "requests.json", "outputs.json", "physical-drain.json", "mounts.json", "command.json")},
                loaded_resident_sha256=mounts["effective"][RESIDENT])


def validate_reference_environment(env):
    disabled = ("OSDI_CEILING_DIRECT_VIEW", "OSDI_PACKED_FRAME_RETENTION", "OSDI_STRICT_MULTI_SHARE",
                "OSDI_STRICT_STEP_READ_PLAN", "OSDI_JOIN_READY_HISTORY_VIEW",
                "OSDI_STRICT_PARTIAL_SHARED_RANGE", "OSDI_STRICT_PARTIAL_NATIVE_PAGES")
    require(all(env.get(key) == "0" for key in disabled)
            and env.get("OSDI_ONLINE_COHORT_RULE") == "off"
            and env.get("OSDI_TP8_INDEPENDENT_REFERENCE") == "1",
            "independent reference must disable sharing, retained views and their native allocation producer")


def start_diagnostic(args, profile, info):
    lane = args.out / args.lane
    require(not lane.exists(), "diagnostic lane already exists; keep its receipts and use a new lane")
    budget = profile_geometry().budget(profile, arm="full")
    runtime.check_port(args.port)
    free = shutil.disk_usage(args.ssd).free
    require(free >= budget["ssd_cap_bytes"] + 4 * GIB, "insufficient fresh SSD space for diagnostic")
    phase = "materialize"
    try:
        argv, env = materialize(lane, "full", profile, budget, info["cpu_affinity"], args.port,
                                independent=getattr(args, "independent", False), replay=False)
        if getattr(args, "independent", False):
            validate_reference_environment(env)
        ssd = runtime.new_ssd(args, args.lane)
        runtime.init_run(lane, args.lane, profile, "full")
        if args.prices:
            shutil.copyfile(args.prices, lane / "prices.json")
            env["OSDI_H20_WAIT_PRICES"] = f"{RUN}/prices.json"
        env["OSDI_TP8_SHARED_NUMERICS"] = "1"
        env["OSDI_TP8_ATTENTION_DIAGNOSTIC"] = "1"
        write_json(lane / "command.json", {"env": env, "args": argv})
        name = f"osdi-122b-private-diagnostic-{uuid4().hex[:12]}"
        cmd = runtime.container(args, lane, ssd, info["devices"], profile, info["model"], name, env)
        write_json(lane / "launch.json", dict(
            arm="full", ssd=str(ssd), container=name, argv=argv, ssd_free_before_lane=free,
            preflight=digest(args.out / "preflight/preflight.json"),
            scope=SCOPE, labels=list(args.labels), independent=getattr(args, "independent", False),
            complete_mechanism_qualification=False))
        phase = "launch"
        with (lane / "server.log").open("wb") as log:
            process = subprocess.Popen([*cmd, "-u", "-m", "sglang.launch_server", *argv],
                                       stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=bool(args.isolated_rootfs))
            try:
                phase = "wait_ready"
                ranks = runtime.wait_ready(process, lane, args.port, profile)
                print(f"{args.lane} READY {lane}", flush=True)
                phase = "private_branches"
                outputs = private_branches(lane, args.port, profile, budget, ranks,
                                           labels=args.labels, alive=lambda: process.poll() is None)
                phase = "physical_drain"
                after = max(row["ended_ns"] for row in outputs.values()) / 1e9
                drain = evidence.wait_drain(lane, ranks, after, alive=lambda: process.poll() is None)
                write_json(lane / "physical-drain.json", dict(after=after, ranks=drain))
            finally:
                runtime.stop_worker(process, args, name)
        phase = "diagnostic_evidence"
        result = audit_diagnostic(lane, args.labels, independent=getattr(args, "independent", False))
        write_json(lane / "private-branch-check.json", result)
        if not result["pass"]:
            runtime.failure(lane, RuntimeError("private diagnostic evidence did not pass; see private-branch-check.json"))
        print(lane / "private-branch-check.json", flush=True)
        return bool(result["pass"])
    except FileExistsError as error:
        if error.filename != str(lane):
            runtime.failure(lane, error)
        raise
    except BaseException as error:
        if lane.is_dir():
            runtime.failure(lane, error)
            write_json(lane / "diagnostic-failure.json", dict(
                schema=SCHEMA, scope=SCOPE, **{"pass": False}, phase=phase,
                error=repr(error), traceback=traceback.format_exc(), labels=list(args.labels),
                complete_mechanism_qualification=False, formal_ready=False, not_covered=NOT_COVERED))
        raise


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("smoke",), default="smoke",
                        help="accepted for compatibility with run.py smoke job arguments")
    parser.add_argument("--arm", choices=("full",), default="full")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True,
                        help="new source's run root containing its completed preflight")
    parser.add_argument("--ssd", type=Path)
    parser.add_argument("--image", default=runtime.DEFAULT_IMAGE)
    parser.add_argument("--runtime-env", type=Path)
    parser.add_argument("--isolated-rootfs", type=Path)
    parser.add_argument("--gpus")
    parser.add_argument("--profile", type=Path, default=runtime.DEFAULT_PROFILE)
    parser.add_argument("--port", type=int, default=32962)
    parser.add_argument("--prices", type=Path)
    parser.add_argument("--lane")
    parser.add_argument("--independent", action="store_true",
                        help="diagnose the independent Host rolling reference; Full optimizations remain off")
    parser.add_argument("--labels", nargs="+", default=["pure", "mixed"],
                        help="pure, mixed, or pure mixed (comma-separated also accepted)")
    args = parser.parse_args()
    args.lane = args.lane or ("private-reference-diagnostic" if args.independent else "private-diagnostic")
    args.labels = tuple(label for value in args.labels for label in value.split(","))
    if args.labels not in (("pure",), ("mixed",), ("pure", "mixed")):
        parser.error("labels must be pure, mixed, or pure mixed in that order")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.lane):
        parser.error("lane must be one safe directory name")
    for key in ("model", "out", "runtime_env", "isolated_rootfs", "profile", "prices"):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.resolve())
    args.ssd = (args.ssd or args.out).resolve()
    args.arm, args.workload, args.serve_only = "full", None, False
    return args


def main():
    args = parse()
    profile = evidence.read_json(args.profile)
    info = validate_preflight(args, profile)
    return 0 if start_diagnostic(args, profile, info) else 2


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("termination requested")))
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"PRIVATE DIAGNOSTIC FAILED: {error}", file=sys.stderr)
        raise SystemExit(2)
