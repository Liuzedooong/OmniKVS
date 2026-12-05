"""Read-only Full-v5 evidence, using the frozen policy and logical reader.

This module does not run the model or infer physical savings from planner probes.
The original ACK, Host census, physical drain and performance gates stay owners
of their respective conclusions in qc_arm.py.
"""
import ast
from collections import Counter, namedtuple
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS


OVERLAY = "runtime/arms/full/overlay/"
POLICY = OVERLAY + "worker/launch-sources/full_v5_policy.py"
TICKS = {"timing_adder_break", "timing_head_bypass_opportunity"}
Handle = namedtuple("Handle", "rid attempt_id")


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as stream:
        for line, text in enumerate(stream, 1):
            if text.strip():
                yield line, json.loads(text)


def source_module(path, name):
    """Load only a stdlib policy/reader, without creating frozen-tree pycache."""
    module = ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
    return module


def signature(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def nonnegative(value):
    return type(value) is int and value >= 0


@contextmanager
def policy_environment(env):
    names = ("OSDI_FULL_V5_PREFETCH_PERCENT", "OSDI_FULL_V5_PREFETCH_HEAD_PERCENT")
    previous = {k: os.environ.get(k) for k in names}
    try:
        for k in names:
            if k in env:
                os.environ[k] = str(env[k])
        yield
    finally:
        for k, value in previous.items():
            if value is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = value


def final_tick_report(path, actual, drain, output_end):
    """Inclusive counters, current PID, last census and actual last activity."""
    pids = {v["pid"]: str(r) for r, v in actual["ranks"].items()}
    ranks = {str(r): dict(raw=Counter(), repeat=Counter(), final=None,
                         max_sequence=0, last_row_line=None, last_census_line=None,
                         last_non_census_monotonic_ns=0, problems=[])
             for r in actual["ranks"]}
    for line, row in rows(path):
        rank = pids.get(row.get("pid"))
        if rank is None:
            continue
        result = ranks[rank]
        result["last_row_line"] = line
        sequence = row.get("trace_sequence")
        if not nonnegative(sequence):
            result["problems"].append(dict(line=line, reason="invalid_trace_sequence"))
        else:
            result["max_sequence"] = max(result["max_sequence"], sequence)
        event = row.get("event")
        if event == "timing_tick_census":
            result["final"], result["last_census_line"] = row, line
            continue
        stamp = row.get("monotonic_ns")
        if not nonnegative(stamp):
            result["problems"].append(dict(line=line, reason="missing_event_timestamp"))
        else:
            result["last_non_census_monotonic_ns"] = max(result["last_non_census_monotonic_ns"], stamp)
        if event in TICKS:
            result["raw"][event] += 1
        elif event == "timing_tick_repeats":
            source, count = row.get("source_event"), row.get("suppressed_count")
            if source not in TICKS or not nonnegative(count) or count == 0:
                result["problems"].append(dict(line=line, reason="invalid_repeat_record"))
            else:
                result["repeat"][source] += count
            last = row.get("last_monotonic_ns")
            if not nonnegative(last):
                result["problems"].append(dict(line=line, reason="missing_repeat_timestamp"))
            else:
                result["last_non_census_monotonic_ns"] = max(result["last_non_census_monotonic_ns"], last)
    for rank, result in ranks.items():
        final = result["final"] or {}
        coverage, last_event = final.get("coverage_through_monotonic_ns"), final.get("last_event_monotonic_ns")
        checks = dict(
            latest_census_complete=final.get("complete") is True,
            reason_shutdown=final.get("reason") == "shutdown",
            buffer_durable_closed=final.get("buffer_commit") == "flush+fsync+close",
            zero_pending=final.get("pending_suppressed") == 0,
            zero_write_errors=final.get("write_errors") == 0,
            declared_events=set(final.get("covered_events", [])) == TICKS,
            sequence_covers_last=final.get("trace_sequence") == result["max_sequence"],
            no_rows_after_latest_census=result["last_census_line"] is not None
                and result["last_census_line"] == result["last_row_line"],
            coverage_after_outputs=nonnegative(coverage) and coverage >= output_end,
            coverage_after_last_event=nonnegative(coverage) and nonnegative(last_event) and coverage >= last_event,
            coverage_after_observed_activity=nonnegative(coverage) and coverage >= result["last_non_census_monotonic_ns"],
            actual_clean_drain=drain.get("ranks", {}).get(rank, {}).get("full_v4_timing_clean_drain") is True,
            valid_raw_rows=not result["problems"],
        )
        for event in sorted(TICKS):
            raw, repeat = result["raw"][event], result["repeat"][event]
            # Only these two source-declared counters have absent-key=zero.
            checks[event + "_exact_counts"] = all(
                isinstance(final.get(field), dict) and final[field].get(event, 0) == count
                for field, count in (("observed_counts", raw + repeat), ("raw_written_counts", raw),
                                     ("suppressed_counts", repeat), ("reported_suppressed_counts", repeat)))
        result.update(raw=dict(result["raw"]), repeat=dict(result["repeat"]),
                      checks=checks, complete=all(checks.values()))
    return dict(pass_=set(ranks) == set(map(str, range(8))) and all(r["complete"] for r in ranks.values()),
                by_rank=ranks, timestamp_note="Census row timestamp is written after coverage_through; it is not a later actual event.")


def source_binding(source, manifest, contract, mounts, patches):
    problems, checked = [], {}
    if manifest.get("archive_sha256") != contract.get("source_archive_sha256"):
        problems.append("source_archive_contract_mismatch")
    transform_files = ["backend-study/fa3-flashinfer/patch_worker.py", "h20_tuning.py",
                       "full_v2_patches.py", "full_v8_patches.py", "backend_integration.py"]
    for name in transform_files:
        if sha256((source/name).read_bytes()).hexdigest() != manifest["files"][name]:
            raise ValueError("Unverified materialization transform source: " + name)
    sys.path.insert(0, str(source/"backend-study/fa3-flashinfer"))
    sys.path.insert(0, str(source))
    reference = source_module(source/transform_files[0], "_full_v8_reference_transform")
    tuning = source_module(source/"h20_tuning.py", "_full_v8_h20_transform")
    v2 = source_module(source/"full_v2_patches.py", "full_v2_patches")
    v8 = source_module(source/"full_v8_patches.py", "_full_v8_final_transform")
    scheduler = "env/sglang/lib/python3.12/site-packages/sglang/srt/managers/scheduler.py"
    schedule_policy = "env/sglang/lib/python3.12/site-packages/sglang/srt/managers/schedule_policy.py"
    ceiling = "worker/launch-sources/ceiling_guard.py"
    transforms = {
        scheduler: [("patch_worker.patch_full_scheduler", reference.patch_full_scheduler),
                    ("full_v2_patches.patch_scheduler", v2.patch_scheduler),
                    ("full_v8_patches.patch_scheduler", v8.patch_scheduler)],
        schedule_policy: [("full_v2_patches.patch_schedule_policy", v2.patch_schedule_policy)],
        ceiling: [("patch_worker.patch_full_ceiling_guard", reference.patch_full_ceiling_guard),
                  ("h20_tuning.patch_ceiling_guard", tuning.patch_ceiling_guard),
                  ("full_v2_patches.patch_ceiling", v2.patch_ceiling),
                  ("full_v8_patches.patch_ceiling", v8.patch_ceiling)],
    }
    required = dict(manifest["source_changes"])
    for name in [POLICY, *transform_files, *[OVERLAY+name for name in transforms],
                 OVERLAY+"worker/launch-sources/tp2-storage/publish_frontier.py",
                 OVERLAY+"worker/launch-sources/bench/observability/publish_frontier.py"]:
        required[name] = manifest["files"][name]
    for name, expected in required.items():
        raw = (source/name).read_bytes();digest = sha256(raw).hexdigest()
        checked[name] = dict(expected=expected, actual=digest, pass_=digest==expected)
        if digest != expected:
            problems.append("changed_source_hash:"+name)
        if name.startswith(OVERLAY):
            deployed = name[len(OVERLAY):]
            expected_mounted = digest
            if deployed in transforms:
                body = raw.decode();replayed = []
                for label, transform in transforms[deployed]:
                    before = sha256(body.encode()).hexdigest();body = transform(body)
                    replayed.append(dict(path=deployed, patcher=label, before_sha256=before,
                                         after_sha256=sha256(body.encode()).hexdigest()))
                actual = [p for p in patches.get("patches",[]) if p.get("path")==deployed]
                if actual != replayed:
                    problems.append("transform_receipt_mismatch:"+deployed)
                expected_mounted = sha256(body.encode()).hexdigest()
                checked[name].update(replayed_transforms=replayed, recorded_transforms=actual)
            checked[name].update(expected_mounted_sha256=expected_mounted,
                mounted_sha256=mounts.get("effective",{}).get(deployed))
            if checked[name]["mounted_sha256"] != expected_mounted:
                problems.append("mounted_policy_hash:"+deployed)
    locations = {}
    for name in (POLICY,"full_v2_patches.py","full_v8_patches.py"):
        locations[name] = {n.name:n.lineno for n in ast.walk(ast.parse((source/name).read_text()))
                          if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    return dict(pass_=not problems, problems=problems, files=checked, function_lines=locations,
                scheduler_transform=checked[OVERLAY+scheduler]["recorded_transforms"],
                source_archive_sha256=manifest["archive_sha256"])


def reservation_expected(policy, row, page):
    """Replay the actual pure function on the recorded local slot snapshot."""
    request = Handle(row["rid"], row["attempt_id"])
    head = None if row["queue_head"] is None else Handle(*row["queue_head"])
    queue = [] if head is None else [NS(cache_request_handle=head, finished=lambda: False)]
    held = row["held_requests"]
    holds = {i: NS(loaded_tokens=row["held_tokens"] if i == 0 else 0) for i in range(held)}
    if not held and row["held_tokens"] != 0:
        raise ValueError("held_tokens_without_holder")
    tree = NS(page_size=page, cache_controller=NS(mem_pool_host=NS(size=row["host_token_capacity"]),
              prefetch_tokens_occupied=row["occupied_tokens"]), _full_v4_scheduler=NS(waiting_queue=queue),
              _ready_holds=NS(holds=holds), ongoing_prefetch=dict.fromkeys(range(row["inflight_requests"])))
    _, expected, _ = policy.prefetch_reservation(tree, request, row["requested_tokens"])
    # JSON arrays and native tuples represent the same request identity.
    return json.loads(json.dumps(expected))


def compare_rank_sequences(sequences):
    counts = {r: len(v) for r, v in sequences.items()}
    if any(v == 0 for v in counts.values()):
        return dict(pass_=None, status="unknown_missing_mechanism_records", counts_by_rank=counts)
    digests = {r: signature(v) for r, v in sequences.items()}
    agreed = len(set(digests.values())) == 1 and len(digests) == 8
    return dict(pass_=agreed, status="agree" if agreed else "mismatch", counts_by_rank=counts,
                ordered_identity_sha256_by_rank=digests)


def mechanism_records(host_rows, timing_rows, actual, policy, page, env):
    pids = {v["pid"]: str(r) for r, v in actual["ranks"].items()}
    ranks = {str(r): dict(boundary=[], frontier=[], reservations=[], escapes=[], problems=[])
             for r in actual["ranks"]}
    for number, row in host_rows:
        rank = pids.get(row.get("pid"))
        if rank is not None:
            key = {"full_v5_boundary_insert": "boundary", "osdi_frontier_step": "frontier"}.get(row.get("event"))
            if key:
                ranks[rank][key].append(dict(line=number, record=row))
    for number, row in timing_rows:
        rank = pids.get(row.get("pid"))
        if rank is not None:
            key = {"full_v5_prefetch_reservation": "reservations", "full_v5_deferred_native_progress": "escapes"}.get(row.get("event"))
            if key:
                ranks[rank][key].append(dict(line=number, record=row))
    boundary_sequences, reservation_sequences = {}, {}
    totals = {}
    for rank, data in ranks.items():
        problems = data["problems"]
        boundary_sequences[rank], reservation_sequences[rank] = [], []
        probe = Counter()
        previous_cumulative = (0, 0, 0)
        known_hashes = set()
        for item in data["boundary"]:
            row = item["record"]
            try:
                key, prompt = row["key_tokens"], row["prompt_end"]
                assert nonnegative(key) and key > 0 and key % page == 0 and nonnegative(prompt)
                assert prompt % page == 0 and type(row["chunked"]) is bool
                depths = sorted(d for d in ({prompt} if row["chunked"] else {prompt, key}) if 0 < d <= key and d % page == 0)
                assert row["boundary_depths"] == depths
                assert len(row["boundary_hashes"]) == len(depths) and all(isinstance(h, str) and h for h in row["boundary_hashes"])
                known_hashes.update(row["boundary_hashes"])
                assert row["known_boundary_count"] == len(known_hashes)
                fields = ("spec_calls", "state_specs_kept", "state_specs_pruned")
                counts = tuple(row[k] for k in fields)
                cumulative = tuple(row["cumulative_" + k] for k in fields)
                assert all(nonnegative(n) for n in counts + cumulative)
                assert counts[1] + counts[2] <= counts[0] and cumulative[1] + cumulative[2] <= cumulative[0]
                assert all(c - old >= n for c, old, n in zip(cumulative, previous_cumulative, counts))
                assert row["counts_are_planner_probes_not_physical_writes"] is True
                previous_cumulative = cumulative
                probe.update(dict(zip(fields, counts)))
                boundary_sequences[rank].append({k: row[k] for k in
                    ("key_tokens", "prompt_end", "chunked", "boundary_depths", "boundary_hashes", "known_boundary_count")})
            except (KeyError, AssertionError, TypeError, ValueError) as error:
                problems.append(dict(file="host-compression.jsonl", logical_line=item["line"], event=row.get("event"), reason="invalid_boundary_record", detail=str(error)))
        frontier_retained = 0
        for item in data["frontier"]:
            row = item["record"]
            try:
                assert row["persistent_state_policy"] == "request_prompt_boundaries"
                assert nonnegative(row["prompt_end"]) and row["prompt_end"] % page == 0
                assert all(nonnegative(d) and d > 0 and d % page == 0 and d in row["action_depths"]
                           for d in row["persistent_state_depths"])
                frontier_retained += len(row["persistent_state_depths"])
                # Earlier real boundaries remain valid: depth alone does not
                # identify a content hash, and is not restricted to this insert.
            except (KeyError, AssertionError, TypeError, ValueError) as error:
                problems.append(dict(file="host-compression.jsonl", logical_line=item["line"], event=row.get("event"), reason="invalid_frontier_policy", detail=str(error)))
        host = Counter()
        with policy_environment(env):
            for item in data["reservations"]:
                row = item["record"]
                try:
                    for k in ("host_token_capacity", "occupied_tokens", "requested_tokens", "held_tokens", "held_requests", "inflight_requests"):
                        assert nonnegative(row[k])
                    assert type(row["allowed"]) is bool and type(row["local_allowed"]) is bool
                    expected = reservation_expected(policy, row, page)
                    assert all(row[k] == v for k, v in expected.items())
                    reservation_sequences[rank].append({k: row[k] for k in
                        ("rid", "attempt_id", "queue_head", "is_head", "percent", "host_token_capacity", "requested_tokens", "allowed")})
                    host["allowed" if row["allowed"] else "rejected"] += 1
                    host["head" if row["is_head"] else "non_head"] += 1
                    host["empty_exception_eligible"] += int(row["empty_progress_exception"])
                    host["empty_exception_allowed"] += int(row["empty_progress_exception"] and row["allowed"])
                except (KeyError, AssertionError, TypeError, ValueError) as error:
                    problems.append(dict(file="prefetch-timing.jsonl", line=item["line"], event=row.get("event"), reason="reservation_actual_function_mismatch", detail=str(error)))
        escape = Counter()
        for item in data["escapes"]:
            row = item["record"]
            try:
                assert row["reason"] == "no_forward_releaser_no_operation" and row["owned_prefetch_frames_dropped"] == 0
                assert nonnegative(row["release_epoch"]) and (row["storage_hit_end"] is None or nonnegative(row["storage_hit_end"]))
                assert type(row["unissued_known_endpoint_abandoned"]) is bool
                assert row["unissued_known_endpoint_abandoned"] == (row["storage_hit_end"] is not None)
                escape["unissued_known_endpoint_abandoned"] += int(row["unissued_known_endpoint_abandoned"])
            except (KeyError, AssertionError, TypeError, ValueError) as error:
                problems.append(dict(file="prefetch-timing.jsonl", line=item["line"], event=row.get("event"), reason="invalid_native_escape", detail=str(error)))
        totals[rank] = dict(
            boundary_event_count=len(data["boundary"]) if data["boundary"] else None,
            planner_probes=dict(insert_window_sums=dict(probe) if data["boundary"] else None,
                                last_observed_cumulative=dict(zip(("spec_calls", "state_specs_kept", "state_specs_pruned"), previous_cumulative)) if data["boundary"] else None,
                                unit="planner probes per rank; windows and inclusive cumulative must not be added",
                                final_background_probe_total=None),
            frontier=dict(observed_step_count=len(data["frontier"]) if data["frontier"] else None,
                          observed_state_part_mentions=frontier_retained if data["frontier"] else None),
            host_reservation=dict(event_count=len(data["reservations"]) if data["reservations"] else None,
                **{k: host[k] if data["reservations"] else None for k in
                   ("allowed", "rejected", "head", "non_head", "empty_exception_eligible", "empty_exception_allowed")}),
            native_escape=dict(observed_event_count=len(data["escapes"]) if data["escapes"] else None,
                               observed_unissued_endpoint_abandoned=escape["unissued_known_endpoint_abandoned"] if data["escapes"] else None,
                               status="observed" if data["escapes"] else "not_observed_unknown_total"),
            problems=problems)
    boundary_agreement = compare_rank_sequences(boundary_sequences)
    reservation_agreement = compare_rank_sequences(reservation_sequences)
    unanimous = None
    if reservation_agreement["pass_"] is True and all(
            len(reservation_sequences[r]) == len(ranks[r]["reservations"]) for r in ranks):
        unanimous = all(all(ranks[r]["reservations"][i]["record"]["local_allowed"] for r in ranks)
                        == ranks["0"]["reservations"][i]["record"]["allowed"]
                        for i in range(len(ranks["0"]["reservations"])))
    all_problems = [dict(rank=r, **problem) for r, d in ranks.items() for problem in d["problems"]]
    if boundary_agreement["pass_"] is not True:
        all_problems.append(dict(reason="boundary_8rank_identity_" + boundary_agreement["status"]))
    if reservation_agreement["pass_"] is not True or unanimous is not True:
        all_problems.append(dict(reason="Host_8rank_identity_or_unanimous_unknown_or_mismatch"))
    return dict(by_rank=totals, rank_agreement=dict(boundary=boundary_agreement,
        Host_reservation=reservation_agreement, Host_allowed_equals_all_rank_local_allowed=unanimous),
        validation_pass=not all_problems, problems=all_problems)


def report(lane, source, actual, contract, manifest):
    command = read(lane / "command.json")
    env = command["env"]
    expected = contract["full_v5"]["activation_env"]
    activation = {k: dict(expected=v, actual=env.get(k), pass_=env.get(k) == v) for k, v in expected.items()}
    binding = source_binding(source, manifest, contract, read(lane / "mounts.json"), read(lane / "backend-patches.json"))
    policy = source_module(source / POLICY, "_full_v5_qc_frozen_policy")
    reader = source_module(source / "full_v2_trace_format.py", "_full_v5_qc_logical_reader")
    page = int(command["args"][command["args"].index("--page-size") + 1])
    host = enumerate(reader.expand_events(row for _, row in rows(lane / "host-compression.jsonl")), 1)
    result = mechanism_records(host, rows(lane / "prefetch-timing.jsonl"), actual, policy, page, env)
    activation_checked = all(v["pass_"] for v in activation.values())
    result["problems"].extend(dict(reason=v) for v in binding["problems"])
    if not activation_checked:
        result["problems"].append(dict(reason="activation_environment_mismatch_or_missing"))
    result.update(schema="full_v5_mechanism_validation_v1", activation=activation, source_binding=binding,
                  page_tokens=page, validation_pass=activation_checked and binding["pass_"] and result["validation_pass"])
    result["summary"] = dict(activation_checked=activation_checked, source_binding_checked=binding["pass_"],
        rank_agreement=result["rank_agreement"], by_rank=result["by_rank"], validation_pass=result["validation_pass"],
        physical_state_writes=None, SSD_saved_GB_from_probes=None,
        units=dict(boundary="logical insert events per rank", planner="planner probes, not physical copies/writes",
                   Host="reservation decisions and native anchor Host-pool token slots, not total Host physical bytes",
                   native_escape="observed unissued-endpoint decisions, not consumed cache hits"))
    result["limits"] = [
        "Activation env is a declaration; frozen source/mounted hashes and observed eight-rank mechanism records are checked separately.",
        "The boundary registry is synchronized by content identity; historical real endpoints stay eligible. A frontier depth alone cannot prove its content identity or actual state bytes.",
        "Insert probe windows omit intervening/background calls; last observed cumulative is not a final whole-run physical-write census. Never add windows to inclusive cumulative or convert probes to saved GB.",
        "39%/65% are page-aligned anchor Host token-slot reservations. Ready holds + inflight occupancy + requested span and the 3/4 request window are included. Empty occupancy may allow a larger single request, subject to native physical allocation.",
        "Native escape abandons only an unissued endpoint with no forward releaser; it is not a lossless consumed cache hit. No owned prefetch frames are dropped according to this event.",
        "The frozen retry path uses release epoch/priority and strictly earlier releasers. These control-flow properties are source-backed; escape records alone do not reconstruct every retry or releaser state.",
        "A missing mechanism event is unknown, not zero. Allowed/rejected and exception subcounts are known within observed reservation rows; no positive-exception/escape/pruning quota is imposed.",
        "Eight rank rows are not independent requests. This analysis adds no GPU numerical proof and does not replace original ACK, Host/tick census, debt or physical drain checks.",
    ]
    return result
