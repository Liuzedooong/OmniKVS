"""Audit actual mechanism receipts from each independently identifiable TP worker."""
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import time

from assemble import ORIGINS, REPLAY_ENV, digest, write_json
from ack_witnesses import ack_witnesses
from osdi_tp8_geometry import require

RANKS = set(range(8))
DRAIN = set(("native_ack_count native_ongoing_write ssd_backup_queued ssd_prefetch_queued "
             "ssd_backup_inflight ssd_prefetch_inflight gpu_captures_pending cpu_jobs_pending "
             "raw_leases_active raw_reserved_bytes raw_waiters ready_holds_active serial_publication_debt "
             "ssd_cleaner_active").split())
CODEC_DRAIN = {"gpu_captures_pending", "cpu_jobs_pending", "raw_leases_active",
               "raw_reserved_bytes", "raw_waiters"}
TRACE_FILES = ("host-compression.jsonl", "quiescence.jsonl", "prefetch-timing.jsonl",
               "rev18-ssd.jsonl", "residency.jsonl", "native-affine.jsonl", "ordinary-decode-page-epochs.jsonl",
               "rev16-metrics.jsonl", "rev17-telemetry.jsonl", "rev19-scheduler.jsonl")


def read_json(path):
    return json.loads(path.read_text())


def rows(path, live=False):
    if not path.is_file():
        return
    with path.open("rb") as stream:
        for line in stream:
            if live and not line.endswith(b"\n"):
                break
            row = json.loads(line)
            require(isinstance(row, dict), f"invalid trace row in {path.name}")
            yield row


def rank_receipts(run):
    reports = {i: read_json(run / f"rank-{i}-ready.json") for i in sorted(RANKS)}
    require(all(r == d["rank"] and d["tp_size"] == 8 for r, d in reports.items())
            and len({d["pid"] for d in reports.values()}) == 8, "invalid rank readiness receipts")
    return reports


def drain_ok(row):
    comps = row.get("components", {})
    optional = {"ready_holds_active", "ssd_cleaner_active"}
    if row.get("mode") == "NATIVE_RAW":
        optional |= CODEC_DRAIN | {"serial_publication_debt"}
    return (DRAIN <= comps.keys()
            and all(comps[k]["applicable"] for k in DRAIN - optional)
            and comps["ssd_cleaner_active"]["applicable"] == (row.get("tp_rank", 0) == 0)
            and all(c["known"] and c["count"] == 0 for c in comps.values() if c["applicable"]))


def wait_drain(run, ranks, after, timeout=300, alive=None):
    pids = {report["pid"]: rank for rank, report in ranks.items()}
    last = {}
    offset = 0
    trace = run / "quiescence.jsonl"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if alive is not None and not alive():
            write_json(run / "drain-failure.json", last)
            raise RuntimeError("serving container exited before physical drain; see server.log")
        if trace.is_file():
            with trace.open("rb") as stream:
                stream.seek(offset)
                for line in iter(stream.readline, b""):
                    if not line.endswith(b"\n"):
                        break
                    offset = stream.tell()
                    row = json.loads(line)
                    if (row.get("event") == "rev15_quiescence" and row.get("pid") in pids
                            and row.get("time_unix", 0) >= after and row.get("tp_rank") == pids[row["pid"]]):
                        last[row["tp_rank"]] = row
        if set(last) == RANKS and all(drain_ok(row) for row in last.values()):
            return last
        time.sleep(.5)
    write_json(run / "drain-failure.json", last)
    raise TimeoutError("eight fresh zero-pending physical receipts were not observed")


def items(events, name):
    return [row for row in events if row.get("event") == name]


def ssd_pairs(events):
    committed = {(r["rid"], r["attempt_id"], r["loaded_start"], r["loaded_tokens"]): r
                 for r in items(events, "tp2_ssd_native_host_commit") if r["loaded_tokens"] > 0
                 and r.get("synchronized_aux_hits")}
    adopted = {(r["rid"], r["attempt_id"], r["loaded_start"], r["loaded_tokens"])
               for r in items(events, "tp2_ssd_native_span_taken") if r["loaded_tokens"] > 0}
    return {(*key, committed[key]["logical_keys_sha256"]) for key in adopted & committed.keys()}


def host_pairs(events):
    pending, finished = {}, set()
    for row in events:
        event = row.get("event")
        if event not in {"tp2_native_restore_queued", "tp2_native_restore_h2d_ack"}:
            continue
        key = row["node"], row["receipt_id"]
        if event == "tp2_native_restore_queued":
            pending[key] = row
        else:
            queued = pending.pop(key, None)
            if (queued and queued["monotonic_ns"] <= row["monotonic_ns"]
                    and queued["kv_tokens"] > 0 and queued["recurrent_source_refs"] > 0):
                finished.add((queued["rid"], queued["attempt_id"], queued["kv_tokens"]))
    return finished


def paired_forwards(events):
    reports = items(events, "missing_suffix_strict_multi_forward")
    gpu = items(events, "hq_cuda_interval")
    choices = {}
    for step in reports:
        if (step.get("phase") != "decode" or step.get("shared_rows", 0) < 2
                or step.get("ordinary_rows", 0) < 1 or step.get("host_expanded_pages", 0) <= 0):
            continue
        readers = tuple(sorted(step["private_rids"]))
        plan_id = step.get("history_plan_id")
        for sample in gpu:
            ids = tuple(sorted(sample.get("rids") or ()))
            same_forward = (step.get("forward_iter") is not None
                            and step["forward_iter"] == sample.get("forward_iter"))
            same_plan = plan_id and plan_id in sample.get("calibration_plan_ids", ())
            if (sample.get("dense") == "TritonAttnBackend"
                    and sample.get("operation") == "strict_triton_decode"
                    and sample.get("end_ns", 0) > sample.get("start_ns", 0)
                    and (same_forward or same_plan)
                    and set(readers) < set(ids) and sample.get("forward_iter") is not None):
                common = (sample["forward_iter"], readers, ids, step["step"])
                choices[common] = step
    return choices


def mixed_graph_witnesses(events, dense_layers):
    """Join the on-device ordinary-row check to the same real CUDA graph replay."""
    graphs = items(events, "missing_suffix_decode_graph_replay")
    violations = [r for r in graphs if r.get("private_owner_count") != 1
                  or not 1 <= r.get("batch_size", 0) <= r.get("graph_batch_size", 0) <= 8]
    violations.extend(r for r in items(events, "missing_suffix_strict_multi_forward")
                      if r.get("phase") == "decode" and
                      (len(r.get("private_rids", [])) != 1 or r.get("batch_rows", 0) > 8))
    violations.extend(r for r in items(events, "missing_suffix_bound")
                      if len(set(r.get("active_private_rids", ())) | set(r.get("pending_private_rids", ()))) != 1)
    forbidden = {"capture_bucket", "missing_or_unsupported_cpu_owners", "scheduler_or_owner_busy"}
    violations.extend(r for r in events if r.get("event") in {
        "missing_suffix_decode_graph_ineligible", "native_handoff_declined"} and r.get("reason") in forbidden)
    samples = {r["forward_iter"]: r for r in items(events, "hq_cuda_interval")
               if r.get("forward_iter") is not None and r.get("dense") == "TritonAttnBackend"
               and r.get("operation") == "strict_triton_decode" and r.get("used_graph") is True
               and r.get("end_ns", 0) > r.get("start_ns", 0)}
    checked = {}
    for row in items(events, "tp8_native_peer_numerics"):
        forward, owner = row["forward_iter"], row["rid"]
        sample = samples.get(forward, {})
        rids = tuple(row["rids"])
        ordinary = tuple(r for r in rids if r != owner)
        if (row.get("passed") is not True or row.get("mismatched_bf16_words") != [0] * len(ordinary)
                or not ordinary or len(rids) != len(set(rids)) or owner not in rids
                or tuple(row["ordinary_rids"]) != ordinary):
            violations.append(row)
            continue
        if tuple(sample.get("rids", ())) != rids or not any("-peer-" in r for r in ordinary):
            continue
        bucket = row["graph_batch_size"]
        if any(g.get("forward_iter") == forward and g.get("private_rids") == [owner]
               and g.get("rid") == owner and g.get("private_owner_count") == 1
               and g.get("unchanged_gdn_graph") is True and g.get("layer_calls") == dense_layers
               and g.get("batch_size") == len(rids) and g.get("graph_batch_size") == bucket
               and sample.get("graph_bs") == bucket and len(rids) <= bucket <= 8 for g in graphs):
            checked[(forward, owner, rids, bucket, row["layer"])] = row
    return checked, violations


def classified(evidence, *, expected=True, failed=False):
    return {"status": "失败" if failed else "已触发" if evidence else "未触发",
            "required": expected, "witness": evidence}


def joined_numerics(events, batches):
    numerics = items(events, "tp8_shared_row_numerics")
    matched = {}
    for batch in batches:
        forward, readers, _, _ = batch
        grouped = defaultdict(dict)
        for row in numerics:
            if (row.get("passed") is True and row.get("forward_iter") == forward
                    and tuple(sorted(row["readers"])) == readers and row["rid"] in readers):
                grouped[(row["layer"], row["begin"], row["end"])][row["rid"]] = row
        for segment, checks in grouped.items():
            if set(checks) == set(readers):
                matched[(batch, segment)] = list(checks.values())
    return matched


def verified_sse(path, expected, outcome):
    from workload import cache_tokens, sse_update

    tokens, count, done, counts = [], 0, False, {}
    with path.open("rb") as log:
        for line in log:
            if not line.startswith(b"data:"):
                continue
            value = line[5:].strip()
            if value == b"[DONE]":
                done = True
                break
            count, meta = sse_update(json.loads(value), expected["rid"], tokens, count)
            cache_tokens(meta, counts)
    return (done and tokens == outcome["tokens"] and count == expected["max_new_tokens"]
            and counts == outcome.get("cache_tokens") and outcome["sse_sha256"] == digest(path))


def expected_cache(contract, outcomes, request, tier):
    expected = contract.get(request, {}).get("cache_expectation", {})
    require(expected.get("tier") == tier and type(expected.get("min_tokens")) is int
            and expected["min_tokens"] > 0, f"missing {tier} adoption contract for {request}")
    actual = outcomes[request]["cache_tokens"].get(tier, 0)
    return actual >= expected["min_tokens"]


def replay_gpu_trace(events, reports, contract):
    pids = {report["pid"]: rank for rank, report in reports.items()}
    known = {row["rid"] for row in contract.values()}
    steps = defaultdict(dict)
    issues = []
    for row in events:
        if row.get("event") != "hq_cuda_interval" or row.get("operation") != "prefill":
            continue
        rids = row.get("rids")
        if not isinstance(rids, list) or any(type(rid) is not str for rid in rids):
            if row.get("pid") in pids:
                issues.append({"pid": row["pid"], "reason": "invalid prefill request identities"})
            continue
        if not known.intersection(rids):
            continue
        rank, forward = pids.get(row.get("pid")), row.get("forward_iter")
        lens, decoding = row.get("extend_lens"), row.get("decoding_rids")
        total, start, end = row.get("extend_tokens"), row.get("start_ns"), row.get("end_ns")
        if (rank is None or row.get("tp_rank", rank) != rank or type(forward) is not int
                or rank in steps[forward] or len(set(rids)) != len(rids)
                or not isinstance(lens, list) or len(rids) != len(lens)
                or any(type(size) is not int or size < 0 for size in lens)
                or type(total) is not int or total <= 0 or sum(lens) != total
                or not isinstance(decoding, list) or any(type(rid) is not str for rid in decoding)
                or not set(decoding) <= set(rids) or len(set(decoding)) != len(decoding)
                or type(start) is not int or type(end) is not int or end <= start
                or row.get("dense") != "TritonAttnBackend" or row.get("linear") != "GDNAttnBackend"):
            issues.append({"rank": rank, "forward": forward, "rids": rids})
            continue
        steps[forward][rank] = (tuple(zip(rids, lens)), tuple(decoding)), (end - start) / 1e6

    per_request = {rid: {"steps": 0, "prefill_input_tokens": 0,
                         "batch_gpu_ms_by_rank": {i: 0. for i in RANKS}} for rid in sorted(known)}
    for forward, by_rank in steps.items():
        if by_rank.keys() != RANKS or len({pair[0] for pair in by_rank.values()}) != 1:
            issues.append({"forward": forward, "ranks": sorted(by_rank), "reason": "incomplete or divergent TP receipt"})
            continue
        members, decoding = by_rank[0][0]
        for rid, size in members:
            if rid not in known or rid in decoding or size == 0:
                continue
            request = per_request[rid]
            request["steps"] += 1
            request["prefill_input_tokens"] += size
            for rank, (_, duration) in by_rank.items():
                request["batch_gpu_ms_by_rank"][rank] += duration
    return {"pass": not issues and all(row["steps"] > 0 for row in per_request.values()),
            "requests": per_request, "issues": issues,
            "scope": ("CUDA stream interval around the worker prefill, including possible gaps between launches. "
                      "Requests that share a batch share that interval.")}


def audit(run, reference=None):
    reports = rank_receipts(run)
    pids = {row["pid"]: rank for rank, row in reports.items()}
    evidence = defaultdict(list)
    global_events = []
    for name in TRACE_FILES:
        for event in rows(run / name):
            rank = pids.get(event.get("pid"))
            if rank is None:
                global_events.append(event)
                continue
            require(event.get("tp_rank", rank) == rank, f"rank identity mismatch for {name}")
            evidence[rank].append(event)
    contract = read_json(run / "requests.json")
    outcomes = read_json(run / "outputs.json")
    require(set(outcomes) == set(contract), "requests and SSE outputs differ")
    for key, output in outcomes.items():
        require(verified_sse(run / "sse" / f"{key}.sse", contract[key], output), f"{key} output receipt drift")
    drain = read_json(run / "physical-drain.json")
    require(drain["after"] >= max(o["ended_ns"] for o in outcomes.values()) / 10**9,
            "drain fence predates the final SSE")
    arm = read_json(run / "mounts.json")["arm"]
    full = arm == "full"
    command_path = run / "command.json"
    # Historical fixtures predate command receipts and used late Strong-GG.
    timing_policy = (read_json(command_path)["env"].get("OSDI_PREFETCH_TIMING", "late")
                     if command_path.exists() else "late")
    require(timing_policy in {"early", "late"}, "unknown prefetch timing policy")
    # User policy (2026-12-02): keep the original raw cache policy. A miss is
    # an observed baseline outcome, not a reason to tune its cache split.
    cache_adoption_required = arm != "raw"
    pipeline = arm in {"full", "strong-gg"}
    mixed_expected = full and not read_json(run / "mounts.json")["independent"]
    ssd_used = expected_cache(contract, outcomes, "ssd-return", "storage")
    host_used = expected_cache(contract, outcomes, "host-return", "host")
    if full:
        expected = contract["successor"]["cache_expectation"]
        producer = contract[expected["producer"]]
        require(expected["min_tokens"] > producer["prompt_tokens"], "successor fence does not reach producer decode")
        successor_used = expected_cache(contract, outcomes, "successor", "total")
    profile = read_json(run / "profile.json")
    report = {}
    all_ssd, all_host, all_batches, all_private, all_successors, all_acks = [], [], [], [], [], []
    keys, cleaners = set(), []
    for rank in sorted(RANKS):
        ev = evidence[rank]
        latest = drain["ranks"].get(str(rank), {})
        aged = latest.get("time_unix", 0) >= drain["after"]
        ssd = {record for record in ssd_pairs(ev) if ssd_used and record[0] == contract["ssd-return"]["rid"]}
        restored = host_pairs(ev)
        host = {record for record in restored if host_used and record[0] == contract["host-return"]["rid"]}
        batches, violations = mixed_graph_witnesses(ev, len(reports[rank]["dense_layers"])) if full else ({}, [])
        all_ssd.append(ssd)
        all_host.append(host)
        all_batches.append(set(batches))
        namespace = items(ev, "osdi_tp_storage_ssd_verified")
        ns = namespace[0] if len(namespace) == 1 else {}
        sample_keys = set(ns.get("component_key_examples", []))
        ns_ok = len(sample_keys) == 4 and not (keys & sample_keys) and ns.get("key_suffix", "").endswith(f"_{rank}_8")
        keys |= sample_keys
        if ns.get("cleaner_owner"):
            cleaners.append(rank)
        private = items(ev, "missing_suffix_authenticated")
        admitted = {x["rid"] for x in items(ev, "missing_suffix_admitted")}
        adopted = [x for x in private if x["rid"] in admitted and x["missing_tokens"] > 0
                   and {a["kind"] for a in x.get("state_components", [])} == {"temporal", "conv"}
                   and x.get("proved_host_pages", 0) > 0]
        all_private.append({(r["rid"], r["anchor_hash"], r["head_tokens"], r["missing_tokens"])
                            for r in adopted})
        plans = {row["plan_id"] for row in items(ev, "history_plan_quote") if row.get("tp2_price_status") in
                 {"work_incumbent", "no_tp2_price"}}
        submits = {row["plan_id"] for row in items(ev, "history_plan_submit") if row.get("status") == "committed"}
        executed = {row["plan_id"] for row in items(ev, "history_plan_executed")}
        successor = {(rid, attempt, size) for rid, attempt, size in restored
                     if full and successor_used and rid == contract["successor"]["rid"]}
        all_successors.append(successor)
        hbm = latest.get("hbm", {})
        hbm_ok = (0 < hbm.get("peak_allocated_bytes", 0) <= hbm.get("peak_reserved_bytes", 0)
                  < hbm.get("total_bytes", 0)
                  and hbm.get("free_bytes", 0) >= profile["hbm_headroom_mib_per_rank"] * 2**20)
        ack = ack_witnesses(ev) if pipeline else None
        all_acks.append(set(ack['logical_ids']) if ack and ack['pass_'] else set())
        ack_summary = ({key: value for key, value in ack.items()
                        if key not in {'logical_ids', 'partial_owner_ids'}} if ack else None)
        if ack:
            ack_summary['logical_ids_sha256'] = sha256(json.dumps(ack['logical_ids'], separators=(',', ':')).encode()).hexdigest()
        stats = {
            "hbm": classified(hbm if hbm_ok else [], failed=not hbm_ok),
            "ssd_namespace": classified(sorted(sample_keys) if ns_ok else [], failed=not ns_ok),
            "four_component_async_ack": classified(ack_summary if ack and ack['pass_'] else [],
                                                   expected=pipeline, failed=bool(ack and ack['problems'])),
            "ack_evidence_problems": classified(ack['problems'] if ack else [], expected=False,
                                                failed=bool(ack and ack['problems'])),
            "incremental_publication": classified(len(items(ev, "osdi_frontier_step")), expected=pipeline),
            "plain_hichq4": classified(len(items(ev, "plain_hichq4_encoder")), expected=arm == "naive",
                                        failed=arm == "raw" and bool(items(ev, "plain_hichq4_encoder"))),
            "native_allocator": classified(reports[rank].get("allocator_backend") == "native"
                                           and reports[rank].get("custom_native_modules") == [],
                                           expected=arm == "naive"),
            "ssd_adoption": classified(sorted(ssd), expected=cache_adoption_required),
            "host_adoption": classified(sorted(host), expected=cache_adoption_required),
            "late_read": classified(len([r for r in items(ev, "timing_issue") if r.get("where") != "enqueue"]),
                                    expected=arm == "strong-gg" and timing_policy == "late"),
            "early_enqueue": classified(len([r for r in items(ev, "timing_issue") if r.get("where") == "enqueue"]),
                                        expected=arm == "strong-gg" and timing_policy == "early"),
            "bounded_waves": classified(len(items(ev, "osdi_restore_wave_verified")), expected=False),
            "ordinary_direct": classified(len(items(ev, "osdi_native_batch_kv_group")), expected=False),
            "pure_host": classified(sorted({r["rid"] for r in adopted if r["head_tokens"] == 0
                                            and r["rid"].startswith("smoke-pure-reader-")}), expected=full),
            "mixed_prefix": classified(sorted({r["rid"] for r in adopted if r["head_tokens"] > 0
                                               and r["rid"].startswith("smoke-mixed-reader-")}), expected=full),
            "native_affine": classified(len(items(ev, "native_affine_forward_done")), expected=False),
            "decode_page_table": classified(len(items(ev, "ordinary_decode_page_graph_replayed")), expected=False),
            "mixed_graph_stock_peer_numerics": classified(list(batches.values()), expected=mixed_expected),
            "single_rolling_graph_limits": classified(len(items(ev, "missing_suffix_decode_graph_replay")),
                                                       expected=full, failed=bool(violations)),
            "graph_fallback": classified([r.get("reason") for r in items(ev, "missing_suffix_decode_graph_ineligible")],
                                         expected=False),
            "packed_frames_read": classified([r for r in items(ev, "missing_suffix_strict_multi_forward")
                                               if r.get("packed_cache_gpu_source_pages", 0) > 0], expected=False),
            "native_view_direct_read": classified([r for r in items(ev, "missing_suffix_strict_multi_forward")
                                                    if r.get("native_direct_pages", 0) > 0], expected=False),
            "extended_wait": classified([r for r in items(ev, "missing_suffix_wait_for_native_cost")
                                          if r.get("reason") == "measured_extended_release"], expected=False),
            "promotion": classified(len(items(ev, "missing_suffix_promoted")), expected=False),
            "joint_work_plan": classified(sorted(plans & submits & executed), expected=False),
            "successor_endpoint": classified(sorted(successor), expected=full),
            "physical_drain": classified(bool(aged and latest.get("pid") == reports[rank]["pid"] and drain_ok(latest)),
                                         failed=not (aged and latest.get("pid") == reports[rank]["pid"] and drain_ok(latest))),
        }
        report[rank] = stats
    ssd_events = [r for group in evidence.values() for r in group] + global_events
    cap = read_json(run / "profile.json")["ssd_gib"] * 2**30
    physical = [row["allocated_bytes"] for row in items(ssd_events, "rev18_ssd_measure")]
    failures = items(ssd_events, "rev18_ssd_breach") + items(ssd_events, "rev18_ssd_measurement_error")
    common = dict(ssd=sorted(set.intersection(*all_ssd)), host=sorted(set.intersection(*all_host)),
                  forward=sorted(set.intersection(*all_batches)), cleaner_ranks=cleaners,
                  successor=sorted(set.intersection(*all_successors)),
                  private=sorted(set.intersection(*all_private)), ssd_peak=max(physical, default=None),
                  four_component_final_ack=sorted(set.intersection(*all_acks)))
    pair = None
    reference_passed = False
    if reference is not None:
        ref_out = read_json(reference / "outputs.json")
        inputs = read_json(reference / "requests.json")
        ref_mounts = read_json(reference / "mounts.json")
        ref_env = read_json(reference / "command.json")["env"]
        reference_passed = (ref_mounts["independent"] is True and ref_mounts["arm"] == "full"
                            and ref_mounts["source_worker"] == read_json(run / "mounts.json")["source_worker"]
                            and read_json(reference / "launch.json")["preflight"] == read_json(run / "launch.json")["preflight"]
                            and ref_env.get("OSDI_CEILING_DIRECT_VIEW") == ref_env.get("OSDI_PACKED_FRAME_RETENTION") == "0"
                            and read_json(reference / "profile.json") == profile
                            and read_json(reference / "audit.json")["pass"] is True)
        require(set(inputs) == set(ref_out) and all(verified_sse(reference / "sse" / f"{key}.sse",
                                                                inputs[key], ref_out[key]) for key in inputs),
                "independent replay SSE receipt drift")
        pair = {key: inputs.get(key) == contract[key] and ref_out.get(key, {}).get("tokens") == outcomes[key]["tokens"]
                for key in sorted(outcomes)}
    same_private = (not full or (bool(common["successor"])
                    and any(not r[2] and r[0].startswith("smoke-pure-reader-") for r in common["private"])
                    and any(r[2] > 0 and r[0].startswith("smoke-mixed-reader-") for r in common["private"])))
    cache_consistent = ((not host_used or bool(common["host"]))
                        and (not ssd_used or bool(common["ssd"])))
    complete = (same_private and cache_consistent and (not pipeline or bool(common["four_component_final_ack"]))
                and (not cache_adoption_required or (bool(common["host"]) and bool(common["ssd"])))
                and cleaners == [0] and not failures and bool(physical) and max(physical) <= cap
                and (not mixed_expected or (bool(common["forward"]) and reference_passed
                                             and pair is not None and all(pair.values())))
                and all(v["status"] != "失败" and (not v["required"] or v["status"] == "已触发")
                        for group in report.values() for v in group.values()))
    result = {"pass": complete, "ranks": report, "all_rank_common": common, "paired_token_equality": pair,
              "independent_reference_passed": reference_passed if reference is not None else None,
              "ssd_errors": failures,
              "cache_observation_policy": {
                  "adoption_required": cache_adoption_required,
                  "raw_miss_is_valid_observation": arm == "raw",
                  "raw_cache_misses_are_observed_outcomes": arm == "raw",
                  "claimed_hits_require_all_rank_receipts": True,
                  "untriggered_restore_is_not_verified": True,
                  "authority": "User 2026-12-02: preserve raw baseline; do not optimize misses"}}
    write_json(run / "audit.json", result)
    return result


def compare(out, workload_path):
    """Check four independent runs of one frozen request contract."""
    from workload import token_hash, validate_replay

    def percentile(values, p):
        ordered = sorted(values)
        return ordered[max(0, (len(ordered) * p + 99) // 100 - 1)]

    require(read_json(out / "full/audit.json")["pass"], "mechanism smoke did not pass")
    raw = workload_path.read_bytes()
    replay_sha = sha256(raw).hexdigest()
    stats, output_groups, inputs, run_ids = {}, {}, [], []
    cache_policies = []
    drain_ok_all = True
    performance_evidence = True
    for arm in ORIGINS:
        require(read_json(out / arm / "audit.json")["pass"], f"{arm} mechanism smoke did not pass")
        run = out / f"{arm}-replay"
        require(read_json(run / "workload.json")["sha256"] == replay_sha, f"{arm} replay input changed")
        outputs = read_json(run / "outputs.json")
        contract = read_json(run / "requests.json")
        require(set(outputs) == set(contract), f"{arm} lost replay requests")
        require(all(verified_sse(run / "sse" / f"{key}.sse", contract[key], row) for key, row in outputs.items()),
                f"{arm} SSE fingerprint changed")
        receipts = rank_receipts(run)
        drain = read_json(run / "physical-drain.json")
        drain_ok_all &= drain["after"] >= max(r["ended_ns"] for r in outputs.values()) / 1e9 and all(
            drain_ok(drain["ranks"][str(i)]) and drain["ranks"][str(i)]["pid"] == receipts[i]["pid"]
            and drain["ranks"][str(i)]["time_unix"] >= drain["after"] for i in RANKS)
        profile = read_json(run / "profile.json")
        declared = validate_replay(raw, profile)
        expected = {row["id"]: {"rid": "smoke-" + row["id"], "prompt_tokens": len(row["input_ids"]),
                                "input_sha256": token_hash(row["input_ids"]), "max_new_tokens": row["max_new_tokens"],
                                "salt": row.get("salt", "osdi122b-replay")} for row in declared}
        require(contract == expected, f"{arm} request receipts differ from frozen workload contents")
        run_ids.append((profile, read_json(run / "launch.json")["preflight"]))
        env = read_json(run / "command.json")["env"]
        require(all(env.get(key) == value for key, value in REPLAY_ENV.items())
                and env.get("TRITON_CACHE_DIR") == "/run/osdi/triton",
                f"{arm} replay instrumentation or Triton cache changed")
        seeded = (run / "triton-seed.json").is_file()
        cache_policies.append("same-arm-compiler-seeded" if seeded else "cold")
        timing = replay_gpu_trace(rows(run / "host-compression.jsonl"), receipts, contract)
        hbm = {i: drain["ranks"][str(i)].get("hbm", {}) for i in RANKS}
        hbm_ok = all(row.get("free_bytes", 0) >= profile["hbm_headroom_mib_per_rank"] * 2**20
                     and 0 < row.get("peak_allocated_bytes", 0) <= row.get("peak_reserved_bytes", 0)
                     <= row.get("total_bytes", 0) for row in hbm.values())
        ssd = list(rows(run / "rev18-ssd.jsonl"))
        ssd_peak = max((r["allocated_bytes"] for r in items(ssd, "rev18_ssd_measure")), default=None)
        ssd_errors = items(ssd, "rev18_ssd_breach") + items(ssd, "rev18_ssd_measurement_error")
        ssd_ok = (ssd_peak is not None and ssd_peak < profile["ssd_gib"] * 2**30 and not ssd_errors)
        performance_evidence &= timing["pass"] and hbm_ok and ssd_ok
        mechanisms = defaultdict(int)
        for trace in ("host-compression.jsonl", "residency.jsonl"):
            for event in rows(run / trace):
                if event.get("event") in {"osdi_restore_wave_verified", "osdi_native_batch_kv_group",
                                         "missing_suffix_strict_multi_forward", "missing_suffix_promoted"}:
                    mechanisms[event["event"]] += 1
        t = list(outputs.values())
        elapsed = (max(r["ended_mono_ns"] for r in t) - min(r["start_mono_ns"] for r in t)) / 10**9
        require(elapsed > 0 and all(r["start_mono_ns"] <= r["first_mono_ns"] <= r["ended_mono_ns"] for r in t),
                f"{arm} has invalid monotonic request timings")
        ttft = [(r["first_mono_ns"] - r["start_mono_ns"]) / 10**6 for r in t]
        jct = [(r["ended_mono_ns"] - r["start_mono_ns"]) / 10**6 for r in t]
        arrivals = read_json(run / "replay-arrivals.json")
        delays = verify_replay_arrivals(arrivals, declared, outputs)
        end_response = max(r["ended_mono_ns"] for r in t)
        last_response_wall = max(r["ended_ns"] for r in t) / 1e9
        drain_after_response_s = max(row["time_unix"] for row in drain["ranks"].values()) - last_response_wall
        segments, joins = {}, {}
        for request in declared:
            seconds = outputs[request["id"]]["ended_mono_ns"] / 1e9 - arrivals["start_mono_s"]
            if request.get("segment"):
                seg = request["segment"]
                segments[seg] = max(seconds, segments.get(seg, 0))
            if request.get("join"):
                joins[request["id"]] = seconds
        compilation = triton_replay_changes(read_json(run / "triton-replay.json"),
                                            arrivals["start_mono_s"],
                                            end_response)
        output_tokens = sum(len(r["tokens"]) for r in t)
        served = output_tokens + sum(row["prompt_tokens"] for row in contract.values())
        stats[arm] = dict(elapsed_s=elapsed, outputs=output_tokens,
                          output_tokens_per_s=output_tokens / elapsed, served_tokens_per_s=served / elapsed,
                          ttft_ms={p: percentile(ttft, p) for p in (50, 95)},
                          jct_ms={p: percentile(jct, p) for p in (50, 95)},
                          segments_from_replay_start_s=segments, joins_from_replay_start_s=joins,
                          drain_after_last_response_s=drain_after_response_s,
                          dispatch_lag_ms={p: percentile(delays, p) for p in (50, 95)},
                          compiler_cache_policy=cache_policies[-1],
                          triton_cache_changes=compilation,
                          prefill_gpu=timing, hbm_by_rank=hbm, hbm_pass=hbm_ok,
                          ssd_peak_bytes=ssd_peak, ssd_pass=ssd_ok, ssd_errors=ssd_errors,
                          mechanism_trace_counts=dict(mechanisms),
                          drain_sha256=digest(run / "physical-drain.json"))
        output_groups[arm] = outputs
        inputs.append(contract)
    require(all(ri == run_ids[0] for ri in run_ids) and all(c == inputs[0] for c in inputs),
            "replay budget, device or request contract drift")
    require(len(set(cache_policies)) == 1, "mixed cold and compiler-seeded replay policies")
    differences = {}
    for arm in ORIGINS:
        if arm == "full":
            continue
        differences[arm] = {}
        for key in inputs[0]:
            left = output_groups[arm][key]["tokens"]
            right = output_groups["full"][key]["tokens"]
            differences[arm][key] = next((i for i, pair in enumerate(zip(left, right)) if pair[0] != pair[1]),
                                         None)
    result = dict(passed_transport_and_drain=bool(drain_ok_all), first_token_difference_from_full=differences,
                  passed_performance_evidence=bool(performance_evidence),
                  workload_sha256=replay_sha, profile=run_ids[0][0], arms=stats,
                  observation_policy=REPLAY_ENV, steady_state_verified=False,
                  compiler_cache_policy=cache_policies[0],
                  scope=("One replay per fresh worker with empty history; compiler cache policy: "
                         + cache_policies[0] + ". Request intervals include any in-window compilation and remaining observation."))
    result["pass"] = drain_ok_all and performance_evidence
    write_json(out / "four-arm.json", result)
    return result


def triton_replay_changes(census, replay_start_s, last_response_ns):
    before, responses, drained = (census[key] for key in ("before_replay", "after_responses", "after_drain"))
    a, b, c = (stage["started_mono_ns"] for stage in (before, responses, drained))
    require(0 <= a <= before["ended_mono_ns"] <= round(replay_start_s * 1e9) + 1000
            and last_response_ns <= b <= responses["ended_mono_ns"] <= c <= drained["ended_mono_ns"],
            "invalid Triton cache census clock")

    def delta(first, second):
        old, new = first["files"], second["files"]
        unstable = set(first["unstable"]) | set(second["unstable"])
        return {"added": sorted(new.keys() - old.keys() - unstable),
                "removed": sorted(old.keys() - new.keys() - unstable),
                "rewritten": sorted(name for name in old.keys() & new.keys() - unstable if old[name] != new[name]),
                "unstable": sorted(unstable)}

    return {"through_response_census": delta(before, responses),
            "after_response_census_through_drain": delta(responses, drained),
            "response_census_lag_ns": b - last_response_ns,
            "scope": "On-disk Triton PTX and CUBIN changes. Snapshots take time and do not measure JIT duration."}


def verify_replay_arrivals(arrivals, declared, outputs):
    from workload import EVENT_FIELDS

    requests = arrivals["requests"]
    start = arrivals["start_mono_s"]
    require(type(start) in (float, int) and math.isfinite(start) and start >= 0
            and set(requests) == set(outputs), "invalid replay arrival journal")
    delays = []
    for row in declared:
        name = row["id"]
        planned = row["arrival_s"]
        entry = requests[name]
        offered = entry["offered_s"]
        ready = max([planned, *(outputs[edge["id"]][EVENT_FIELDS[edge["at"]]] / 1e9 - start + edge["delay_s"]
                                for edge in row.get("after", []))])
        # Both sources use the same monotonic clock. Float seconds can differ
        # by a few nanoseconds from the integer nanosecond timestamps.
        require(entry["planned_s"] == planned and type(offered) in (float, int)
                and math.isfinite(offered) and offered >= planned and offered + 1e-6 >= ready
                and start + offered <= outputs[name]["start_mono_ns"] / 1e9 + 1e-6,
                f"invalid arrival, dependency or HTTP clock for {name}")
        delays.append(max(0, offered - ready) * 1000)
    return delays
