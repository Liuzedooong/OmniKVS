"""Verify one complete Full-v4 archive and compare locked baseline measurements."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from counter_report import report as counter_report
from logical_ack_report import report as logical_ack_report


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready", type=Path, required=True)
    args = parser.parse_args()
    ready = read(args.ready)
    plan, step = ready["plan"], ready["plan"]["steps"][0]
    assert len(plan["steps"]) == 1 and step["archive_lane"] == "full-replay"
    receipt = ROOT / "receipts" / (plan["run"] + "--" + step["archive_snapshot"])
    lane = receipt / "runs" / plan["run"] / "full-replay"
    verified = read(receipt / "verified.json")
    archive = ROOT / "downloads" / Path(verified["path"]).name
    assert verified["payload_verified"] and digest(archive) == verified["sha256"]
    assert archive.stat().st_size == verified["bytes"]
    spec = importlib.util.spec_from_file_location("full_v4_local_analysis", HERE / "analyze_local_lane.py")
    analysis = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analysis)
    data = analysis.analyze(receipt.resolve(), lane.resolve(), Path(ready["workload_local"]).resolve(),
                            Path(ready["source_local_directory"]).resolve())
    locked = read(HERE / "LOCKED_INPUTS_AND_BASELINES.json")
    assert data["requests"] == 220 and data["wire_sha256"] == locked["wire_sha256"]
    assert data["profile"] == locked["profile"] and data["timings"]["output_tokens"] == locked["output_tokens"]
    ready_ranks = read(lane / "ready.json")
    assert len(ready_ranks["host"]) == 8
    assert all(r["budget_pass"] and r["host_total_cap_bytes"] == 10240 * 1024**2
               for r in ready_ranks["host"].values())
    rank_exit = read(lane / "rank-process-exit.json")
    assert set(rank_exit["ranks"]) == set(map(str, range(8)))
    assert all(not r["live"] for r in rank_exit["ranks"].values())
    stage = read(receipt / "stages" / step["label"] / "stage-status.json")
    assert stage["phase"] == "complete" and stage["holder_restored"] is True
    handoff = read(ready["ownership_handoff_receipt"])
    contract_path = handoff.get("observability_contract")
    contract = read(contract_path) if contract_path else None
    counters = counter_report(lane, contract)
    ack = logical_ack_report(lane, Path(ready["source_local_directory"]), ready_ranks,
                             handoff.get("logical_event_reader"))
    outputs = read(lane / "outputs.json")
    meta_retractions_known = all("num_retractions" in row["meta"] for row in outputs.values())
    actual_env = read(lane / "command.json")["env"]
    expected_policy = {"OSDI_ROLLING_MAX_EXTRA_S": "6.0", "OSDI_ROLLING_MAX_OUTPUT_TOKENS": "256",
       "OSDI_ROLLING_EAGER_FIXED_S": "0.075", "OSDI_ROLLING_MAX_EAGER_WALL_S": "1.5",
       "OSDI_ROLLING_MAX_BATCH_EXTRA_S": "2.5", "OSDI_HEAD_MAX_WAIT_S": "6",
       "OSDI_HEAD_MAX_BYPASSES": "1", "OSDI_HEAD_HOT_CACHE_TOKENS": "16384",
       "OSDI_BYPASS_MAX_UNCACHED_TOKENS": "32768", "OSDI_BYPASS_MAX_INPUT_TOKENS": "49152",
       "OSDI_BYPASS_MAX_OUTPUT_TOKENS": "512"}
    policy = {k: dict(expected=v, actual=actual_env.get(k), equal=actual_env.get(k) is not None and float(actual_env[k]) == float(v)) for k,v in expected_policy.items()}
    assert all(x["equal"] for x in policy.values()), policy
    assert actual_env["OSDI_PREFETCH_TIMING"] == "late"
    assert set(map(int, actual_env["OSDI_NATIVE_DECODE_PAGE_BATCHES"].split(","))) == {1,2}
    if handoff.get("short_command_receipt"):
        short_env = read(handoff["short_command_receipt"])["env"]
        for key in handoff.get("policy_env_keys", []):
            policy[key] = dict(short=short_env.get(key), formal=actual_env.get(key),
                               equal=short_env.get(key) == actual_env.get(key))
    out = HERE / "analysis"
    out.mkdir(exist_ok=True)
    counts = counters["groups"]
    debt = counts.get("debt_lost", {}).get("all_rank_exact_total")
    fallback = counts.get("fallback", {}).get("all_rank_exact_total")
    data["legacy_raw_scan_health_flags"] = data.pop("health_flags")
    data["health_flags"] = dict(zero_retractions=data["retractions"] == 0 if meta_retractions_known else None,
                                zero_frontier_debt_lost=debt == 0 if debt is not None else None,
                                zero_fallback=fallback == 0 if fallback is not None else None)
    data["raw_event_absence_is_not_zero"] = True
    data["raw_jsonl_event_counts"] = data.pop("mechanism_event_counts")
    data["logical_event_totals"] = counters["exact_counters_by_rank"]
    write(out / "full-v4-replay.json", data)
    write(out / "mechanism-and-log-counters.json", counters)
    write(out / "logical-four-component-ACK.json", ack)
    # Scientific goals are reported once; failure never schedules another run.
    measured = data["timings"]
    comparison = {}
    for arm, row in locked["baselines"].items():
        assert digest(row["analysis"]) == row["analysis_sha256"]
        baseline = read(row["analysis"])
        assert read(Path(baseline["run"]) / "requests.json") == read(lane / "requests.json")
        comparison[arm] = dict(reused=True, baseline_commit=locked["baseline_commit"],
                               baseline_archive_sha256=row["archive_sha256"],
                               baseline_metrics=baseline["timings"],
                               makespan_difference_s=measured["makespan_s"] - baseline["timings"]["makespan_s"],
                               ttft_p95_difference_s=measured["ttft"]["p95_s"] - baseline["timings"]["ttft"]["p95_s"],
                               jct_p95_difference_s=measured["jct"]["p95_s"] - baseline["timings"]["jct"]["p95_s"])
    strong = locked["baselines"]["strong-gg"]["metrics"]
    goals = dict(throughput_above_locked_strong=measured["output_tokens_per_makespan_s"] > strong["output_tokens_per_makespan_s"],
                 ttft_p95_below_locked_strong=measured["ttft"]["p95_s"] < strong["ttft"]["p95_s"],
                 jct_p95_below_locked_strong=measured["jct"]["p95_s"] < strong["jct"]["p95_s"],
                 ttft_p50_below_5p3=measured["ttft"]["p50_s"] < 5.3,
                 jct_p50_below_15=measured["jct"]["p50_s"] < 15)
    strong_joins = read(locked["baselines"]["strong-gg"]["analysis"])["timings"]["joins"]
    for rid, item in measured["joins"].items():
        goals["branch_span_not_worse:" + rid] = item["branch_start_to_join_end_s"] <= strong_joins[rid]["branch_start_to_join_end_s"]
    write(out / "LOCKED_BASELINE_COMPARISON.json", dict(full_v4=measured, baselines=comparison,
          goals=goals, full_v1_retained=locked["full_v1_retained"], runs_added=1,
          automatic_performance_rerun=False, single_run_significance_not_established=True,
          generated_token_quality_not_claimed=True))
    result = dict(schema="omnikvs_full_v4_formal_local_qc_v1", archive_sha256=verified["sha256"],
          whole_archive_and_payloads_verified=True, all_220_SSE_and_clock_and_dependency_records_verified=True,
          eight_fresh_physical_drains=True, all_eight_rank_exits_observed=True, holder_restored=True,
          fixed_physical_profile_verified=True, retractions=data["retractions"] if meta_retractions_known else None,
          debt_lost_exact=counts.get("debt_lost", {}).get("all_rank_exact_total"),
          fallback_exact=counts.get("fallback", {}).get("all_rank_exact_total"),
          private_admit_exact=counts.get("rolling_admit", {}).get("all_rank_exact_total"),
          private_bind_exact=counts.get("rolling_bind", {}).get("all_rank_exact_total"),
          log_counter_problems=counters["summary_problems"], policy_environment_comparison=policy,
          logical_four_component_ACK=ack,
          source_archive_sha256=ready["source_archive_sha256"], source_manifest=ready["source_manifest"],
          actual_source_mounts=read(lane / "mounts.json"),
          actual_host_context=read(receipt / "runs" / plan["run"] / "ACTUAL_HOST_CONTEXT.json"),
          baseline_rows_reused_without_GPU=True, scientific_goals=goals,
          public_entrypoint_purpose="development", old_formal_qualification_pass_invented=False,
          original_development_result=read(lane / "DEVELOPMENT_RESULT.json"),
          measurement_boundaries=["Mechanism counter totals missing a complete source summary remain unknown.",
              "Purpose=development is an inherited harness field, not a formal qualification pass.",
              "Client SSE packet gaps are not per-token GPU timings.",
              "All first-use compiler costs remain included; no compilation-time subtraction.",
              "Desired ordering is a goal; one actual run is retained regardless of ordering."])
    write(out / "LOCAL_QC.json", result)
    print(json.dumps(dict(archive_sha256=verified["sha256"], requests=220,
                          makespan_s=measured["makespan_s"], goals=goals,
                          qc=str(out / "LOCAL_QC.json"), no_GPU_rerun=True)))
    if any(value is False for value in data["health_flags"].values()) or counters["summary_problems"] or ack["pass_"] is False:
        raise RuntimeError("Actual Full-v4 health/counter fault; raw archive retained. No automatic GPU retry.")


if __name__ == "__main__":
    main()
