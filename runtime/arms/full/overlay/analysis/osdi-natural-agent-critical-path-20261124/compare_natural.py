"""Compare independent successful raw audits of a matched Native and candidate replay."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from critical_path import require

COMPARED_REQUEST = ("ttft_ns", "jct_ns", "wire_to_first_gpu_ns", "request_inclusive_gpu_prefill_ms",
                    "full_flow_p95_gap_s", "full_flow_max_gap_s", "actual_prefill_tokens", "retractions")
COMPARED_RUNTIME = ("gpu_uuid", "image", "source_manifest_sha256", "model_config_sha256", "physical_hbm_token_equiv",
                    "scheduled_model", "host_budget", "replay_clients")


def read(path):
    raw = path.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def compare(native, candidate, native_sha, candidate_sha):
    require(native_sha != candidate_sha and native["arm"] == "native" and candidate["arm"] in ("keep", "promote"),
            "two independent and distinct actual-serving arms required")
    require(all(arm["status"] == "NATURAL_SINGLE_SERVICE_ACCOUNTING_PASS" and arm["receipt_sha256"]
                and arm["real_gpu_requests"] == 337 and arm["real_output_tokens"] == 204207 for arm in (native, candidate)),
            "matched pair requires drained, complete strict raw service audits")
    require(all(native[k] == candidate[k] for k in ("source_sha256", "contract_sha256", "wire_set_sha256", "shared_roots"))
            and all(native["runtime"][field] == candidate["runtime"][field] for field in COMPARED_RUNTIME)
            and native["requests"].keys() == candidate["requests"].keys() and native["roots"].keys() == candidate["roots"].keys()
            and native["windows"].keys() == candidate["windows"].keys(), "matched population or runtime drift")
    requests = {}
    for key, ref in native["requests"].items():
        new = candidate["requests"][key]
        require(all(ref[k] == new[k] for k in ("rid", "root", "planned_input_ids_sha256", "planned_payload_sha256", "output_tokens")),
                "frozen input or output work drift " + key)
        requests[key] = {"candidate_minus_native": {field: new[field] - ref[field] for field in COMPARED_REQUEST},
                         "same_generated_ids": ref["output_sha256"] == new["output_sha256"],
                         "same_generated_text": ref["output_text_sha256"] == new["output_text_sha256"],
                         "first_endpoints": [ref["first_endpoint"], new["first_endpoint"]],
                         "actual_native_budget_rejections": [ref["actual_native_budget_rejections"],
                                                              new["actual_native_budget_rejections"]],
                         "completion_paths": [ref["root_path"], new["root_path"]]}
    roots = {}
    for key, ref in native["roots"].items():
        new = candidate["roots"][key]
        turns = []
        require(len(ref["user_turns"]) == len(new["user_turns"]), "user turn coverage changed " + key)
        for first, second in zip(ref["user_turns"], new["user_turns"]):
            require(all(first[k] == second[k] for k in ("turn_index", "first_id", "last_id")), "unmatched user turn in " + key)
            turns.append({"turn_index": first["turn_index"], "jct_ns": [first["observed_jct_ns"], second["observed_jct_ns"]],
                          "candidate_minus_native_jct_ns": second["observed_jct_ns"] - first["observed_jct_ns"]})
        roots[key] = {"logical_jct_ns": [ref["observed_root_jct_ns"], new["observed_root_jct_ns"]],
                      "candidate_minus_native_logical_jct_ns": new["observed_root_jct_ns"] - ref["observed_root_jct_ns"],
                      "off_route_analytical_terminal": [ref["off_route_analytical_root_terminal"],
                                                        new["off_route_analytical_root_terminal"]], "turns": turns}
    return {"status": "NATURAL_MATCHED_ACTUAL_SERVICE_ACCOUNTING_PASS", "audit_receipt_sha256": [native_sha, candidate_sha],
            "contract_sha256": native["contract_sha256"], "shared_roots": native["shared_roots"],
            "exact_generated_id_pairs": sum(row["same_generated_ids"] for row in requests.values()),
            "latest_real_target_client_completion_after_start_ns": [arm["latest_real_client_completion_after_start_ns"]
                                                                      for arm in (native, candidate)],
            "actual_client_elapsed_ns": [arm["actual_client_elapsed_ns"] for arm in (native, candidate)],
            "logical_client_elapsed_ns": [arm["logical_client_elapsed_ns"] for arm in (native, candidate)],
            "roots": roots, "requests": requests, "distinct_window_keys": sorted(native["windows"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        native, nsha = read(args.native)
        candidate, csha = read(args.candidate)
        result = compare(native, candidate, nsha, csha)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result = {"status": "MATCHED_COMPARISON_FAIL_CLOSED", "error": repr(exc)}
    encoded = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(encoded)
    else:
        print(encoded, end="")
    return 0 if result["status"] == "NATURAL_MATCHED_ACTUAL_SERVICE_ACCOUNTING_PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
