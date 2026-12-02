"""Check the frozen, historical 101-call receipts without launching a service."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from critical_path import Edge, Node, critical_path, require

BASE = Path(__file__).resolve().parent.parent / "osdi-agent-resident-service-20261123" / "freeinference"
INPUTS = {
    "controlled.json": "8a5c1de5268125134043148d92b43952c95798ff2ddebf10740459476f0e5c41",
    "rev-after-native-v1/paired.json": "733b99218cc3f48349525a38fffbd8519bb3c487ea7b40bb2c2fab20d9d9ce96",
    "off-after-rev-v1/summary.json": "5cb08935183d04703f770795795cf615e97f84dbc76a99b35b86042f9d0ed41d",
}
MS = 10**6


def read(name):
    raw = (BASE / name).read_bytes()
    require(sha256(raw).hexdigest() == INPUTS[name], "historical artifact drift " + name)
    return json.loads(raw)


def observed_controlled(source, arm):
    by_root = {root["root"]: root for root in source["roots"]}
    require(arm["contract"] == "controlled" and arm["status"] == "SERVICE_AND_ACCOUNTING_PASS"
            and by_root.keys() == arm["roots"].keys() and len(arm["steps"]) == 101,
            "historical arm coverage changed")
    output = {}
    gate_calls = []
    packed_calls = []
    for root_id, src in by_root.items():
        root = arm["roots"][root_id]
        origin = root["intended_offer_ns"]
        terminal = root["terminal_ns"]
        require(root["status"].startswith("completed_") and src["arrival_ms"] == root["expected_arrival_ms"]
                and len(src["calls"]) == root["steps_completed"] == len(root["all_steps"]),
                "historical root was not complete or matched " + root_id)
        graph = {"offer": Node(origin, origin, kind="root_offer")}
        prev = "offer"
        for spec, key in zip(src["calls"], root["all_steps"]):
            step = arm["steps"][key]
            lag = spec["release_gap_ms"] * MS
            require(step["status"] == "completed" and step["release_gap_ms"] == spec["release_gap_ms"]
                    and step["planned_input_tokens"] == spec["input"] and step["output_tokens"] == spec["output"]
                    and step["gpu_prefill_steps"] > 0 and step["request_inclusive_gpu_prefill_ms"] > 0
                    and graph[prev].end_ns + lag == step["release_due_ns"] <= step["wire_ns"]
                    <= step["first_gpu_launch_ns"] < step["end_ns"], "historical step evidence drift " + key)
            graph[key] = Node(step["wire_ns"], step["end_ns"], (Edge(prev, lag, "controlled_serial_gap"),))
            prev = key
            gate = step["pressure"]["first_native_no_token"]
            if gate:
                require(gate["decision"] == "NO_TOKEN" and gate["rid"] == step["rid"]
                        and step["wire_ns"] <= gate["monotonic_ns"] <= step["end_ns"], "legacy gate drift " + key)
                gate_calls.append({"key": key, "legacy_verdict_count": step["pressure"]["native_no_token_events"],
                                   "exact_rejection_receipt": False})
            if step["first_tier_proof"]["tier"] == "PackedHost":
                require(step["first_tier_proof"]["verified"] is True, "unverified packed endpoint " + key)
                packed_calls.append(key)
        graph["terminal"] = Node(terminal, terminal, (Edge(prev),), "root_terminal")
        audit = critical_path(graph, "offer", "terminal")
        require(all(r["root_completion_slack_ns"] == 0 for r in audit["intervals"].values()),
                "legacy serial graph unexpectedly has slack")
        output[root_id] = {"calls": len(src["calls"]), "root_jct_s": audit["root_jct_ns"] / 10**9,
                           "serial_replay_zero_slack_calls": len(audit["intervals"])}
    return {"roots": output, "legacy_outer_no_token_verdict_calls": gate_calls, "packed_consumer_calls": packed_calls,
            "exact_proven_capacity_blockers": 0, "output_tokens": arm["output_tokens_completed_steps"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    source = read("controlled.json")
    paired = read("rev-after-native-v1/paired.json")
    off = read("off-after-rev-v1/summary.json")
    require(paired["status"] == "PAIRED_WHOLE_ROOT_ACCOUNTING_PASS"
            and paired["contract"] == "controlled" and len(paired["arms"]) == 2,
            "historical paired evidence changed")
    native, candidate = (observed_controlled(source, arm) for arm in paired["arms"])
    require(native["output_tokens"] == candidate["output_tokens"] == 76421
            and not native["legacy_outer_no_token_verdict_calls"] and not native["packed_consumer_calls"]
            and not candidate["legacy_outer_no_token_verdict_calls"]
            and len(candidate["packed_consumer_calls"]) == 5
            and set(candidate["packed_consumer_calls"]) == set(off["actual_adoption"]["revocable"]["packed_consumers"])
            and off["wire_sha256"] == paired["arms"][0]["wire_sha256"] == paired["arms"][1]["wire_sha256"],
            "legacy verdict/output/identity changed")
    result = {"status": "HISTORICAL_CONTROLLED_RECEIPT_REGRESSION_PASS", "input_sha256": INPUTS,
              "scope": "101 serial closed-loop calls on each of two archived arms",
              "native": native, "candidate": candidate,
              "same_output_ids_pair_count": sum(bool(row["same_output_tokens_sha256"]) for row in paired["steps"].values()),
              "native_to_natural_inference_allowed": False}
    encoded = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(encoded)
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
