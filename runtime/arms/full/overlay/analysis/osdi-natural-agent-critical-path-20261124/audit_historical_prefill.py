"""Audit previously computed first-prefill work in one sealed, strict Native service."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

from audit_natural import imports
from critical_path import require

PAGE = 256
FULL_MISSING = "history_without_full_device_or_host_match"
FULL_INCOMPLETE = "history_full_matched_without_deeper_complete_endpoint"
FULL_UNADOPTED = "history_full_matched_with_unadopted_complete_endpoint"
FULL_UNKNOWN = "history_full_status_unknown"
NO_HISTORY = "no_prior_completed_compute_proof"
RADIX_CHANGES = {"rev17_req_insert", "rev17_device_victim", "rev17_device_victim_next", "checkpoint_read_ready"}
SERVICE_CHANGES = {"hq_allocator_free", "osdi_weka_native_snapshot", "osdi_natural_native_idle", "rev15_native_host_load"}


def sealed_document(path, expected=None):
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    require(expected is None or digest == expected, "sealed input fingerprint changed " + path.name)
    return json.loads(raw), digest


def sealed_events(run, relative, primary, kinds, pid):
    digest = sha256()
    with (run / relative).open("rb") as stream:
        needles = tuple(('"' + name + '"').encode() for name in kinds)
        for raw in stream:
            digest.update(raw)
            if any(needle in raw for needle in needles):
                row = json.loads(raw)
                if row["event"] in kinds and row["pid"] == pid:
                    yield row
    require(digest.hexdigest() == primary["receipt_sha256"][relative], "sealed trace changed " + relative)


def selected_nodes(contract):
    return {node["id"]: (root, node) for root, result in contract["roots"].items()
            for node in result["nodes"] if node["kind"] == "target"}


def build_calls(contract_path, run, primary, source, old):
    targets = selected_nodes(source)
    require(targets.keys() == primary["requests"].keys() and len(targets) == primary["real_gpu_requests"] == 337,
            "strict service and frozen source coverage drift")
    calls = {}
    for key, (root, node) in targets.items():
        step = primary["requests"][key]
        relative = "sessions/" + key + ".json"
        receipt, _ = sealed_document(run / relative, primary["receipt_sha256"][relative])
        raw = gzip.decompress((contract_path.parent / "wire" / (key + ".json.gz")).read_bytes())
        payload = json.loads(raw)
        prompt, outputs = payload["input_ids"], receipt["output_ids"]
        rid = node["rid"]
        require(sha256(raw).hexdigest() == node["payload_sha256"] == step["planned_payload_sha256"]
                and payload["rid"] == receipt["rid"] == step["rid"] == rid and rid not in calls
                and not set(payload) - {"rid", "input_ids", "stream", "sampling_params"}
                and payload["sampling_params"] == {"temperature": 0, "ignore_eos": True, "max_new_tokens": node["output"]}
                and len(prompt) == node["input"] and old.token_sha(prompt) == node["input_ids_sha256"]
                == receipt["input_sha256"] == step["planned_input_ids_sha256"]
                and len(outputs) == node["output"] and old.token_sha(outputs) == receipt["output_sha256"] == step["output_sha256"]
                and receipt["wire_monotonic_ns"] == step["wire_ns"] < step["first_gpu_launch_ns"] < step["end_ns"]
                == receipt["end_monotonic_ns"] and step["root"] == root and receipt["sse_done"],
                "request, namespace or strict SSE identity drift " + key)
        episodes = step["prefill_source_by_attempt"]
        first = episodes[0]
        limit = len(prompt) + len(outputs)
        require(all(ep["proof"]["verified"] and 0 <= ep["cached_start"] < ep["scheduled_end"] <= limit
                    and ep["scheduled_end"] - ep["cached_start"] == ep["prefill_tokens"]
                    and ep["gpu_prefill_steps"] > 0 and ep["gpu_prefill_ms"] > 0 for ep in episodes)
                and max(ep["scheduled_end"] for ep in episodes) >= len(prompt)
                and first["cached_start"] == step["first_endpoint"]["depth"]
                and first["first_launch_ns"] == step["first_gpu_launch_ns"], "accepted positive prefill geometry drift " + key)
        # Overlap may queue an extra decode tick before observing the finish. The n generated
        # SSE IDs establish an autoregressive forward through output ID n-1.
        # Count output ID n only when a sealed positive prefill explicitly read it.
        final_proven = any(ep["scheduled_end"] == limit and ep["cached_start"] < limit for ep in episodes)
        generated = outputs if final_proven else outputs[:-1]
        chain = old.page_chain(prompt + generated)
        prompt_pages = len(prompt) // PAGE
        require(len(chain) >= prompt_pages, "complete prior prompt chain is missing " + key)
        namespace = (source["source_sha256"], node["provider"], node["model"], None, None)
        calls[rid] = {"node": node, "primary": step, "episode": first, "chain": chain,
                      "namespace": namespace, "prompt_pages": prompt_pages, "final_token_forward_proven": final_proven,
                      "potential_last_page_excluded": int(not final_proven and limit % PAGE == 0)}
    return calls


def gather(run, primary, calls, pid):
    lookup, commits, inserts = (defaultdict(list) for _ in range(3))
    mutations, wall_mutations = [], []
    for row in sealed_events(run, "rev17-telemetry.jsonl", primary, {"rev17_req_match", *RADIX_CHANGES}, pid):
        kind = row["event"]
        rid = row.get("rid")
        at = row["monotonic_ns"]
        if kind == "rev17_req_match":
            if rid in calls:
                lookup[rid].append(row)
            # Other request matches may split a radix edge or stage component state.
            mutations.append((at, rid, kind))
        else:
            mutations.append((at, rid, kind))
            if kind == "rev17_req_insert" and rid in calls:
                inserts[rid].append(row)
    for row in sealed_events(run, "host-compression.jsonl", primary, {"osdi_weka_native_admission", *SERVICE_CHANGES}, pid):
        kind = row["event"]
        rid = row.get("rid")
        if kind == "osdi_weka_native_admission":
            if rid in calls and row["committed"]:
                commits[rid].append(row)
        elif kind == "osdi_weka_native_snapshot":
            if row["sample_kind"] == "launch":
                mutations.append((row["monotonic_ns"], None, "worker_dispatch"))
        else:
            at = row.get("monotonic_ns", row.get("end_ns"))
            if at is not None:
                mutations.append((at, rid, kind))
            else:
                wall_ns = row.get("time_unix_ns") or round(row["time_unix"] * 10**9)
                wall_mutations.append((wall_ns, rid, kind))
    mutations.sort(key=lambda r: r[0])
    wall_mutations.sort(key=lambda r: r[0])
    return lookup, commits, inserts, (([row[0] for row in mutations], mutations),
                                     ([row[0] for row in wall_mutations], wall_mutations))


def signed_node_depth(node, prompt_chain):
    if not node.get("known"):
        return None
    before, own = node.get("ancestor_hash_digests"), node.get("own_hash_digests")
    if not isinstance(before, list) or not isinstance(own, list):
        return None
    path = before + own
    if path == prompt_chain[:len(path)]:
        return len(path) * PAGE
    return None


def first_full(call, matches, commits, mutation_indexes):
    step, ep, chain = (call[k] for k in ("primary", "episode", "chain"))
    wire, launch, adopt, attempt = step["wire_ns"], ep["first_launch_ns"], ep["cached_start"], ep["attempt"]
    same = [r for r in matches if r["attempt_id"] == attempt and wire <= r["monotonic_ns"] <= launch]
    require(len(same) == ep["native_lookup_count"], "signed lookup coverage changed " + step["key"])
    if not same:
        return {"status": "unknown_no_same_attempt_lookup", "historical_cutoff_ns": launch}
    row = max(same, key=lambda r: r["monotonic_ns"])
    at = row["monotonic_ns"]
    record = {"status": "observed_at_signed_precommit_lookup", "lookup_ns": at, "historical_cutoff_ns": launch,
              "lookup_to_gpu_ns": launch - at, "key_tokens": row["key_tokens"],
              "raw_full_depth_tokens": row["full_kv_hit_length"]}
    while_eligible = [r for r in commits if r["attempt_id"] == attempt and at <= r["monotonic_ns"] <= launch]
    if not while_eligible:
        return dict(record, status="unknown_lookup_does_not_bind_first_commit")
    commit = min(while_eligible, key=lambda r: r["monotonic_ns"])
    before = commit["monotonic_ns"]
    lookup_wall = row["time_unix_ns"]
    commit_wall = commit.get("time_unix_ns") or round(commit["time_unix"] * 10**9)
    observed_spans = ((at, before), (lookup_wall, commit_wall))
    intervening = set()
    for (times, events), (lo, hi) in zip(mutation_indexes, observed_spans):
        intervening.update(kind for _, rid, kind in events[bisect_right(times, lo):bisect_right(times, hi)]
                           if not (rid == step["rid"] and kind in ("rev15_native_host_load", "rev17_req_match")))
    if intervening:
        return dict(record, status="unknown_intervening_worker_activity", activity=sorted(intervening))
    prompt_length = call["node"]["input"]
    searched_pages = row["key_tokens"] // PAGE
    full = row["full_kv_hit_length"]
    if (not 0 <= row["key_tokens"] <= prompt_length
            or row["logical_page_key_digests"] != chain[:searched_pages]
            or not 0 <= adopt <= full <= searched_pages * PAGE or full % PAGE or adopt % PAGE):
        return dict(record, status="unknown_lookup_geometry_disagrees_with_actual_adoption")
    complete = signed_node_depth(row["best_match"], chain[:searched_pages])
    device = signed_node_depth(row["last_device"], chain[:searched_pages])
    if (complete is None or device is None or row["device_tokens"] != device
            or not 0 <= device <= complete <= full or adopt > complete):
        return dict(record, status="unknown_complete_endpoint_not_bound")
    return dict(record, usable_full_tokens=full, observed_best_complete_tokens=complete,
                observed_device_complete_tokens=device, lookup_to_commit_ns=before - at)


def prior_publication(call, rows, depth):
    digest = call["chain"][depth // PAGE - 1]
    step = call["primary"]
    return any(step["wire_ns"] <= row["monotonic_ns"] <= step["end_ns"] and not row["rotation_tail_declined"]
               and row["input_key_tokens"] >= depth == signed_node_depth(row["last_device"], call["chain"])
               and row["logical_page_key_digests"][depth // PAGE - 1:depth // PAGE] == [digest] for row in rows)


def completed_page_index(done, ledger):
    """The first completed witness is enough for arrival and first-lookup attribution."""
    chain, ns, step = done["chain"], done["namespace"], done["primary"]
    prompt_length = done["node"]["input"]
    work = step["prefill_source_by_attempt"]
    for i, page in enumerate(chain, start=1):
        depth = i * PAGE
        in_prefill = any(ep["cached_start"] < depth <= ep["scheduled_end"] for ep in work)
        if in_prefill:
            kind = "verified_actual_prefill"
        elif depth > prompt_length:
            kind = "autoregressive_forward_from_completed_stream"
        else:
            kind = "verified_previously_computed_native_cache_adoption"
        ledger.setdefault((ns, page), (step["key"], step["root"], step["end_ns"], kind))


def classify_page(depth, proof_completed_ns, full):
    if proof_completed_ns is None:
        return NO_HISTORY
    available = full.get("usable_full_tokens")
    if available is None or proof_completed_ns >= full["lookup_ns"] or depth > full["key_tokens"] // PAGE * PAGE:
        return FULL_UNKNOWN
    if depth > available:
        return FULL_MISSING
    if depth <= full["observed_best_complete_tokens"]:
        return FULL_UNADOPTED
    return FULL_INCOMPLETE


def online_simple(call, previous, insertions, full, stop):
    if previous is None:
        return None
    depth = previous["prompt_pages"] * PAGE
    selected = {"previous_completed_same_session_key": previous["primary"]["key"],
                "predetermined_previous_prompt_last_full_page_tokens": depth}
    already_accounted = -(-call["episode"]["cached_start"] // PAGE) * PAGE
    if not depth or depth > stop or depth <= already_accounted:
        return dict(selected, status="no_eligible_recomputed_boundary")
    if previous["chain"][depth // PAGE - 1] != call["chain"][depth // PAGE - 1]:
        return dict(selected, status="not_shared_at_the_fixed_boundary")
    witnessed = prior_publication(previous, insertions, depth)
    category = classify_page(depth, previous["primary"]["end_ns"], full)
    return dict(selected, status="fixed_boundary_in_historical_recompute", lookup_class_at_boundary=category,
                producer_native_radix_insert_at_exact_depth=witnessed)


def analyze_calls(calls, full_by_rid, insertions):
    ordered = sorted(calls.values(), key=lambda row: (row["primary"]["end_ns"], row["primary"]["key"]))
    consumers = sorted(calls, key=lambda rid: (full_by_rid[rid]["historical_cutoff_ns"], calls[rid]["primary"]["key"]))
    by_session = defaultdict(list)
    for done in ordered:
        by_session[done["namespace"], done["node"]["session_id"]].append(done)
    ledger, records = {}, []
    donor_index = 0
    for rid in consumers:
        call, full = calls[rid], full_by_rid[rid]
        step, ep, node = (call[k] for k in ("primary", "episode", "node"))
        while donor_index < len(ordered) and ordered[donor_index]["primary"]["end_ns"] < full["historical_cutoff_ns"]:
            completed_page_index(ordered[donor_index], ledger)
            donor_index += 1
        begin = ep["cached_start"]
        first_full_begin = -(-begin // PAGE) * PAGE
        end = min(ep["scheduled_end"], node["input"] - 1) // PAGE * PAGE
        categories, authors, with_at_wire = Counter(), {}, Counter()
        for depth in range(first_full_begin + PAGE, end + PAGE, PAGE):
            proof = ledger.get((call["namespace"], call["chain"][depth // PAGE - 1]))
            category = classify_page(depth, proof[2] if proof else None, full)
            categories[category] += PAGE
            if proof:
                authors[category] = {"deepest_witnessed_depth": depth, "earliest_producer_key": proof[0],
                                     "producer_root": proof[1], "producer_evidence": proof[3]}
                if proof[2] < step["wire_ns"]:
                    with_at_wire[category] += PAGE
        earlier = [done for done in by_session[call["namespace"], node["session_id"]]
                   if done["primary"]["end_ns"] < step["wire_ns"]]
        previous = earlier[-1] if earlier else None
        simple = online_simple(call, previous, insertions[previous["primary"]["rid"]] if previous else (), full, end)
        records.append({"key": step["key"], "root": step["root"], "session": node["session_id"],
                        "turn_terminal_id": step["root_path"]["current_turn_terminal_id"],
                        "turn_path": (step["root_path"]["within_current_turn_path"] or {}).get("classification", "unknown"),
                        "root_path": step["root_path"]["root_completion_path"]["classification"],
                        "source_sibling_parallelism_unknown": step["root_path"]["external_tool_parallelism_unknown"],
                        "actual_first_prefill_tokens": ep["prefill_tokens"], "actual_first_prefill_gpu_ms": ep["gpu_prefill_ms"],
                        "retry_prefill_tokens": step["actual_prefill_tokens"] - ep["prefill_tokens"],
                        "first_prefill_outside_full_page_legal_interval": ep["prefill_tokens"] - sum(categories.values()),
                        "first_adopted_tokens": begin, "full_lookup": full, "tokens_per_class": dict(categories),
                        "history_already_completed_at_wire_tokens_per_class": dict(with_at_wire),
                        "deepest_witness_per_class": authors, "online_fixed_boundary_rule": simple})
    return records


def summarize(records):
    sums, counts, affected_turns, critical_turns = Counter(), Counter(), defaultdict(set), defaultdict(set)
    for row in records:
        sums.update(row["tokens_per_class"])
        for category, tokens in row["tokens_per_class"].items():
            if tokens <= 0:
                continue
            counts[category] += 1
            turn = (row["root"], row["turn_terminal_id"])
            affected_turns[category].add(turn)
            if row["turn_path"] == "on_controlling_path":
                critical_turns[category].add(turn)
    return {"real_calls": len(records), "actual_first_prefill_tokens": sum(r["actual_first_prefill_tokens"] for r in records),
            "actual_retry_prefill_tokens_separate": sum(r["retry_prefill_tokens"] for r in records),
            "outside_full_page_legal_interval_tokens": sum(r["first_prefill_outside_full_page_legal_interval"] for r in records),
            "first_prefill_tokens_per_class": dict(sums), "calls_per_class": dict(counts),
            "distinct_turns_per_class": {k: len(v) for k, v in affected_turns.items()},
            "distinct_controlling_turns_per_class": {k: len(v) for k, v in critical_turns.items()},
            "signed_full_lookup_status_counts": dict(Counter(r["full_lookup"]["status"] for r in records)),
            "fixed_boundary_rule_status_counts": dict(Counter((r["online_fixed_boundary_rule"] or {}).get("status", "no_prior_same_session")
                                                               for r in records))}


def audit(contract_path, audit_path, run):
    contract, contract_digest = sealed_document(contract_path)
    primary, primary_digest = sealed_document(audit_path)
    require((run / "arm-drained").is_file() and primary.get("status") == "NATURAL_SINGLE_SERVICE_ACCOUNTING_PASS"
            and primary["arm"] == "native" and len(primary["roots"]) == 5 and primary["real_output_tokens"] == 204207
            and primary["contract_sha256"] == contract_digest and primary["source_sha256"] == contract["source_sha256"]
            and primary["wire_set_sha256"] == contract["wire_set_sha256"], "complete primary Native acceptance required")
    runtime, _ = sealed_document(run / "server-info.json", primary["receipt_sha256"]["server-info.json"])
    ready, _ = sealed_document(run / "ready.json", primary["receipt_sha256"]["ready.json"])
    require(runtime["speculative_algorithm"] is None and not runtime["strip_thinking_cache"]
            and runtime["tp_size"] == runtime["pp_size"] == 1 and runtime["enable_hierarchical_cache"],
            "verified single-worker non-spec decoder required for generated history")
    old, _ = imports()
    calls = build_calls(contract_path, run, primary, contract, old)
    lookups, commits, insertions, mutations = gather(run, primary, calls, ready["wave"]["pid"])
    full_by_rid = {rid: first_full(call, lookups[rid], commits[rid], mutations) for rid, call in calls.items()}
    rows = analyze_calls(calls, full_by_rid, insertions)
    by_root = {root: summarize([row for row in rows if row["root"] == root]) for root in primary["roots"]}
    return {"status": "SEALED_NATIVE_HISTORICAL_PREFILL_CPU_AUDIT_PASS", "primary_audit_sha256": primary_digest,
            "contract_sha256": contract_digest, "analyzer_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "input_trace_sha256": {k: primary["receipt_sha256"][k] for k in ("rev17-telemetry.jsonl", "host-compression.jsonl")},
            "scope": "same-worker same-namespace earlier completed requests; first actual prefill on full eligible pages",
            "interpretation": "Observed recompute and lookup state only. Native absence is no matched Device/Host FULL, with SSD and physical cause unresolved. Structural turn paths do not estimate time saved.",
            "generation_evidence": {"calls_with_final_generated_token_independently_forwarded": sum(c["final_token_forward_proven"] for c in calls.values()),
                                    "possible_final_generated_pages_excluded": sum(c["potential_last_page_excluded"] for c in calls.values())},
            "aggregate": summarize(rows), "by_root": by_root, "requests": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path)
    parser.add_argument("primary_audit", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), "existing diagnostic receipt must be reused")
    result = audit(args.contract, args.primary_audit, args.run)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
