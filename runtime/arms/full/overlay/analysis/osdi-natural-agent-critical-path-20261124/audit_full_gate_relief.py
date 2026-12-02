"""Explain each sealed Native refusal and bound the effect of removing Host FULL demand."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from math import ceil, floor
import gzip
import json
from pathlib import Path

from audit_historical_prefill import PAGE, sealed_document, sealed_events, selected_nodes, signed_node_depth
from audit_native_capacity import validate_budget
from audit_natural import imports
from critical_path import require

HOST_EVENTS = {"osdi_natural_prefill_budget", "osdi_weka_native_admission", "rev15_frame_enqueued",
               "rev15_frame_sealed", "rev15_device_receipt_released_after_capture", "hq_allocator_free",
               "rev15_native_host_load", "hq_restore_component_identity", "rev15_restore_h2d_complete"}
MUTATOR_EVENTS = {"osdi_placement_native_host_pending", "osdi_placement_native_host_published",
                  "osdi_placement_native_device_victim", "osdi_placement_native_host_eviction",
                  "osdi_placement_native_split"}


def mono(row):
    return row.get("monotonic_ns", row.get("end_ns"))


def wall(row):
    return row.get("time_unix_ns") or round(row["time_unix"] * 10**9)


def frame_id(row):
    return (row["node_id"], row["sequence"], row["intent_id"], row["action_attempt_id"], row["component"],
            tuple(row["frame_key"]), row["frame_generation"])


def indexed_host(run, primary, pid, rids):
    requests, by_node, enqueues = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for row in sealed_events(run, "host-compression.jsonl", primary, HOST_EVENTS, pid):
        kind, rid = row["event"], row.get("rid")
        if rid in rids:
            requests[rid][kind].append(row)
        if (kind in ("rev15_frame_enqueued", "rev15_frame_sealed") and row.get("node_id") is not None
                and isinstance(row.get("frame_key"), list) and row["frame_key"]):
            by_node[row["node_id"]][kind].append(row)
            if kind == "rev15_frame_enqueued":
                enqueues[(row["component"], tuple(row["frame_key"]))].append(row)
        if kind in ("hq_allocator_free", "rev15_device_receipt_released_after_capture"):
            node = row.get("victim_node", row.get("node"))
            if node is not None:
                by_node[node][kind].append(row)
    return requests, by_node, enqueues


def indexed_lookups(run, primary, pid, rids):
    by_rid = defaultdict(list)
    for row in sealed_events(run, "rev17-telemetry.jsonl", primary, {"rev17_req_match"}, pid):
        if row["rid"] in rids:
            by_rid[row["rid"]].append(row)
    return by_rid


def placement(path, pid):
    result = defaultdict(lambda: defaultdict(list))
    identity = sha256()
    start = path.stat()
    with path.open("rb") as stream:
        for raw in stream:
            identity.update(raw)
            row = json.loads(raw)
            kind = row["event"]
            if row["pid"] != pid or kind not in MUTATOR_EVENTS:
                continue
            if kind == "osdi_placement_native_host_eviction":
                for item in row["changed"]:
                    before, after = item["before"], item["after"]
                    result[before["node"]][kind].append((row, before, after))
            elif kind == "osdi_placement_native_device_victim":
                result[row["before"]["node"]][kind].append(row)
            elif kind == "osdi_placement_native_split":
                result[row["old_node_id"]][kind].append(row)
            else:
                group = row.get("after", row)
                for node in group["nodes"]:
                    result[node["node"]][kind].append((row, node))
    end = path.stat()
    require((start.st_size, start.st_mtime_ns) == (end.st_size, end.st_mtime_ns), "drained placement evidence changed")
    return result, identity.hexdigest()


def relief(row, cap):
    validate_budget(row, cap)
    demand = row["demand_total_tokens"] - row["host_hit_tokens"]
    remaining = row["remaining_total_tokens"]
    gap = demand - remaining
    pages = max(0, floor(gap / PAGE) + 1) if gap >= 0 else 0
    require(demand >= 0 and (not pages or not demand < remaining + (pages - 1) * PAGE)
            and demand < remaining + pages * PAGE, "strict FULL page arithmetic drift")
    return {"fixed_head_host_only_demand_tokens": demand, "fixed_head_full_margin_tokens": -gap,
            "fixed_head_host_only_passes": gap < 0, "further_full_pages_needed_strict": pages,
            "further_full_slots_needed_strict": pages * PAGE}


def endpoint_match(gate, rows, chain, wire):
    cut = mono(gate)
    options = [row for row in rows if row["attempt_id"] == gate["attempt_id"] and wire <= mono(row) <= cut]
    if not options:
        return None
    row = max(options, key=mono)
    device, host = gate["matched_device_tokens"], gate["host_hit_tokens"]
    if (row["device_tokens"] != device or row["host_hit_length"] != host
            or row["logical_page_key_digests"] != chain[:row["key_tokens"] // PAGE]
            or row["full_kv_hit_length"] < device + host
            or signed_node_depth(row["last_device"], chain) != device
            or signed_node_depth(row["best_match"], chain) != device + host):
        return None
    return row


def wire_pages(rid, nodes, contract_path, old, known):
    if rid not in known:
        node = nodes[rid]
        raw = gzip.decompress((contract_path.parent / "wire" / (node["key"] + ".json.gz")).read_bytes())
        payload = json.loads(raw)
        prompt = payload["input_ids"]
        require(sha256(raw).hexdigest() == node["payload_sha256"] and payload["rid"] == rid
                and old.token_sha(prompt) == node["input_ids_sha256"]
                and set(payload) == {"input_ids", "rid", "sampling_params", "stream"}, "frozen wire identity/namespace drift")
        known[rid] = old.page_chain(prompt)
    return known[rid]


def known_generation(device, digest, pages, gate, by_frame, by_placement, all_enqueues):
    """Bind every observed Host frame generation to the native node publication."""
    frames, placement = by_frame[device], by_placement[device]
    now, gate_wall = mono(gate), wall(gate)
    published = [(e, n) for e, n in placement["osdi_placement_native_host_published"]
                 if mono(e) <= now and n.get("endpoint_page_digest") == digest]
    if not published:
        return {"status": "unknown_no_identical_host_publication"}
    ack, reg = max(published, key=lambda pair: mono(pair[0]))
    if not (reg.get("backuped_identity_registered") and reg.get("full_host_indices") == PAGE * pages
            and reg.get("own_hashed_pages") == pages and reg.get("identity") == "NATIVE_STORAGE_PAGE_DIGEST"
            and reg.get("host_snapshot") == "OBSERVED"):
        return {"status": "unknown_incomplete_host_publication"}
    pending = [(e, n) for e, n in placement["osdi_placement_native_host_pending"]
               if mono(e) <= mono(ack) and e["ack_id"] == ack["ack_id"] and n.get("endpoint_page_digest") == digest]
    if not pending:
        return {"status": "unknown_no_capture_publication_link"}
    begin, _ = max(pending, key=lambda pair: mono(pair[0]))
    before_wall = wall(ack)
    enqueue = [e for e in frames["rev15_frame_enqueued"] if e["intent_id"] == begin["intent_id"]
               and e["action_attempt_id"] == begin["action_id"] and wall(e) <= before_wall]
    seal = {frame_id(e): e for e in frames["rev15_frame_sealed"] if wall(e) <= before_wall}
    kinds = Counter(e["component"] for e in enqueue)
    identities = [frame_id(row) for row in enqueue]
    if (kinds["k"] != pages or kinds["v"] != pages or set(kinds) - {"k", "v", "conv", "temporal"}
            or any(type(e["frame_generation"]) is not int or e["frame_generation"] < 0 for e in enqueue)
            or len(set(identities)) != len(identities) or len({row["sequence"] for row in enqueue}) != 1
            or (reg.get("mamba_host_indices") and (kinds["temporal"] != 1 or kinds["conv"] != 1))
            or any(identity not in seal or wall(e) > wall(seal[identity])
                   for e, identity in zip(enqueue, identities))
            or any(e.get("frame_format") != "HICHQ4-v1" for e in enqueue if e["component"] in {"k", "v"})):
        return {"status": "unknown_incomplete_per_frame_seal_or_format"}
    replaced = [qr for row in enqueue for qr in all_enqueues[(row["component"], tuple(row["frame_key"]))]
                if wall(row) < wall(qr) <= gate_wall and frame_id(qr) != frame_id(row)]
    changes = [row for row, before, after in placement["osdi_placement_native_host_eviction"]
               if mono(ack) < mono(row) <= now and before != after]
    splits = [row for row in placement["osdi_placement_native_split"] if mono(ack) < mono(row) <= now]
    if replaced or changes or splits:
        return {"status": "unknown_post_publication_identity_change",
                "frame_reuse_events": len(replaced), "host_eviction_events": len(changes), "node_splits": len(splits)}
    sequence = enqueue[0]["sequence"]
    capture_release = [e for e in frames["rev15_device_receipt_released_after_capture"]
                       if e["sequence"] == sequence and wall(e) <= gate_wall]
    return {"status": "generation_sealed_and_published_no_observed_reuse", "node": device, "digest": digest,
            "action_id": begin["action_id"], "intent_id": begin["intent_id"], "sequence": sequence,
            "frame_generations": {kind: sorted({e["frame_generation"] for e in enqueue if e["component"] == kind})
                                  for kind in kinds}, "components": dict(kinds),
            "frame_identity_sha256": sha256(json.dumps(sorted(identities)).encode()).hexdigest(),
            "native_host_ack_before_gate_ns": now - mono(ack), "capture_device_lease_release_observed": bool(capture_release),
            "point_in_time_lease_and_per_page_mapping_authenticated": False}


def owner_prefixes(gate, begin, end, chain, nodes, payload, old, known):
    owner_rows = []
    for field in ("active", "pending"):
        for row in gate[field]:
            rid = row["rid"]
            known_prefix = None
            if rid in nodes:
                donor, consumer = nodes[rid], nodes[gate["rid"]]
                if (donor["provider"], donor["model"]) == (consumer["provider"], consumer["model"]):
                    other = wire_pages(rid, nodes, payload, old, known)
                    known_prefix = next((i for i, (a, b) in enumerate(zip(chain, other)) if a != b), min(len(chain), len(other)))
                    protected_pages = row["kv_protected_tokens"] // PAGE
                    common_protected = min(known_prefix, protected_pages) * PAGE
                    complete = known_prefix < min(len(chain), len(other)) or protected_pages <= min(len(chain), len(other))
                    shares = True if min(end, common_protected) > begin else (False if complete else None)
                else:
                    shares, common_protected = False, 0
            else:
                shares, common_protected = None, None
            owner_rows.append({"key": nodes.get(rid, {}).get("key", rid), "role": field, "attempt_id": row["attempt_id"],
                               "output_done": row["output_done"], "kv_protected_tokens": row["kv_protected_tokens"],
                               "shares_possibly_protected_edge": shares, "signed_common_prompt_pages": known_prefix,
                               "max_shared_protected_prefix_by_observed_lengths": common_protected})
    return owner_rows


def after_gate(gate, deadline, signed, node, digest, pages, lookup, raw_request, frames, placement):
    at = mono(gate)
    victims = []
    previous_victim = at
    for e in sorted(placement[node]["osdi_placement_native_device_victim"], key=mono):
        before, after = e["before"], e["after"]
        if (at < mono(e) <= deadline and before.get("endpoint_page_digest") == after.get("endpoint_page_digest") == digest
                and not before.get("full_device_evicted") and after.get("full_device_evicted")):
            frees = [r for r in frames[node]["hq_allocator_free"] if r.get("component") == "full"
                     and r["returned"] == pages * PAGE and previous_victim < mono(r) <= mono(e)
                     and (r.get("victim_method") in (None, e["method"]))]
            if len(frees) == 1:
                [last_free] = frees
                victims.append({"device_victim_after_reject_ns": mono(e) - at, "native_full_slots_returned": last_free["returned"],
                                "pending_before_free": last_free.get("pending_before"),
                                "host_registered_before_free": last_free.get("host_registered_before"),
                                "host_registered_after_victim": after.get("backuped_identity_registered"),
                                "allocator_eviction_call": last_free["eviction_call"]})
        previous_victim = max(previous_victim, mono(e))
    deeper = gate["matched_device_tokens"] + gate["host_hit_tokens"]
    ancestor = gate["matched_device_tokens"] - pages * PAGE
    follow = [r for r in lookup if at < mono(r) <= deadline and r["attempt_id"] == gate["attempt_id"]
              and r["device_tokens"] == ancestor and r["device_tokens"] + r["host_hit_length"] == deeper
              and r["logical_page_key_digests"] == signed["logical_page_key_digests"]
              and r["best_match"]["node"] == signed["best_match"]["node"]
              and (r["last_device"].get("ancestor_hash_digests") or []) + (r["last_device"].get("own_hash_digests") or [])
              == signed["last_device"]["ancestor_hash_digests"]]
    later = min(follow, key=mono) if follow else None
    if later is None:
        return {"identity_matched_later_device_victims": victims}
    anchor = later["best_match"]["node"]
    load = [r for r in raw_request["rev15_native_host_load"] if r["node"] == anchor and r["accepted"]]
    comp = [r for r in raw_request["hq_restore_component_identity"]
            if r["anchor"] == anchor and r["attempt_id"] == gate["attempt_id"]]
    h2d = [r for r in raw_request["rev15_restore_h2d_complete"] if r["anchor"] == anchor and r["attempt_id"] == gate["attempt_id"]]
    restored = False
    if len(load) == len(comp) == len(h2d) == 1 and wall(later) <= wall(load[0]) <= wall(comp[0]) <= wall(h2d[0]):
        details = {r["component"]: (r["frames"], r["frame_format"]) for r in comp[0]["components"]}
        restored = (details.get("k") == details.get("v") == (later["host_hit_length"] // PAGE, "HICHQ4-v1")
                    and details.get("temporal") == (1, "HICHQ4-v1") and details.get("conv") == (1, "raw_exact"))
    return {"identity_matched_later_device_victims": victims,
            "later_matching_deeper_endpoint_with_shallower_device_node": {"node": later["last_device"]["node"],
                "offset_from_gate_ns": mono(later) - at, "same_endpoint_node": anchor, "device_tokens": later["device_tokens"],
                "host_tokens": later["host_hit_length"], "signed_complete_native_restore": restored}}


def retreat(row, budget, rec, matches, raw, frames, placed, enqueues, nodes, path, old, known, deadline):
    rid = row["rid"]
    chain = wire_pages(rid, nodes, path, old, known)
    signed = endpoint_match(row, matches, chain, rec["wire_ns"])
    if signed is None:
        return {"gate_page_reclaim_status": "unknown_same_attempt_signed_match_missing_or_changed"}
    device = signed["last_device"]
    own = device.get("own_hash_digests") or []
    ancestors = device.get("ancestor_hash_digests") or []
    end, start = row["matched_device_tokens"], PAGE * len(ancestors)
    if not own or end - start != PAGE * len(own) or device.get("full_device_evicted") is not False:
        return {"gate_page_reclaim_status": "unknown_no_signed_nonempty_device_edge"}
    ancestor = {"depth": start, "is_real_parent_by_radix_edge_geometry": True,
                "digest": ancestors[-1] if ancestors else None}
    enough = len(own) >= budget["further_full_pages_needed_strict"]
    source = (known_generation(device["node"], own[-1], len(own), row, frames, placed, enqueues)
              if device["backuped"] else {"status": "unknown_host_not_registered_at_signed_lookup"})
    conflicts = owner_prefixes(row, start, end, chain, nodes, path, old, known)
    later = after_gate(row, deadline, signed, device["node"], own[-1], len(own), matches, raw, frames, placed)
    margin = budget["fixed_head_full_margin_tokens"] + end - start
    return {"gate_page_reclaim_status": "unknown_no_same_gate_per_page_lock_owner_and_release_proof",
            "signed_lookup_before_gate_ns": mono(row) - mono(signed), "device_node": device["node"], "device_edge_digest": own[-1],
            "device_edge_host_backup_registered_at_lookup": device["backuped"], "real_shallower_ancestor": ancestor,
            "physical_candidate_edge_tokens": end - start, "single_edge_geometric_fit": enough,
            "hypothetical_margin_if_entire_edge_returns_with_no_other_delta_tokens": margin,
            "max_additional_full_pages_if_entire_edge_returns_with_no_other_delta": max(0, ceil(margin / PAGE) - 1),
            "recorded_active_pending_owner_prefix_evidence": conflicts,
            "source_at_gate": source, "later_native_evidence": later}


def audit(contract_path, primary_path, run):
    primary, accepted_sha = sealed_document(primary_path)
    contract, contract_sha = sealed_document(contract_path)
    require((run / "arm-drained").is_file() and primary.get("status") == "NATURAL_SINGLE_SERVICE_ACCOUNTING_PASS"
            and primary["arm"] == "native" and primary["contract_sha256"] == contract_sha
            and primary["wire_set_sha256"] == contract["wire_set_sha256"]
            and primary["runtime"]["native_hbm_slots"] == primary["runtime"]["physical_hbm_token_equiv"] == 393216,
            "requires the complete accepted five-root strong Native arm")
    targets = selected_nodes(contract)
    require(len(targets) == len(primary["requests"]) == 337 and targets.keys() == primary["requests"].keys(),
            "frozen target population changed")
    cap = primary["runtime"]["native_hbm_slots"]
    ready, _ = sealed_document(run / "ready.json", primary["receipt_sha256"]["ready.json"])
    pid = ready["wave"]["pid"]
    old, _ = imports()
    nodes = {node["rid"]: node for _, node in targets.values()}
    selected = {rec["rid"]: rec for rec in primary["requests"].values()
                if rec["actual_native_budget_rejections"] or rec["other_actual_uncommitted_no_token"]}
    raw, frames, enqueues = indexed_host(run, primary, pid, nodes)
    exact = {rid for rid, rows in raw.items() if any(not e["passed"] for e in rows["osdi_natural_prefill_budget"])}
    require(exact == {rid for rid, rec in selected.items() if rec["actual_native_budget_rejections"]},
            "raw exact reject set differs from accepted primary")
    lookup = indexed_lookups(run, primary, pid, exact)
    placed, placement_sha = placement(run / "placement-policy.jsonl", pid)
    known = {}
    rows = []
    for rid, rec in sorted(selected.items(), key=lambda pair: pair[1]["wire_ns"]):
        native = raw[rid]
        verdicts = sorted(native["osdi_natural_prefill_budget"], key=mono)
        require(sum(not row["passed"] for row in verdicts) == sum(
            e["rejected_states_observed"] for e in rec["actual_native_budget_rejections"]), "exact gate coverage drift " + rec["key"])
        first = min((mono(e) for e in verdicts if not e["passed"]), default=rec["wire_ns"])
        per_gate = []
        for gate in verdicts:
            what = relief(gate, cap)
            report = {"attempt": gate["attempt_id"], "since_first_reject_ns": mono(gate) - first,
                      "since_wire_ns": mono(gate) - rec["wire_ns"], "actual_predicate_pass": gate["passed"],
                      "physical_full_free_tokens": gate["free_tokens"], "physical_full_evictable_tokens": gate["full_evictable_tokens"],
                      "scheduler_total_offset_tokens": gate["total_offset_tokens"], "native_full_demand_tokens": gate["demand_total_tokens"],
                      "native_full_remaining_tokens": gate["remaining_total_tokens"], "device_match_tokens": gate["matched_device_tokens"],
                      "host_hit_tokens": gate["host_hit_tokens"], "actual_prefill_chunk_input_tokens": gate["candidate_extend_tokens"],
                      "active_target_keys": [nodes.get(e["rid"], {}).get("key", e["rid"]) for e in gate["active"]],
                      "pending_target_keys": [nodes.get(e["rid"], {}).get("key", e["rid"]) for e in gate["pending"]],
                      **what}
            if not gate["passed"] and what["further_full_pages_needed_strict"]:
                deadline = next((mono(event) for event in verdicts if event["passed"] and mono(gate) < mono(event)
                                and gate["attempt_id"] == event["attempt_id"]), rec["end_ns"])
                report["shallower_device_retreat_evidence"] = retreat(gate, what, rec, lookup[rid], native, frames, placed,
                                                                       enqueues, nodes, contract_path, old, known, deadline)
            per_gate.append(report)
        turn = rec["root_path"]["current_turn_terminal_id"]
        turn_stats = next(t for t in primary["roots"][rec["root"]]["user_turns"] if t["last_id"] == turn)
        rows.append({"key": rec["key"], "root": rec["root"], "frozen_selected_window": rec["key"] in primary["windows"],
                     "turn_index": turn_stats["turn_index"], "observed_turn_jct_ns": turn_stats["observed_jct_ns"],
                     "observed_logical_root_jct_ns": primary["roots"][rec["root"]]["observed_root_jct_ns"],
                     "request_ttft_ns": rec["ttft_ns"], "request_jct_ns": rec["jct_ns"],
                     "actual_first_verified_endpoint": rec["first_endpoint"],
                     "path": rec["root_path"], "exact_full_recorded_verdicts": per_gate,
                     "native_adder_recorded_verdicts": [{"since_first_exact_reject_ns": mono(e) - first,
                            "attempt": e["attempt_id"], "decision": e["decision"], "committed": e["committed"],
                            "host_loaded_tokens": e["host_loaded_tokens"]} for e in sorted(native["osdi_weka_native_admission"], key=mono)],
                     "observed_rejection_intervals": [{k: x[k] for k in ("attempt_id", "reject_observation_span_ns",
                            "first_reject_to_budget_pass_ns", "first_reject_to_commit_ns", "first_reject_to_attempt_gpu_ns")}
                            for x in rec["actual_native_budget_rejections"]],
                     "other_actual_uncommitted_no_token": rec["other_actual_uncommitted_no_token"]})
    return {"status": "SEALED_NATIVE_FULL_GATE_RELIEF_AUDIT_PASS", "contract_sha256": contract_sha,
            "primary_audit_sha256": accepted_sha, "analyzer_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "raw_sha256": {k: primary["receipt_sha256"][k] for k in ("host-compression.jsonl", "rev17-telemetry.jsonl")}
                          | {"placement-policy.jsonl": placement_sha},
            "scope": "Observed FULL predicate and exact prior/later receipts. Host continuation removal fixes Device head and all other budget terms. No workspace, decode, scheduling, latency or realizable capacity credit is assigned.",
            "recorded_state_note": "Observer records reject state transitions and later budget pass, not every scheduler poll. Whole-node geometry and a later physically returned edge do not prove earlier release.",
            "rejected_requests": len(rows), "exact_full_rejected_requests": len(exact),
            "preregistered_rejected_requests": sum(row["frozen_selected_window"] for row in rows), "requests": rows}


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
