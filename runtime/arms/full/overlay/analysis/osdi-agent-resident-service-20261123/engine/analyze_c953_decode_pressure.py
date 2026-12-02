"""Join the C953 simple promote trace to original Device segments and decode pressure."""
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path
import sys

from analyze_mirror_opportunity import client, read

PAGE = 256
LAYERS = 16


def wall(row):
    return row.get("wall_ns") or row.get("time_unix_ns") or round(row["time_unix"] * 1e9)


def pages(tokens):
    return (tokens + PAGE - 1) // PAGE


def event(rows, kind, **fields):
    found, = [e for e in rows if e["event"] == kind and all(e.get(k) == v for k, v in fields.items())]
    return found


def main(path):
    assert (path / "arm-drained").is_file()
    target = client(path, "revisit")
    donor = client(path, "donor")
    side = client(path, "child-29-2")
    rid = target["rid"]
    r = list(read(path, "residency.jsonl"))
    auth = event(r, "host_packed_authenticated", rid=rid)
    bound = event(r, "host_packed_bound", rid=rid)
    entry = event(r, "host_packed_decode", rid=rid)
    release = event(r, "host_packed_released", rid=rid)
    promotions = [e for e in r if e["event"] == "host_packed_promoted" and e.get("rid") == rid]
    first, end = wall(entry), min([wall(release), *map(wall, promotions)])
    assert release["previous_status"] == "compressed" and not promotions
    clean_views = release["calls"]
    assert clean_views["decode"] == clean_views["materialized_decode"] == 5804 * LAYERS
    assert target["meta"]["completion_tokens"] == 5804 and target["meta"]["num_retractions"] == 0

    trace = list(read(path, "rev17-telemetry.jsonl"))
    before = event(trace, "rev17_req_match", rid=rid)
    assert before["device_tokens"] == auth["original_device_tokens"] == 98304
    assert before["host_hit_length"] == auth["original_host_tokens"] == 66560
    assert before["best_match"]["node"] == auth["node"]
    key = before["logical_page_key_digests"][:before["device_tokens"] // PAGE]
    assert len(set(key)) == len(key)
    assert donor["meta"]["cached_tokens"] == 0
    ordered_end = {part: (i + 1) * PAGE for i, part in enumerate(key)}

    initial = {}
    for e in trace:
        if e["event"] != "rev17_req_insert" or e.get("rid") != donor["rid"] or wall(e) >= wall(before):
            continue
        node = e["last_device"]
        own = node["own_hash_digests"]
        match = node["ancestor_hash_digests"] + own
        if own and len(match) <= len(key) and key[:len(match)] == match:
            assert not node["full_device_evicted"]
            initial[node["node"]] = ((len(match) - len(own)) * PAGE, len(match) * PAGE,
                                      own[-1], wall(e))
    assert sorted((a, b) for a, b, *_ in initial.values()) == [(a, a+4096) for a in range(0, 98304, 4096)]

    placements = list(read(path, "placement-policy.jsonl"))
    acquired = defaultdict(list)
    for e in placements:
        if e["event"] != "osdi_placement_native_host_published" or wall(e) >= wall(before):
            continue
        for node in e["after"]["nodes"]:
            if node.get("endpoint_page_digest") in ordered_end:
                acquired[node["node"]].append((e, node))
    all_host = list(read(path, "host-compression.jsonl"))
    native_loads = [e for e in all_host if wall(e) < end and e["event"] in
                    {"rev15_native_host_load", "rev15_native_load_ack", "rev9_restore_submitted"}]
    read_io = [e for e in trace if e["event"] == "rev17_physical_io" and wall(e) < end and e["direction"] == "READ"]
    assert not native_loads and not read_io

    side_match = [e for e in trace if e["event"] == "rev17_req_match" and e["rid"] == side["rid"]]
    shared = min(next((i for i, (a,b) in enumerate(zip(e["logical_page_key_digests"], key)) if a != b),len(key))
                 for e in side_match) * PAGE
    assert shared == 768
    trunk_src, = [(record, node) for tag, group in acquired.items() if tag not in initial for record,node in group
                  if ordered_end[node["endpoint_page_digest"]] == shared and node["full_host_indices"] == shared]
    assert not trunk_src[1]["full_device_evicted"]
    echo, = [e for e in trace if e["event"] == "rev17_req_insert" and e["last_device"]["node"] == trunk_src[1]["node"]]
    assert echo["insert_prefix_len"] == shared and echo["last_device"]["own_hash_digests"] == key[:shared//PAGE]

    full_free = [e for e in all_host if e["event"] == "hq_allocator_free" and e["component"] == "full"]
    evict = {e["eviction_call"]: e for e in all_host if e["event"] == "hq_native_evict_for_alloc"}
    snapshots = [e for e in all_host if e["event"] == "osdi_weka_native_snapshot"]
    sample_times = [wall(s) for s in snapshots]
    delivered_times = [t for _, _, t in target["token_progress"]]
    assert len(delivered_times) == 5804
    spans = []
    losses = []
    for n, (lo, hi, digest, inserted_at) in sorted(initial.items(), key=lambda pair: pair[1][0]):
        pub, val = acquired[n][0]
        assert inserted_at <= wall(pub) < wall(before)
        assert val["endpoint_page_digest"] == digest and not val["full_device_evicted"] and val["full_host_indices"] == hi-lo
        transitions = [e for e in placements if e["event"] == "osdi_placement_native_device_victim"
                       and e["before"].get("node") == n and wall(e) < end
                       and not e["before"]["full_device_evicted"] and e["after"]["full_device_evicted"]]
        returns = [e for e in full_free if e.get("victim_node") == n and wall(e) < end]
        assert len(transitions) == len(returns) <= 1
        span = dict(node=n, logical_range=[lo, hi], logical_endpoint_digest=digest,
                    donor_native_insert_ns=inserted_at, initial_host_publish_ns=wall(pub),
                    censored_at_parent_exit=not transitions)
        if transitions:
            t, = transitions
            f, = returns
            assert t["before"]["endpoint_page_digest"] == digest and f["returned"] == hi-lo
            assert abs(wall(t) - wall(f)) < 10**7
            change = evict[f["eviction_call"]]
            pos = bisect_right(sample_times, wall(t))
            c = bisect_right(delivered_times, wall(t))
            q = snapshots[pos-1]
            low = next((v["output_done"] for v in q["active"] if v["rid"] == rid), None)
            high = next((v["output_done"] for v in snapshots[pos]["active"] if v["rid"] == rid), None)
            span.update(evicted_after_first_packed_decode_s=(wall(t)-first)/1e9,
                        allocated_with_parent_extend=f["allocation_call"] is not None,
                        evict_call=f["eviction_call"], physical_slots_returned=f["returned"],
                        target_client_outputs_at_event=c, neighboring_scheduler_output_done=[low, high],
                        allocator_kv_shortfall=change["kv_shortfall"], pending_native_waiters=q["waiting"],
                        free_before_reclaim=change["kv_avail_before"], free_after_reclaim=change["kv_avail_after"])
            losses.append((wall(t), hi-lo, span))
        spans.append(span)
    losses.sort(key=lambda row: row[0])
    assert [s["node"] for _, _, s in losses] == [25,24,23,22,21,20,19,18,17]
    assert losses[0][0] < wall(bound) < first
    step_reclaims = [s for t,_,s in losses if first <= t < end]
    assert len(step_reclaims) == 8 and all(not s["allocated_with_parent_extend"] and
              s["allocator_kv_shortfall"] == PAGE and not s["pending_native_waiters"] for s in step_reclaims)
    assert all(s["censored_at_parent_exit"] for s in spans if s["node"] <= 16)
    weighted = sum((ho-lo) * (min([t for t,_,s in losses if s is span]+[end]) - first)
                   for span in spans for lo,ho in [span["logical_range"]]
                   if not any(t < first and s is span for t,_,s in losses))
    initial_alive = 98304 - sum(n for t, n, _ in losses if t < first)
    final_alive = 98304 - sum(n for _, n, _ in losses)

    extension = [e for e in all_host if e["event"] == "hq_native_extend_alloc"]
    pa, = [e for e in extension if e["rids"] == [rid]]
    sa = min((e for e in extension if side["rid"] in e["rids"]), key=lambda e: e["start_ns"])
    before_prefill = next(e for e in evict.values() if e["allocation_call"] == pa["allocation_call"])
    assert before_prefill["eviction_call"] == losses[0][2]["evict_call"]
    prefill_debit = pa["kv_avail_before"] + before_prefill["kv_evicted"] - pa["kv_avail_after"]
    tail = event(r, "host_packed_suffix_unpublished", rid=rid)["suffix_tokens"]
    assert prefill_debit == pages(pa["extend_tokens"]) * PAGE == 3584 and tail == pa["extend_tokens"] + 5804
    def present(q):
        return next((i["output_done"] for i in q["active"] if i["rid"] == rid), None)
    grouped = [s for s in snapshots if first <= wall(s) <= end and present(s) is not None]
    def budget(q):
        free, evictable = q["free_tokens"], q["evictable_tokens"]
        return dict(parent_server_output_done=present(q), free=free, evictable=evictable,
                    free_plus_evictable=free+evictable, from_first_decode_s=(wall(q)-first)/1e9)
    low = min(grouped, key=lambda s: s["free_tokens"] + s["evictable_tokens"])
    print(json.dumps(dict(
        status="STATIC_TRACE_PASS", source=str(path), raw_original_bf16_certified_tokens=98304,
        original_host_hichq_tokens=66560, certified_same_hq_native_tokens=0,
        native_full_load_events_before_censor=len(native_loads), storage_read_events_before_censor=len(read_io),
        first_packed_decode_wall_ns=first, censor_wall_ns=end, actual_materialized_decode_steps=5804,
        native_bf16_at_first_packed_decode=initial_alive, native_bf16_at_censor=final_alive,
        average_alive_time_weighted_tokens=weighted/(end-first),
        average_alive_fraction_full_prefix=weighted/(end-first)/auth["endpoint_tokens"],
        raw_device_spans=spans, shared_nested_first_prefix=dict(node=trunk_src[1]["node"], tokens=shared,
            no_extra_count=True, observed_insert_reused_existing_prefix=echo["insert_prefix_len"]),
        actual_side_execution_order=dict(side_child="child-29-2",
            first_extension_ahead_of_parent_s=(pa["start_ns"]-sa["start_ns"])/1e9,
            first_sse_ahead_of_parent_s=(target["token_progress"][0][1]-side["token_progress"][0][1])/1e9),
        suffix_own_charge=dict(prefill_new_tokens=pa["extend_tokens"], prefill_physical_slots=prefill_debit,
            native_prefill_reclaimed_slots=before_prefill["kv_evicted"], final_logical_tail=tail,
            final_physical_tail_pages=pages(tail), decode_growth_raw_slots=pages(tail)*PAGE-prefill_debit),
        sampled_shared_native_budget=dict(count=len(grouped), first=budget(grouped[0]),
            minimum=budget(low), last_before_release=budget(grouped[-1])),
        record_limit="Published logical native spans plus real frees. Client ordinals at evictions are observations, not per-kernel launch ranks. Continued residency is right-censored at the packed request exit.",
        lock_counterfactual="No fixed mirror was active. These are actual decode-time reclaim events with no native waiter. A fixed lock protecting an actual victim would constrain reclaim. Its exact admissions, alternative victims and stalls require a separate policy trace.",
    ), indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
