"""Join the two frozen 631 service arms by logical page and actual eviction."""
from datetime import datetime, timezone
import json
from math import ceil
from pathlib import Path
import re
from statistics import median
import sys


def read(path, name):
    with (path / name).open() as f:
        for line in f:
            yield json.loads(line)


def client(path, key):
    return json.loads((path / f"{key}.json").read_bytes())


def gap(path, key, first, last):
    progress = client(path, key)["token_progress"]
    values = sorted((b[1] - a[1]) / 1e6
                    for a, b in zip(progress, progress[1:]) if first <= b[0] <= last)
    return {"n": len(values), "median_ms": median(values), "p95_ms": values[ceil(.95 * len(values)) - 1]}


def graph_sample(path, start, end):
    pattern = re.compile(r"^\[([^]]+)\] Decode batch, #running-req: (\d+), .*cuda graph: (True|False), gen throughput \(token/s\): ([0-9.]+)")
    groups = {}
    with (path / "server.log").open() as f:
        for line in f:
            match = pattern.search(line)
            if not match:
                continue
            date, count, graph, throughput = match.groups()
            sec = datetime.fromisoformat(date).replace(tzinfo=timezone.utc).timestamp()
            if start < sec < end:
                groups.setdefault((int(count), graph == "True"), []).append(float(throughput))
    return [dict(batch=count, graph=graph, samples=len(xs), median_aggregate_tps=median(xs))
            for (count, graph), xs in sorted(groups.items())]


def main(native, packed):
    nr, pr = client(native, "revisit"), client(packed, "revisit")
    assert nr["input_sha256"] == pr["input_sha256"]
    rid = pr["rid"]
    events = list(read(packed, "residency.jsonl"))
    bound, = [e for e in events if e["event"] == "host_packed_bound"]
    promoted, = [e for e in events if e["event"] == "host_packed_promoted"]
    t0, t1 = bound["wall_ns"], promoted["wall_ns"]
    matches = list(read(packed, "rev17-telemetry.jsonl"))
    m, = [e for e in matches if e["event"] == "rev17_req_match" and e["rid"] == rid]
    assert m["device_tokens"] == 81920 and m["host_hit_length"] == 75776
    pages = m["logical_page_key_digests"][:m["device_tokens"] // 256]
    assert len(set(pages)) == len(pages)
    prefixes = {digest: (index + 1) * 256 for index, digest in enumerate(pages)}
    p = list(read(packed, "placement-policy.jsonl"))
    publications = {n["node"]: (e, n) for e in p if e["event"] == "osdi_placement_native_host_published"
                    for n in e["after"]["nodes"] if n["endpoint_page_digest"] in prefixes}
    evictions = [e for e in p if e["event"] == "osdi_placement_native_device_victim"
                 and e["before"]["node"] in publications
                 and not e["before"]["full_device_evicted"] and e["after"]["full_device_evicted"]]
    h = list(read(packed, "host-compression.jsonl"))
    destinations = [e for e in h if e["event"] in ("hq_allocator_free", "rev15_native_host_load")]
    ownership = []
    for e in sorted(evictions, key=lambda e: e["time_unix_ns"]):
        before = e["before"]
        n = before["node"]
        ack, original = publications[n]
        key = before["endpoint_page_digest"]
        size = original["full_host_indices"]
        assert (key == original["endpoint_page_digest"] and size == 4096
                and original["backuped_identity_registered"] and not original["full_device_evicted"]
                and ack["time_unix_ns"] < m["time_unix_ns"] < t0 < e["time_unix_ns"] < t1)
        free, = [x for x in destinations if x["event"] == "hq_allocator_free"
                 and x.get("victim_node") == n and x["component"] == "full"]
        assert free["returned"] == size and abs(round(free["time_unix"] * 1e9) - e["time_unix_ns"]) < 1e7
        ownership.append(dict(node=n, logical_begin=prefixes[key] - size, logical_end=prefixes[key],
                              digest=key, host_ack_ns=ack["time_unix_ns"],
                              evicted_wall_ns=e["time_unix_ns"], eviction_call=free["eviction_call"],
                              evicted_after_bind_s=(e["time_unix_ns"] - t0) / 1e9,
                              raw_slots_returned=free["returned"]))
    ends = sorted(e["logical_end"] for e in ownership)
    assert ends == list(range(4096, 81921, 4096))
    assert [e["logical_end"] for e in ownership] == ends[::-1]
    native_loads = [e for e in destinations if e["event"] == "rev15_native_host_load"
                    and e.get("accepted") and round(e["time_unix"] * 1e9) < t1]
    nload, = native_loads
    own = {row["node"] for row in ownership}
    assert nload["node"] not in own and nload["rid"] == client(packed, "child-375-5")["rid"]
    assert max((len(set(pages).intersection(e["logical_page_key_digests"]))
                for e in matches if e["event"] == "rev17_req_match" and e["rid"] == nload["rid"]), default=0) == 0
    donor = client(packed, "donor")
    d = [e for e in matches if e["event"] == "rev17_req_insert" and e["rid"] == donor["rid"]]
    assert all(e["logical_page_key_digests"][:len(pages)] == pages[:len(e["logical_page_key_digests"])] for e in d)
    assert donor["meta"]["cached_tokens"] == 0
    seconds = (t1 - t0) / 1e9
    weighted = sum((e["evicted_wall_ns"] - t0) * e["raw_slots_returned"] for e in ownership)
    results = dict(
        status="STATIC_TRACE_PASS",
        inputs=[str(native), str(packed)],
        bound_wall_ns=t0, promoted_wall_ns=t1, packed_window_s=seconds,
        initially_original_bf16_tokens=m["device_tokens"], initial_hq_host_tokens=m["host_hit_length"],
        edges=ownership, native_loads_before_promotion=native_loads,
        average_alive_tokens_time_weighted=weighted / (t1 - t0),
        average_alive_fraction_full_packed_prefix=weighted / (t1 - t0) / bound["endpoint_tokens"],
        same_hq_native_mirror_proven_tokens=0,
        client_gap_ms={
            k: {"prior": gap(native, k, low, high), "packed": gap(packed, k, low, high)}
            for k, low, high in (("child-369-8", 9, 1317), ("child-356-13", 502, 1810),
                                 ("child-377-0", 2, 125), ("child-378-0", 2, 119))
        },
        post_promotion_long_child_matched_gap_ms={
            "prior": gap(native, "child-356-13", 1811, 2810), "packed": gap(packed, "child-356-13", 1811, 2810)},
        baseline_overlap_graphs=graph_sample(native, nr["wire_wall_ns"] / 1e9,
                                             client(native, "child-369-8")["end_wall_ns"] / 1e9),
        packed_overlap_graphs=graph_sample(packed, t0 / 1e9, t1 / 1e9),
        after_promotion_graphs=graph_sample(packed, t1 / 1e9, t1 / 1e9 + 60),
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
