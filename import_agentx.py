"""Convert a frozen AgentX mixed-200 export to the portable replay contract."""
import argparse
import gzip
from hashlib import sha256
import heapq
import json
from pathlib import Path
import struct

from osdi_tp8_geometry import require


def canonical(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode()


def checksum(value):
    return sha256(value).hexdigest()


def convert(directory):
    raw = (directory / "contract.json").read_bytes()
    source = json.loads(raw)
    proof = json.loads((directory / "transport-input-proof.json").read_bytes())
    require(source["source_group_disposition"] == "AGENTX_TP2_MIXED200_V1"
            and checksum(raw) == proof["contract_sha256"], "AgentX source contract or version differs")
    nodes = {n["id"]: n for root in source["roots"].values() for n in root["nodes"]}
    targets = {key: n for key, n in nodes.items() if n["kind"] == "target"}
    require(len(targets) == proof["target_calls"] == 200, "expected 200 transport bodies")
    endpoints = json.loads((directory / "source-endpoints.json").read_bytes())
    canonical_endpoints = checksum(canonical(endpoints))
    require(canonical_endpoints == proof["source_endpoint_map_sha256"], "AgentX endpoints changed")
    roots = {node["id"]: root for root, group in source["roots"].items() for node in group["nodes"]}
    joins = {n["target"] for entry in endpoints.values() for n in entry["source_joins"]}
    rows, pending, forward = {}, {}, {}
    manifest = []
    for name, node in sorted(targets.items()):
        key = node["key"]
        require(Path(key).name == key and key == name, "invalid AgentX wire key")
        wire = gzip.decompress((directory / "wire" / f"{key}.json.gz").read_bytes())
        body = json.loads(wire)
        ids = body["input_ids"]
        expected = dict(temperature=0, ignore_eos=True, max_new_tokens=node["output"])
        require((checksum(wire) == node["payload_sha256"] or checksum(canonical(body)) == node["payload_sha256"])
                and checksum(struct.pack(f"<{len(ids)}I", *ids)) == node["input_ids_sha256"]
                and len(ids) == node["input_tokens"] and body["rid"] == node["rid"]
                and body["sampling_params"] == expected and body["stream"] is True, f"invalid AgentX wire {name}")
        manifest.append([key, node["payload_sha256"], node["input_ids_sha256"]])
        after = []
        for edge in node["deps"]:
            parent = nodes[edge["id"]]
            event = "end"
            if parent["kind"] == "external":
                require(parent["source_phase"] == "parent_request_release_marker" and not parent["deps"],
                        "unsupported external AgentX event")
                parent, event = targets[parent["parent_target"]], "start"
            require(parent["kind"] == "target", "unsupported AgentX dependency")
            after.append({"id": parent["id"], "at": event, "delay_s": edge["lag_ms"] / 1000})
        rows[name] = {"id": name, "input_ids": ids, "max_new_tokens": node["output"],
                      "arrival_s": node.get("absolute_floor_ms", 0) / 1000,
                      "after": after, "segment": roots[name], "join": name in joins}
        pending[name] = len(after)
        for edge in after:
            forward.setdefault(edge["id"], []).append(name)

    require(checksum(canonical(manifest)) == proof["wire_set_sha256"], "AgentX wire set changed")
    require(sum(row["max_new_tokens"] for row in rows.values()) == proof["outputs"]
            and sum(len(row["input_ids"]) for row in rows.values()) == proof["input_tokens"], "AgentX token totals drifted")
    queue = [(r["arrival_s"], name) for name, r in rows.items() if not pending[name]]
    heapq.heapify(queue)
    ordered = []
    while queue:
        _, name = heapq.heappop(queue)
        ordered.append(rows[name])
        for child in forward.get(name, ()):
            pending[child] -= 1
            if pending[child] == 0:
                heapq.heappush(queue, (rows[child]["arrival_s"], child))
    require(len(ordered) == len(rows), "AgentX dependency cycle")
    return ordered


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path, help="destination JSON; keep the generated wire outside Git")
    args = parser.parse_args()
    rows = convert(args.export)
    with args.output.open("x") as stream:
        json.dump(rows, stream, separators=(",", ":"))
    print(f"{len(rows)} requests written to {args.output}")
