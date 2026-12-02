"""One model worker, two byte-matched short Host branches, with production graphs."""
from contextlib import ExitStack
import asyncio
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
from types import SimpleNamespace

from qualify_host import QualArm, HERE, ROOT, PORT, GPU, base, weka, make_row
from run_graph_arm import GraphArm
from run_host_arm import get_sha

PACKED = "resident-graph-packed"


class DualGraph(QualArm, GraphArm):
    def prepare(self, out, manifest, direct, port):
        new = super().prepare(out, manifest, direct, port)
        path = Path(self.mappings["scheduler"][1].rsplit(":", 2)[0])
        old_sha = get_sha(path)
        text = path.read_text()
        assert text.count("from forced_host_evict import maybe_evict") == 1
        text = text.replace("from forced_host_evict import maybe_evict", "from repeat_evict import maybe_evict")
        compile(text, str(path), "exec")
        path.write_text(text)
        server = out / "server.sh"
        server.write_text(server.read_text().replace(old_sha, get_sha(path)))
        proof = out / "resident-profile.json"
        record = json.loads(proof.read_bytes())
        record["source_sha256"]["scheduler"]["overlay_sha256"] = get_sha(path)
        base.write(proof, record)
        return new


async def replay(out, port, rows):
    timeline = weka.Timeline(out)
    receipts = {}
    try:
        for key in ("middle", "donor"):
            item = rows[key]
            receipts[key] = await asyncio.wait_for(
                weka.send(out, port, item, base.canonical(item["payload"]), timeline), 165,
            )
            base.quiescence(out, receipts[key]["end_wall_ns"] / 1e9, timeout=65)
        emitted = base.tail_lines(out / "host-compression.jsonl", 16 * 2**20)
        publication, = [e for e in emitted if e.get("rid") == rows["donor"]["rid"]
                        and e["event"] == "osdi_finish_checkpoint_backup"
                        and e["protected_tokens"] == 8192]
        node = publication["node"]
        for phase in ("packed", "native"):
            target = out / "evict-request"
            temporary = target.with_suffix(".next")
            temporary.write_text(json.dumps({"arm": phase, "node": node}))
            temporary.replace(target)
            expires = time.monotonic() + 12
            while not (out / f"{phase}-evict-complete").exists():
                if time.monotonic() > expires:
                    raise TimeoutError("actual eviction did not complete")
                await asyncio.sleep(.02)
            item = rows[phase]
            receipts[phase] = await asyncio.wait_for(
                weka.send(out, port, item, base.canonical(item["payload"]), timeline), 165,
            )
            if phase == "packed":
                base.quiescence(out, receipts[phase]["end_wall_ns"] / 1e9, timeout=65)
        trace = [json.loads(line) for line in (out / "residency.jsonl").read_text().splitlines()]
        auth, = [e for e in trace if e["event"] == "host_packed_authenticated"]
        ep = auth["endpoint_tokens"]
        events = {"host_packed_bound", "host_packed_decode", "host_packed_released"}
        assert events.issubset(e["event"] for e in trace)
        assert ep == 8192
        assert auth["original_device_tokens"] == auth["original_host_tokens"] == 4096
        assert receipts["native"]["meta"]["cached_tokens"] == ep
        assert receipts["native"]["input_sha256"] == receipts["packed"]["input_sha256"]
        emitted = base.tail_lines(out / "host-compression.jsonl", 16 * 2**20)
        native_source = [
            x for x in emitted
            if x.get("rid") == rows["native"]["rid"] and x.get("event") == "osdi_weka_native_admission"
        ]
        assert any(x.get("host_loaded_tokens") == ep and x.get("matched_device_tokens") == ep
                   for x in native_source)
        physical = [x for x in trace if x["event"] == "graph_qualification_forced_evict"]
        assert [x["arm"] for x in physical] == ["packed", "native"]
        assert [x["returned_full"] for x in physical] == [4096, 4096]
        assert [x["retained_device_tokens"] for x in physical] == [4096, 0]
        source = {item["rid"]: item for item in trace if item["event"] == "graph_qualification_hq_source"}
        native_hq = source[rows["native"]["rid"]]
        packed_hq = source[rows["packed"]["rid"]]
        assert native_hq["source_shape"] == packed_hq["source_shape"] == [32, 32]
        crc = [x for x in emitted if x.get("event") == "rev15_restore_representation"
               and x.get("rid") in {r["rid"] for r in (rows["native"], rows["packed"])}]
        assert len(crc) == 2
        assert all(x["anchor"] == node and x["crc_verified_frames"] == 65 for x in crc)
        hq_keys = ("source_identity", "payload_sha256", "frame_crc32", "state_sha256")
        source_match = native_hq["anchor"] == packed_hq["anchor"] == node and all(
            native_hq[k] == packed_hq[k] for k in hq_keys
        )
        output_match = receipts["native"]["output_ids"] == receipts["packed"]["output_ids"]
        status = "PASS" if source_match and output_match else "SOURCE_DIFF" if not source_match else "OUTPUT_DIFF"
        base.write(out / "graph-qual-proof.json",
                   dict(status=status, output_ids_match=output_match, endpoint_tokens=ep, trace=trace,
                        native_full_hq_source_packed_match=source_match, shared_host_anchor=node,
                        source_crc=crc, source_publication=publication,
                        native_admission=native_source, clients=receipts,
                        no_serving_performance_claim=True))
        assert status == "PASS", status
    finally:
        timeline.close()


def main():
    name = sys.argv[1]
    assert re.fullmatch(r"grid-host-graph-[a-z0-9-]+", name)
    wire, _ = weka.load_wire("631738ac")
    donor = wire["rows"]["donor"]
    rows = {}
    for key, rid, length in (("middle", "resident-graph-middle", 4097),
                             ("donor", "resident-graph-donor", 8193),
                             ("packed", PACKED, 8226),
                             ("native", "resident-graph-native", 8226)):
        row = make_row(donor, key, rid, length, 8)
        row["payload"]["cache_salt"] = "resident-graph-one-anchor"
        row["payload_sha256"] = base.sha(base.canonical(row["payload"]))
        rows[key] = row
    weka.RIDS = tuple(row["rid"] for row in rows.values())
    weka.replay = replay
    weka.PORT = PORT
    arm = DualGraph("keep", 8192, PACKED, total_tokens=24576, force=True)
    arm.install(name)
    m = json.loads((base.SOURCE / "manifest.json").read_bytes())
    m["gpu_uuid"] = GPU
    cfg = m["config"]
    cfg.update(gpu_index=1, numa_node=1, server_cpus="40-63,104-111", client_cpus="36-39",
               ssd_root="/dev/shm", ssd_cap_gib=8, ssd_high_gib=7, ssd_low_gib=6)
    import runtime
    runtime.SSD_ROOT = "/dev/shm"
    out = HERE / name
    signal.signal(signal.SIGTERM, base.interrupted)
    with ExitStack() as scope:
        lock = scope.enter_context((ROOT / "rev12/gpu1.lock").open("a+"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for rec in base.lock_cpu_resources(SimpleNamespace(**cfg), ROOT):
            scope.enter_context(rec)
        base.inspect_gpu(m, PORT)
        base.write(HERE / (name + "-pid.json"), dict(pid=os.getpid(), gpu=GPU, port=PORT))
        base.serve(out, m, rows, True, PORT)
        (out / "arm-drained").touch(exist_ok=False)


if __name__ == "__main__":
    main()
