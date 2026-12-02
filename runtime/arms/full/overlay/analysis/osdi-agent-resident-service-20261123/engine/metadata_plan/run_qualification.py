"""Isolated real Host/reclaim fixture with matched decode timing for both arms."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from overlay import attach
import qualify_mirror as previous


def fixture_receipt():
    wire, provenance = previous.weka.load_wire("631738ac")
    rows = wire["rows"]
    sizes = {"middle":("donor","mirror-middle",4097,8),
             "donor":("donor","mirror-donor",8193,8),
             "packed":("donor",previous.PACKED,8226,192),
             "reuser":("child-356-13",previous.BODY,9000,8)}
    receipt = {}
    for key,(source,rid,size,out) in sizes.items():
        row = previous.make_row(rows[source],key,rid,size,out)
        row["payload"]["cache_salt"] = "mirror-reuser" if key=="reuser" else "mirror-checkpoint"
        receipt[key] = dict(source=source,rid=rid,input_tokens=size,output_tokens=out,
            input_ids_sha256=row["input_ids_sha256"],payload_sha256=previous.base.sha(previous.base.canonical(row["payload"])))
    return dict(wire_sha256=provenance["wire_sha256"],rows=receipt,release_after_packed_outputs=48)


def configure(opts):
    class Qualification(previous.Qualification):
        def add_mirror(self, out):
            if opts.mirror == "partial":
                super().add_mirror(out)

        def prepare(self, out, manifest, direct, port):
            relocated = super().prepare(out,manifest,direct,port)
            attach(self,out,optimize=opts.variant=="plan",timing=True)
            previous.base.write(out/"metadata-fixture.json",fixture_receipt())
            return relocated

    return Qualification


async def replay(out, port, rows, mirror):
    from qualify_mirror import condition, weka, base

    timeline = weka.Timeline(out)
    freeze = json.loads((out/"metadata-fixture.json").read_bytes())
    assert {k:r["payload_sha256"] for k,r in rows.items()} == {k:r["payload_sha256"] for k,r in freeze["rows"].items()}

    async def send(key):
        row = rows[key]
        return await weka.send(out,port,row,base.canonical(row["payload"]),timeline)

    async def evict(phase, actual):
        temp = out/"mirror-control.next"
        temp.write_text(json.dumps([phase,actual]))
        temp.replace(out/"mirror-control")
        await condition((out/f"mirror-{phase}-complete").exists)

    try:
        for key in ("middle","donor"):
            receipt = await asyncio.wait_for(send(key),165)
            base.quiescence(out,receipt["end_wall_ns"]/1e9,timeout=65)
        logs = base.tail_lines(out/"host-compression.jsonl",16*2**20)
        node, = [e["node"] for e in logs if e.get("rid")==rows["donor"]["rid"]
                 and e["event"]=="osdi_finish_checkpoint_backup" and e["protected_tokens"]==8192]
        await evict("initial",node)
        owner = asyncio.create_task(send("packed"))
        await condition(lambda:timeline.inflight.get("packed",0)>=freeze["release_after_packed_outputs"])
        await evict("revoke",node)
        peer = asyncio.create_task(send("reuser"))
        a,b = await asyncio.wait_for(asyncio.gather(owner,peer),165)
        base.quiescence(out,max(a["end_wall_ns"],b["end_wall_ns"])/1e9,timeout=65)

        trace = [json.loads(line) for line in (out/"residency.jsonl").read_text().splitlines()]
        def exactly(event):
            row, = [e for e in trace if e["event"]==event]
            return row

        authenticated = exactly("host_packed_authenticated")
        stage = exactly("host_packed_staged")
        released = exactly("host_packed_released")
        timing = exactly("metadata_qualification_decode_timing")
        assert authenticated["endpoint_tokens"] == stage["endpoint_tokens"] == 8192
        assert stage["prior_device_tokens"] == stage["prior_host_tokens"] == 4096
        assert released["calls"]["mixed_decode"] > 0 and released["previous_status"]=="compressed"
        assert released["calls"]["materialized_decode"] == len(timing["rows"])*16
        assert all(r["layers"]==16 and r["gpu_span_first_to_last_layer_ms"]>0 and r["cpu_packed_calls_ms"]>0
                   for r in timing["rows"])
        assert any(r["batch"]>1 for r in timing["rows"])
        no_mirror = all(r["borrowed_pages"]==0 for r in timing["rows"])
        assert no_mirror == (mirror=="off")
        before,after = [e for e in trace if e["event"]=="mirror_qualify_evict"]
        assert before["phase"]=="initial" and after["phase"]=="revoke"
        assert after["active_packed"] and after["after"]-after["before"]==4096
        shared = set(after["physical_pages"]) & {p for e in trace
            if e["event"]=="mirror_qualify_reuser" and e["active_packed"] for p in e["physical_pages"]}
        assert shared
        if mirror=="partial":
            views = [e for e in trace if e["event"]=="mirror_forward_view"]
            assert [e["live_native_pages"] for e in views]==[16,0]
            assert views[0]["wall_ns"] < after["wall_ns"] < views[1]["wall_ns"]
            assert any(e["event"]=="mirror_reclaim_fenced" and e["overlapping_pages"]>0
                       and e["wall_ns"]<=after["wall_ns"] for e in trace)
        assert a["meta"]["num_retractions"]==b["meta"]["num_retractions"]==0
        base.write(out/"metadata-proof.json",dict(status="MECHANISM_AND_TIMING_PASS",mode=mirror,
            source_wires={k:r["payload_sha256"] for k,r in rows.items()},run=out.name,
            reused_native_pages=sorted(shared),timing=timing,
            receipts={p["key"]:{k:p[k] for k in ("output_sha256","first_token_monotonic_ns","token_progress","meta")}
                      for p in (a,b)}))
    finally:
        timeline.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant",choices=("original","plan"))
    parser.add_argument("mirror",choices=("off","partial"))
    parser.add_argument("name")
    parser.add_argument("--prepare-only",action="store_true")
    opts = parser.parse_args()
    assert re.fullmatch(r"grid-mirror-qual-meta-[a-z0-9-]+",opts.name)
    os.environ["RESIDENT_MIRROR_MODE"] = "original-bf16"
    os.environ["RESIDENT_MIRROR_POLICY"] = "revocable"
    previous.Qualification = configure(opts)

    async def play(out,port,rows):
        await replay(out,port,rows,opts.mirror)

    previous.replay = play
    sys.argv = [sys.argv[0],opts.name] + (["--prepare-only"] if opts.prepare_only else [])
    previous.main()


if __name__ == "__main__":
    main()
