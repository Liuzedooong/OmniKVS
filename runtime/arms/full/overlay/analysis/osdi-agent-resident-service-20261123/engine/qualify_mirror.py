"""Exercise a reusable native page while a real continuation keeps its packed copy."""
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
from run_revocable_mirror import MirrorGraph
from run_host_arm import get_sha
from patch_engine import replace

BODY = "mirror-request-requiring-native-slots"
PACKED = "mirror-live-packed"


def extent(source):
    anchor = '''        from host_execution import bind as bind_packed_host
        bind_packed_host(self)
'''
    return replace(source, anchor, anchor + '''        from mirror_qualify_hook import record_extent
        record_extent(self, out_cache_loc)
''')


class Qualification(QualArm, MirrorGraph):
    def prepare(self, out, manifest, direct, port):
        new = super().prepare(out, manifest, direct, port)
        server = out / "server.sh"
        sh = server.read_text()
        profile_path = out / "resident-profile.json"
        profile = json.loads(profile_path.read_bytes())
        for name, patch in (
            ("scheduler", lambda s: replace(s, "from forced_host_evict import maybe_evict",
                                            "from mirror_qualify_hook import maybe_evict")),
            ("schedule_batch", extent),
        ):
            path = Path(self.mappings[name][1].rsplit(":", 2)[0])
            old = get_sha(path)
            text = patch(path.read_text())
            compile(text, str(path), "exec")
            path.write_text(text)
            new_sha = get_sha(path)
            sh = sh.replace(old, new_sha)
            profile["source_sha256"][name]["overlay_sha256"] = new_sha
        src = HERE / "mirror_qualify_hook.py"
        path = out / "launch-sources/resident" / src.name
        path.write_bytes(src.read_bytes())
        target = "/work/" + str(src.relative_to(ROOT))
        self.mappings["mirror_qualify_hook"] = (None, f"{path}:{target}:ro")
        profile["source_sha256"]["mirror_qualify_hook"] = dict(overlay_sha256=get_sha(path), target=target)
        server.write_text(sh)
        base.write(profile_path, profile)
        return new


async def condition(predicate, timeout=20):
    end = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > end:
            raise TimeoutError("mirror qualification state was not observed")
        await asyncio.sleep(.01)


async def replay(out, port, rows):
    timeline = weka.Timeline(out)

    async def send(key):
        row = rows[key]
        return await weka.send(out, port, row, base.canonical(row["payload"]), timeline)

    async def evict(phase, actual):
        temp = out / "mirror-control.next"
        temp.write_text(json.dumps([phase, actual]))
        temp.replace(out / "mirror-control")
        await condition((out / f"mirror-{phase}-complete").exists)

    try:
        for key in ("middle", "donor"):
            a = await asyncio.wait_for(send(key), 165)
            base.quiescence(out, a["end_wall_ns"] / 1e9, timeout=65)
        logs = base.tail_lines(out / "host-compression.jsonl", 16 * 2**20)
        node, = [e["node"] for e in logs if e.get("rid") == rows["donor"]["rid"]
                 and e["event"] == "osdi_finish_checkpoint_backup" and e["protected_tokens"] == 8192]
        await evict("initial", node)
        task_a = asyncio.create_task(send("packed"))
        await condition(lambda: timeline.inflight.get("packed", 0) >= 6)
        pin = os.environ.get("RESIDENT_MIRROR_POLICY") == "pin-if-fits"
        if not pin:
            await evict("revoke", node)
        task_b = asyncio.create_task(send("reuser"))
        a, b = await asyncio.wait_for(asyncio.gather(task_a, task_b), 165)
        base.quiescence(out, max(a["end_wall_ns"], b["end_wall_ns"]) / 1e9, timeout=65)
        trace = [json.loads(line) for line in (out / "residency.jsonl").read_text().splitlines()]
        views = [e for e in trace if e["event"] == "mirror_forward_view"]
        if pin:
            verify_pin(out, rows, a, b, node, trace, views)
            return
        assert [e["live_native_pages"] for e in views] == [16, 0]
        revocation, = [e for e in trace if e["event"] == "mirror_qualify_evict" and e["phase"] == "revoke"]
        assert revocation["active_packed"] and revocation["after"]-revocation["before"] == 4096
        assert views[0]["wall_ns"] < revocation["wall_ns"] < views[1]["wall_ns"]
        reusers = [e for e in trace if e["event"] == "mirror_qualify_reuser" and e["active_packed"]]
        shared = set(revocation["physical_pages"]) & {p for e in reusers for p in e["physical_pages"]}
        assert shared
        fenced = [e for e in trace if e["event"]=="mirror_reclaim_fenced" and e["overlapping_pages"] > 0]
        assert fenced and any(e["wall_ns"] <= revocation["wall_ns"] for e in fenced)
        status = "PASS"
        base.write(out/"mirror-proof.json", dict(status=status, shared_native_pages=sorted(shared),
            packed_client=a, reuser_client=b, native_endpoint=node, trace=trace, correctness_only=True))
    finally:
        timeline.close()


def verify_pin(out, rows, a, b, node, trace, views):
    events = {}
    for e in trace:
        events.setdefault(e["event"], []).append(e)
    assert [e["live_native_pages"] for e in views] == [16]
    assert [e["phase"] for e in events["mirror_qualify_evict"]] == ["initial"]
    grabbed, = events["mirror_pin_held"]
    returned, = events["mirror_pin_released_terminal"]
    captured, = events["mirror_capture"]
    summary, = events["mirror_owner_summary"]
    edge, = captured["edges"]
    assert grabbed["node"] == returned["node"] == edge["node"]
    assert grabbed["native_receipt"] == returned["native_receipt"]
    assert grabbed["native_receipt"]["node"] == edge["node"]
    assert grabbed["pages"] == grabbed["eligible_source_pages"] == len(edge["pages"]) == 16
    assert grabbed["real_evictable_debit"] == 4096
    assert returned["evictable_after"] - returned["evictable_before"] == 4096
    assert returned["node_still_device"]
    assert summary["borrowed_forwards"] > 0 and summary["borrowed_layer_calls"] >= 16
    assert summary["revoked_native_pages"] == 0
    assert a["wire_wall_ns"] <= grabbed["wall_ns"] < views[0]["wall_ns"]
    assert views[0]["wall_ns"] < b["wire_wall_ns"] < returned["wall_ns"] <= a["end_wall_ns"]
    assert a["meta"]["num_retractions"] == b["meta"]["num_retractions"] == 0
    prior = base.tail_lines(out / "host-compression.jsonl", 16 * 2**20)
    admissions = [e for e in prior if e["event"] == "osdi_weka_native_admission" and e.get("rid") == BODY]
    assert any(e["decision"] == "NO_TOKEN" and round(e["time_unix"] * 1e9) < returned["wall_ns"]
               for e in admissions)
    reusers = events["mirror_qualify_reuser"]
    assert all(not e["active_packed"] and returned["wall_ns"] <= e["wall_ns"] for e in reusers)
    frees = [e for e in prior if e["event"] == "hq_allocator_free" and e.get("victim_node") == edge["node"]
             and e["component"] == "full" and e["returned"] == 4096]
    free, = frees
    assert b["wire_wall_ns"] < returned["wall_ns"] <= round(free["time_unix"] * 1e9)
    shared = set(edge["pages"]) & {page for e in reusers for page in e["physical_pages"]}
    assert shared
    base.write(out / "mirror-proof.json", dict(status="PASS", mirror_policy="pin-if-fits",
        same_fixture={k: r["payload_sha256"] for k, r in rows.items()}, shared_native_pages=sorted(shared),
        terminal_pin_native_free=free, reuser_admissions=admissions,
        packed_client=a, reuser_client=b, native_endpoint=node, trace=trace, correctness_only=True))


def main():
    name = sys.argv[1]
    assert re.fullmatch(r"grid-mirror-qual-[a-z0-9-]+", name)
    assert os.environ["RESIDENT_MIRROR_MODE"] == "original-bf16"
    wire, _ = weka.load_wire("631738ac")
    source = wire["rows"]
    donor = source["donor"]
    rows = {
        "middle": make_row(donor, "middle", "mirror-middle", 4097, 8),
        "donor": make_row(donor, "donor", "mirror-donor", 8193, 8),
        "packed": make_row(donor, "packed", PACKED, 8226, 192),
        "reuser": make_row(source["child-356-13"], "reuser", BODY, 9000, 8),
    }
    for key, item in rows.items():
        item["payload"]["cache_salt"] = "mirror-checkpoint" if key != "reuser" else "mirror-reuser"
        item["payload_sha256"] = base.sha(base.canonical(item["payload"]))
    weka.RIDS = tuple(x["rid"] for x in rows.values())
    weka.replay = replay
    weka.PORT = PORT
    # 13,824 native-equivalent minus the same 3,840-token arena as graph r7.
    arm = Qualification("keep", 8192, PACKED, total_tokens=13824, force=True)
    arm.install(name)
    m = json.loads((base.SOURCE / "manifest.json").read_bytes())
    m["gpu_uuid"] = GPU
    cfg = m["config"]
    cfg.update(gpu_index=1, numa_node=1, server_cpus="40-63,104-111", client_cpus="36-39",
               ssd_root="/dev/shm", ssd_cap_gib=8, ssd_high_gib=7, ssd_low_gib=6)
    import runtime
    runtime.SSD_ROOT = "/dev/shm"
    out = HERE / name
    if "--prepare-only" in sys.argv:
        relocated = arm.prepare(out, m, True, PORT)
        arm.mounts(m, out, relocated, out / "preflight-ssd-unused")
        print("MIRROR OVERLAYS PASS", out)
        return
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
