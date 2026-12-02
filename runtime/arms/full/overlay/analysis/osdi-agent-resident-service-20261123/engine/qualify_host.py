"""Short real-Host qualification with explicit native eviction, never timing evidence."""
from contextlib import ExitStack
import asyncio
import fcntl
import json
import os
import re
import signal
import sys
import time
from types import SimpleNamespace

from run_host_arm import Arm, HERE, ROOT, weka, base, get_sha

PORT = int(os.environ.get("RESIDENT_QUAL_PORT", "30764"))
GPU = "GPU-a382d5a8-c844-171f-bf8d-726156d6661a"
DONOR = "resident-host-donor"
ADOPT = "resident-host-adopt"


class QualArm(Arm):
    def prepare(self, out, manifest, direct, port):
        new = super().prepare(out, manifest, direct, port)
        server = out / "server.sh"
        text = server.read_text()
        assert "--hicache-storage-backend dynamic" in text
        for mark, amount in (("CAP", 8), ("HIGH", 7), ("LOW", 6)):
            text, count = re.subn(rf"^export OSDI_SSD_{mark}_GIB=[0-9]+$",
                                  f"export OSDI_SSD_{mark}_GIB={amount}", text, flags=re.MULTILINE)
            assert count == 1
        text = text.replace("REV15_COMPUTE_CPUS=0-7,64-71", "REV15_COMPUTE_CPUS=40-47,104-111")
        text = text.replace("REV15_CODEC_CPUS=8-31", "REV15_CODEC_CPUS=48-63")
        text = text.replace("REV15_CPU_TOTAL_THREADS=24", "REV15_CPU_TOTAL_THREADS=16")
        assert "REV15_COMPUTE_CPUS=40-47,104-111" in text and "REV15_CODEC_CPUS=48-63" in text
        _, mount = self.mappings["scheduler"]
        scheduler = mount.rsplit(":", 2)[0]
        from pathlib import Path
        source = Path(scheduler)
        before = get_sha(source)
        anchor = "        self.process_pending_chunked_abort()\n"
        actual = source.read_text()
        assert actual.count(anchor) == 1
        actual = actual.replace(anchor,
            "        from forced_host_evict import maybe_evict\n"
            "        maybe_evict(self, running_batch)\n" + anchor)
        compile(actual, str(source), "exec")
        source.write_text(actual)
        after = get_sha(source)
        text = text.replace(before, after)
        server.write_text(text)
        profile_path = out / "resident-profile.json"
        profile = json.loads(profile_path.read_bytes())
        profile["source_sha256"]["scheduler"]["overlay_sha256"] = after
        profile.update(forced_evict=True, storage_tmpfs=True, performance_evidence=False)
        base.write(profile_path, profile)
        return new


def make_row(source, key, rid, size, outputs):
    ids = source["payload"]["input_ids"][:size]
    assert len(ids) == size
    p = dict(input_ids=ids, rid=rid, stream=True,
             sampling_params=dict(temperature=0, max_new_tokens=outputs, ignore_eos=True))
    return dict(key=key, rid=rid, root="host-qualification", turn=key,
                input_tokens=len(ids), output=outputs,
                input_ids_sha256=base.token_sha(ids), payload_sha256=base.sha(base.canonical(p)), payload=p)


async def replay(out, port, rows):
    timeline = weka.Timeline(out)
    try:
        donor = rows["donor"]
        receipt = await asyncio.wait_for(
            weka.send(out, port, donor, base.canonical(donor["payload"]), timeline), 145,
        )
        base.quiescence(out, receipt["end_wall_ns"] / 1e9, timeout=65)
        (out / "evict-request").touch(exist_ok=False)
        deadline = time.monotonic() + 12
        while not (out / "evict-complete").exists():
            assert time.monotonic() < deadline, "true allocator eviction did not complete"
            await asyncio.sleep(.02)
        adopt = rows["revisit"]
        await asyncio.wait_for(weka.send(out, port, adopt, base.canonical(adopt["payload"]), timeline), 145)
        trace = [json.loads(line) for line in (out / "residency.jsonl").read_text().splitlines()]
        required = {"qualification_forced_evict", "host_packed_authenticated", "host_packed_bound",
                    "host_packed_decode", "host_packed_suffix_unpublished", "host_packed_released"}
        events = {x["event"] for x in trace}
        assert required <= events, events
        stage, = [x for x in trace if x["event"] == "host_packed_staged"]
        assert stage["prior_device_tokens"] == 0 and stage["endpoint_tokens"] >= 4096
        out_record = dict(status="PASS", no_serving_performance_claim=True, native_host_adopted=True,
                          trace=trace, prior_device_tokens=stage["prior_device_tokens"])
        base.write(out / "qual-proof.json", out_record)
    finally:
        timeline.close()


def main():
    name = sys.argv[1]
    assert re.fullmatch(r"grid-host-qual-[a-z0-9-]+", name)
    wire, _ = weka.load_wire("631738ac")
    rows = {
        "donor": make_row(wire["rows"]["donor"], "donor", DONOR, 4097, 8),
        "revisit": make_row(wire["rows"]["donor"], "revisit", ADOPT, 4130, 8),
    }
    weka.RIDS = (DONOR, ADOPT)
    weka.replay = replay
    weka.PORT = PORT
    arm = QualArm("keep", 8192, ADOPT, total_tokens=16384, force=True)
    arm.install(name)
    m = json.loads((base.SOURCE / "manifest.json").read_bytes())
    cfg = m["config"]
    m["gpu_uuid"] = GPU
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
