"""Prepare or run an isolated GPU0/NUMA0 copy of the short metadata qualification."""
import argparse
from contextlib import ExitStack
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import signal
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
GPU0 = "GPU-bd0a48db-9ea8-c097-7325-81b8d8f048c3"
PORT = 30780
COMPUTE_CPUS = "0-7,64-71"
CODEC_CPUS = "8-23"
CLIENT_CPUS = "28-31"
SERVER_CPUS = "0-23,64-71"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("original", "plan"))
    parser.add_argument("mirror", choices=("off", "partial"))
    parser.add_argument("name")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"grid-mirror-qual-meta-g0-[a-z0-9-]+", args.name):
        parser.error("use a fresh grid-mirror-qual-meta-g0-* run name")

    from run_qualification import configure, fixture_receipt, previous, replay
    from patch_engine import replace
    import runtime

    base, weka = previous.base, previous.weka
    root = previous.ROOT
    locks = (root / "bench/io.lock", root / "rev12/gpu0.lock")
    out = HERE / "gpu0-runs" / args.name
    base.require(not out.exists(), "GPU0 fallback needs a fresh run directory")

    manifest = json.loads((base.SOURCE / "manifest.json").read_bytes())
    config = manifest["config"]
    base.require(manifest["gpu_uuid"] == GPU0 and config["gpu_index"] == config["numa_node"] == 0,
                 "frozen GPU0 and NUMA0 identity drifted")
    config.update(server_cpus=SERVER_CPUS, client_cpus=CLIENT_CPUS,
                  ssd_root="/dev/shm", ssd_cap_gib=8, ssd_high_gib=7, ssd_low_gib=6)
    runtime.SSD_ROOT = "/dev/shm"
    os.environ["RESIDENT_MIRROR_MODE"] = "original-bf16"
    os.environ["RESIDENT_MIRROR_POLICY"] = "revocable"

    receipt = fixture_receipt()
    frozen, _ = weka.load_wire("631738ac")
    rows = {}
    for key, row in receipt["rows"].items():
        req = previous.make_row(frozen["rows"][row["source"]], key, row["rid"],
                                row["input_tokens"], row["output_tokens"])
        req["payload"]["cache_salt"] = "mirror-reuser" if key == "reuser" else "mirror-checkpoint"
        digest = base.sha(base.canonical(req["payload"]))
        base.require(digest == row["payload_sha256"], "GPU0 fallback fixture drifted")
        req["payload_sha256"] = digest
        rows[key] = req

    async def play(run, port, requests):
        await replay(run, port, requests, args.mirror)

    class GPU0Qualification(configure(args)):
        def prepare(self, run, workload, direct, port):
            relocated = super().prepare(run, workload, direct, port)
            server = run / "server.sh"
            text = replace(server.read_text(), "REV15_COMPUTE_CPUS=40-47,104-111",
                           f"REV15_COMPUTE_CPUS={COMPUTE_CPUS}")
            text = replace(text, "REV15_CODEC_CPUS=48-63", f"REV15_CODEC_CPUS={CODEC_CPUS}")
            server.write_text(text)
            base.write(run / "fallback-resources.json", {
                "prepare_only": args.prepare_only, "gpu_index": 0, "gpu_uuid": GPU0,
                "numa_node": 0, "port": port, "locks": [str(path) for path in locks],
                "server_cpus": SERVER_CPUS, "compute_cpus": COMPUTE_CPUS, "codec_cpus": CODEC_CPUS,
                "client_cpus": CLIENT_CPUS, "storage_root": config["ssd_root"],
                "image": workload["image"], "variant": args.variant, "mirror": args.mirror,
                "server_sha256": sha256(server.read_bytes()).hexdigest(),
                "fixture_sha256": sha256((run / "metadata-fixture.json").read_bytes()).hexdigest(),
            })
            return relocated

    weka.RIDS = tuple(row["rid"] for row in rows.values())
    weka.replay = play
    weka.PORT = PORT
    arm = GPU0Qualification("keep", 8192, previous.PACKED, total_tokens=13824, force=True)
    arm.install(args.name)
    out.parent.mkdir(exist_ok=True)
    if args.prepare_only:
        relocated = arm.prepare(out, manifest, True, PORT)
        arm.mounts(manifest, out, relocated, out / "mount-preview")
        print("GPU0 FALLBACK CPU PREPARE PASS", out, flush=True)
        return

    base.require(os.sched_getaffinity(0) == base.cpu_set(CLIENT_CPUS),
                 "start live GPU0 fallback with numactl --physcpubind=28-31 --membind=0")
    signal.signal(signal.SIGTERM, base.interrupted)
    with ExitStack() as scope:
        for path in locks:
            handle = scope.enter_context(path.open("r+"))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for lock in base.lock_cpu_resources(SimpleNamespace(**config), root):
            scope.enter_context(lock)
        base.inspect_gpu(manifest, PORT)
        base.write(out.parent / (args.name + "-pid.json"),
                   dict(pid=os.getpid(), gpu=GPU0, port=PORT, output=str(out)))
        base.serve(out, manifest, rows, True, PORT)
        (out / "arm-drained").touch(exist_ok=False)


if __name__ == "__main__":
    main()
