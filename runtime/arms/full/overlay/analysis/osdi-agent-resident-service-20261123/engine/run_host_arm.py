"""Apply private resident Host execution to a fresh frozen strong Weka arm."""
from contextlib import ExitStack
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re
import signal
import subprocess
import sys
from types import SimpleNamespace

import patch_engine
import patch_host

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PACKAGE = "/work/env/sglang/lib/python3.12/site-packages/sglang/srt"
TOKENS = 393216
PAGE = 256
RAW_PAGE = 16 * 2 * 256 * 4 * 256 * 2
HQ_FRAME = 2166784
COPY_WORK = 64 * 1024**2
PATHS = {
    "scheduler": "/managers/scheduler.py",
    "cache": "/mem_cache/unified_radix_cache.py",
    "schedule_policy": "/managers/schedule_policy.py",
    "schedule_batch": "/managers/schedule_batch.py",
    "triton_backend": "/layers/attention/triton_backend.py",
    "flashattention_backend": "/layers/attention/flashattention_backend.py",
    "base_prefix_cache": "/mem_cache/base_prefix_cache.py",
}
sys.path.insert(0, str(HERE.parent / "weka"))
import run_weka as weka
import run_controlled

base = weka.base


def get_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Arm:
    def __init__(self, policy, max_prefix, target="", *, total_tokens=TOKENS, force=False):
        assert policy in {"native", "keep", "promote"}
        assert max_prefix > 0 and max_prefix % PAGE == 0
        self.policy = policy
        self.max_prefix = max_prefix
        self.target = target
        self.total_tokens = total_tokens
        self.force = force
        pages = max_prefix // PAGE
        requested = 2 * pages * HQ_FRAME + (pages + 2) * (RAW_PAGE // 16) + COPY_WORK
        self.reserved_pages = 0 if policy == "native" else (requested + RAW_PAGE - 1) // RAW_PAGE
        self.mappings = {}

    def install(self, name):
        weka.install(name)
        self.orig_prepare, self.orig_mount = base.prepare, base.mount_args
        base.prepare = self.prepare
        base.mount_args = self.mounts

    def prepare(self, out, manifest, direct, port):
        new = self.orig_prepare(out, manifest, direct, port)
        server = out / "server.sh"
        shell = server.read_text()
        native_cap = self.total_tokens - self.reserved_pages * PAGE
        assert native_cap > PAGE
        shell = patch_engine.replace(shell, f"--max-total-tokens {TOKENS} ",
                                     f"--max-total-tokens {native_cap} ")
        shell = patch_engine.replace(shell, "--attention-backend triton ",
            "--disable-overlap-schedule --cuda-graph-backend-decode disabled "
            "--cuda-graph-backend-prefill disabled --attention-backend triton ")
        source = {}
        if self.policy != "native":
            stock_mount = self.orig_mount(manifest, out, new, out / "preflight-ssd-unused")
            private = out / "launch-sources/resident"
            private.mkdir()
            for name, relative in PATHS.items():
                destination = PACKAGE + relative
                candidates = [arg for arg in stock_mount if arg.endswith(destination + ":ro")]
                assert len(candidates) <= 1, (name, candidates)
                if candidates:
                    dash = candidates[0]
                    upstream = Path(dash.rsplit(":", 2)[0])
                else:
                    dash = None
                    upstream = ROOT / destination.removeprefix("/work/")
                patched = private / Path(relative).name
                if name in patch_host.TRANSFORMS:
                    patch_host.build(name, upstream, patched)
                elif name == "flashattention_backend":
                    subprocess.run((sys.executable, "-B", str(HERE / "patch_fa3.py"),
                                    str(upstream), str(patched)), check=True)
                else:
                    patch_engine.build(name, upstream, patched)
                old_h, new_h = get_sha(upstream), get_sha(patched)
                if candidates:
                    assert old_h in shell, (name, old_h)
                    shell = shell.replace(old_h, new_h)
                source[name] = {"source": str(upstream), "prior_sha256": old_h,
                                "overlay_sha256": new_h, "target": destination}
                self.mappings[name] = (dash, f"{patched}:{destination}:ro")
            env = {
                "RESIDENT_HOST": "1",
                "RESIDENT_RUN": new,
                "RESIDENT_POLICY": self.policy,
                "RESIDENT_DECODE": "materialized",
                "RESIDENT_HOST_MAX_PREFIX_TOKENS": str(self.max_prefix),
                "RESIDENT_HOST_RESERVED_PAGES": str(self.reserved_pages),
                "RESIDENT_HOST_COPY_RESERVATION_BYTES": str(COPY_WORK),
                "RESIDENT_HOST_TARGET_RID": self.target,
                "RESIDENT_HOST_QUALIFY_FORCE": "1" if self.force else "0",
            }
            shell = shell.replace("export PYTHONPATH=",
                "export PYTHONPATH=/work/" + str(HERE.relative_to(ROOT)) + ":"
                + "/work/analysis/osdi-hq-direct-consume-20261123:", 1)
            assert re.fullmatch(r"[a-zA-Z0-9_./:-]*", self.target)
            sig, script = shell.split("\n", 1)
            shell = sig + "\n" + "".join(f"export {key}={value}\n" for key, value in env.items()) + script
        server.write_text(shell)
        base.write(out / "resident-profile.json", {
            "mode": self.policy, "native_cap_tokens": native_cap, "total_cap_equivalent_tokens": self.total_tokens,
            "charged_full_pages": self.reserved_pages,
            "workspace_and_frame_reserve_bytes": self.reserved_pages * RAW_PAGE,
            "max_prefix_tokens": self.max_prefix, "fixed_copy_reserve_bytes": COPY_WORK,
            "source_sha256": source, "target_rid": self.target, "decode_consumer": "materialized",
            "worker_execution": "eager-no-overlap",
        })
        return new

    def mounts(self, manifest, out, new, ssd):
        args = self.orig_mount(manifest, out, new, ssd)
        for original, destination in self.mappings.values():
            if original is None:
                args.extend(("-v", destination))
            else:
                assert args.count(original) == 1
                args[args.index(original)] = destination
        return args


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case", choices=weka.WIRE_ROOTS)
    ap.add_argument("run_name")
    ap.add_argument("policy", choices=("keep", "promote", "native"))
    ap.add_argument("--max-prefix-tokens", type=int, required=True)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--controlled", action="store_true")
    args = ap.parse_args()
    assert re.fullmatch(r"grid-[a-z0-9-]+", args.run_name)
    if args.controlled:
        weka.replay = run_controlled.replay_for_case(args.case)
    wire, provenance = weka.load_wire(args.case)
    rows = wire["rows"]
    weka.RIDS = tuple(row["rid"] for row in rows.values())
    arm = Arm(args.policy, args.max_prefix_tokens)
    arm.install(args.run_name)
    m = json.loads((base.SOURCE / "manifest.json").read_bytes())
    out = HERE / args.run_name
    if args.prepare_only:
        new = arm.prepare(out, m, True, weka.PORT)
        arm.mounts(m, out, new, out / "preflight-ssd-unused")
        print("SOURCE AND ARITHMETIC PASS", out, flush=True)
        return
    signal.signal(signal.SIGTERM, base.interrupted)
    config = m["config"]
    assert config["gpu_index"] == 0 and config["hbm_tokens"] == TOKENS
    with ExitStack() as scope:
        for path in (ROOT / "bench/io.lock", ROOT / "rev12/gpu0.lock"):
            lock = scope.enter_context(path.open("a+"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for lock in base.lock_cpu_resources(SimpleNamespace(**config), ROOT):
            scope.enter_context(lock)
        base.inspect_gpu(m, weka.PORT)
        base.serve(out, m, rows, True, weka.PORT)
        (out / "arm-drained").touch(exist_ok=False)


if __name__ == "__main__":
    main()
