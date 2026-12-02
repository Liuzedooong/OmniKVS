"""Isolated real two-request HTTP replay to qualify native page ownership."""
import asyncio
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SITE = json.loads((ROOT / "bench/site.json").read_bytes())
GPU = "GPU-a382d5a8-c844-171f-bf8d-726156d6661a"
PORT = 30763
PYTHON = "/work/env/sglang/bin/python"
PACKAGE = "env/sglang/lib/python3.12/site-packages/sglang/srt"
MODULES = {
    "scheduler": "/managers/scheduler.py",
    "base_prefix_cache": "/mem_cache/base_prefix_cache.py",
    "triton_backend": "/layers/attention/triton_backend.py",
    "flashattention_backend": "/layers/attention/flashattention_backend.py",
}
sys.path.insert(0, str(ROOT / "analysis/osdi-kv-direct-service-20261122"))
import serve_pair as original
import patch_engine


def cmd(*args):
    return subprocess.check_output(args, text=True, timeout=20).strip()


def record(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def wait(port, container, log):
    deadline = time.monotonic() + 165
    while time.monotonic() < deadline:
        if container.poll() is not None:
            raise RuntimeError(log.read_text(errors="replace")[-3500:])
        try:
            with urlopen(f"http://127.0.0.1:{port}/ready", timeout=4) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(1)
    raise TimeoutError("server did not reach ready")


def stop(*_):
    raise KeyboardInterrupt


def overlays(out):
    args = []
    sources = {}
    for kind, relative in MODULES.items():
        base_path = ROOT / (PACKAGE + relative)
        modified = out / base_path.name
        if kind == "flashattention_backend":
            subprocess.run((sys.executable, "-B", str(HERE / "patch_fa3.py"),
                            str(base_path), str(modified)), check=True, capture_output=True)
        else:
            patch_engine.build(kind, base_path, modified)
        sources[kind] = {"original_sha256": original.digest(base_path) if hasattr(original, "digest")
                         else hashlib.sha256(base_path.read_bytes()).hexdigest(),
                         "patched_sha256": hashlib.sha256(modified.read_bytes()).hexdigest()}
        args.extend(("-v", f"{modified}:/work/{PACKAGE}{relative}:ro"))
    return args, sources


def prepare_input(row, rid, size, output):
    ids = row["payload"]["input_ids"][:size]
    assert len(ids) == size
    payload = {
        "input_ids": ids,
        "rid": rid,
        "stream": True,
        "sampling_params": {"max_new_tokens": output, "temperature": 0.0, "ignore_eos": True},
    }
    inputs = original.token_sha(ids)
    return {
        "input_tokens": len(ids), "input_ids_sha256": inputs,
        "rid": rid, "payload": payload, "payload_sha256": original.sha(original.canonical(payload)),
    }


async def replay(out, rows, mode):
    a_row = prepare_input(rows[original.LONG], "resident-a", 4097, 80)
    b_row = prepare_input(rows[original.PRESSURE[1]], "resident-b", 6145, 24)
    record(out / "inputs.json", {
        "a_source_rid": rows[original.LONG]["rid"], "b_source_rid": rows[original.PRESSURE[1]]["rid"],
        "a_sha": a_row["input_ids_sha256"], "b_sha": b_row["input_ids_sha256"],
        "a_input_tokens": a_row["input_tokens"], "b_input_tokens": b_row["input_tokens"],
        "a_output_tokens": 80, "b_output_tokens": 24,
    })
    first = asyncio.create_task(original.send(out, PORT, "a", a_row))
    try:
        if mode == "native":
            sse = out / "a.sse"
            while not sse.is_file() or sse.stat().st_size < 5:
                assert not first.done(), "native A ended before B was released"
                await asyncio.sleep(.01)
        else:
            while not (out / "demoted").exists():
                assert not first.done(), "candidate A ended before demotion"
                await asyncio.sleep(.01)
        assert not first.done(), "A late completion race"
        second = asyncio.create_task(original.send(out, PORT, "b", b_row))
        try:
            await asyncio.gather(first, second)
        finally:
            if not second.done():
                second.cancel()
    finally:
        if not first.done():
            first.cancel()


def launch(out, rows, mode):
    name = "osdi-private-resident-" + out.name
    work = "/work/" + str(HERE.relative_to(ROOT))
    state = "/work/" + str(out.relative_to(ROOT))
    cap = 10240 if mode == "native" else 8704
    env = {
        "HOME": state, "HF_HOME": "/work/cache/huggingface", "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": ":".join((work, "/work/bench", "/work/rev15/backend-a3/experimental",
            "/work/analysis/osdi-hq-direct-consume-20261123",
            "/work/analysis/osdi-mapped-hq-service-20261123/candidate")),
        "OMP_NUM_THREADS": "8", "OMP_WAIT_POLICY": "PASSIVE",
        "SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK": "0", "SGLANG_DEBUG_MEMORY_POOL": "1",
        "TRITON_CACHE_DIR": state + "/triton", "GPU_TIMING": "1",
        "RESIDENT_RUN": state, "RESIDENT_POLICY": mode,
        "RESIDENT_DECODE": os.environ.get("RESIDENT_DECODE", "materialized"),
    }
    files, sha = overlays(out)
    args = [
        "docker", "run", "--rm", "--name", name, "--network=host", "--ipc=host", "--gpus", "device=1",
        "--ulimit", "memlock=-1:-1", "--cpuset-cpus", "40-55,104-119", "--cpuset-mems", "1",
        "-v", str(ROOT) + ":/work:ro", "-v", str(out) + ":" + state,
        "-v", SITE["model"] + ":/model:ro", *files, "--entrypoint", PYTHON,
    ]
    for key, value in env.items():
        args.extend(("-e", f"{key}={value}"))
    args.extend((SITE["image"], "-u", "-m", "sglang.launch_server",
                 "--model-path", "/model", "--served-model-name", "Qwen/Qwen3.8-27B",
                 "--host", "127.0.0.1", "--port", str(PORT), "--tp-size", "1", "--random-seed", "42",
                 "--mem-fraction-static", "0.80", "--context-length", "8192", "--max-total-tokens", str(cap),
                 "--max-running-requests", "2", "--max-mamba-cache-size", "2",
                 "--chunked-prefill-size", "4096", "--page-size", "256",
                 "--attention-backend", "triton", "--prefill-attention-backend", "fa3",
                 "--cuda-graph-backend-decode", "disabled", "--cuda-graph-backend-prefill", "disabled",
                 "--skip-server-warmup", "--disable-radix-cache", "--disable-overlap-schedule",
                 "--enable-mixed-chunk", "--enable-cache-report"))
    record(out / "launch.json", {
        "pid": os.getpid(), "container": name, "gpu": GPU, "command": args, "policy": mode,
        "native_cap": cap, "reserved_native_token_equivalents": 10240 - cap,
        "decode_consumer": env["RESIDENT_DECODE"],
        "started_utc_ns": time.time_ns(), "sources": sha,
        "feature_sha": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in HERE.glob("*.py")},
    })
    log = out / "server.log"
    with log.open("w") as stream:
        proc = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT)
        try:
            wait(PORT, proc, log)
            print("READY", name, flush=True)
            asyncio.run(asyncio.wait_for(replay(out, rows, mode), 155))
            print("DRAINED", name, flush=True)
        finally:
            subprocess.run(("docker", "stop", "-t", "10", name), capture_output=True, timeout=20)
            proc.wait(timeout=20)


def main():
    signal.signal(signal.SIGTERM, stop)
    run, mode = sys.argv[1:3]
    assert mode in {"native", "keep", "promote"}
    out = HERE / run
    out.mkdir()
    # Correctness-only NUMA1 run, no Host/SSD traffic or bench I/O lock.
    locks = ["rev12/gpu1.lock"] + [f"rev12/cpu-package1-core{idx}.lock" for idx in range(8, 24)]
    with ExitStack() as exits:
        for rel in locks:
            handle = exits.enter_context((ROOT / rel).open("a"))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert cmd("nvidia-smi", "-i", "1", "--query-gpu=uuid", "--format=csv,noheader") == GPU
        assert not cmd("nvidia-smi", "-i", "1", "--query-compute-apps=pid", "--format=csv,noheader")
        assert cmd("docker", "image", "inspect", SITE["image"], "--format", "{{.Id}}") == SITE["image"]
        assert (Path(SITE["model"]) / "config.json").is_file()
        with socket.socket() as check:
            assert check.connect_ex(("127.0.0.1", PORT)) != 0
        manifest = json.loads((original.SOURCE / "manifest.json").read_bytes())
        rows = original.fixture(manifest)
        launch(out, rows, mode)
        subprocess.run((sys.executable, "-B", str(HERE / "verify_engine.py"), str(out)), check=True)
        (out / "gpu-processes-after").write_text(cmd(
            "nvidia-smi", "-i", "1", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv"
        ) + "\n")


if __name__ == "__main__":
    main()
