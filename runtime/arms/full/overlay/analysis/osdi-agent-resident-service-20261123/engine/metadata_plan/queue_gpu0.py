"""Run the four isolated metadata qualifications after the strict Weka sequence."""
import argparse
from contextlib import ExitStack
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from gpu0_fallback import CLIENT_CPUS, GPU0, SERVER_CPUS

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent
WEKA = ENGINE.parent / "weka"
ROOT = ENGINE.parents[2]
OUT = HERE / "gpu0-runs"
UPSTREAM_OWNER = 3686270
UPSTREAM = ("grid-631-mirror-rev-v1", "grid-631-mirror-pin-v1", "grid-c95-promote-v1")
ARMS = (("original", "off"), ("plan", "off"), ("original", "partial"), ("plan", "partial"))
LOCKS = (ROOT / "bench/io.lock", ROOT / "rev12/gpu0.lock")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def doc(path):
    return json.loads(path.read_bytes())


def save(path, result):
    with path.open("x") as sink:
        json.dump(result, sink, indent=2)
        sink.write("\n")


def emit(state, **fields):
    print(json.dumps(dict(state=state, time_unix=time.time(), **fields)), flush=True)


def process_instance(pid):
    try:
        parts = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return None
    return None if parts[0] == "Z" else parts[19]


def run_name(variant, mirror, suffix):
    return f"grid-mirror-qual-meta-g0-{variant}-{mirror}-{suffix}"


def check_idle():
    from types import SimpleNamespace
    from run_qualification import previous

    with ExitStack() as scope:
        for path in LOCKS:
            handle = scope.enter_context(path.open("r+"))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = SimpleNamespace(server_cpus=SERVER_CPUS, client_cpus=CLIENT_CPUS)
        for handle in previous.base.lock_cpu_resources(config, ROOT):
            scope.enter_context(handle)
        uuid, memory, util, active = gpu_snapshot()
        require(uuid == GPU0 and not active, "GPU0 is not available to the isolated queue")
        return dict(gpu_uuid=uuid, memory=memory, utilization=util)


def gpu_snapshot():
    smi = ["nvidia-smi", "-i", "0"]
    uuid, memory, util = subprocess.check_output(
        smi + ["--query-gpu=uuid,memory.used,utilization.gpu", "--format=csv,noheader"], text=True
    ).strip().split(", ")
    active = subprocess.check_output(
        smi + ["--query-compute-apps=pid,process_name", "--format=csv,noheader"], text=True
    ).splitlines()
    return uuid, memory, util, active


def wait_for_upstream():
    start = process_instance(UPSTREAM_OWNER)
    if start is not None:
        argv = Path(f"/proc/{UPSTREAM_OWNER}/cmdline").read_bytes().split(b"\0")
        require(any(Path(os.fsdecode(arg)).name == "after_mirrors_c953.py" for arg in argv),
                "unexpected C953 owner command")
    owner_log = ENGINE / "grid-c95-promote-v1-owner.log"
    previous_status = None
    while True:
        events = [json.loads(line) for line in owner_log.read_bytes().splitlines(keepends=True)
                  if line.startswith(b'{"time_unix"') and line.endswith(b"\n")]
        drained = tuple((ENGINE / name / "arm-drained").is_file() for name in UPSTREAM)
        state = (drained, events[-1]["state"] if events else None)
        if state != previous_status:
            emit("waiting_for_upstream", owner=UPSTREAM_OWNER, drained=dict(zip(UPSTREAM, drained)),
                 observed_owner_state=state[1])
            previous_status = state
        failure = next((e for e in reversed(events) if e["state"] == "failed_closed"), None)
        require(failure is None, "upstream owner failed closed: " + str(failure))
        if start is None or process_instance(UPSTREAM_OWNER) != start:
            break
        time.sleep(15)
    require(all(drained) and events and events[-1]["state"] == "c953_complete",
            "upstream owner ended without all three strict service drains")
    mirror = WEKA / "631-mirror-comparison.json"
    comparison = doc(mirror)
    require(comparison["gpu_uuid"] == GPU0 and len(comparison["controls"]) == 2,
            "missing accepted 631 mirror comparison")
    proofs = {mirror.name: sha256(mirror.read_bytes()).hexdigest()}
    for name, output_total, size in zip(UPSTREAM, (27260, 27260, 43789), (10, 10, 12)):
        path = WEKA / (f"paired-{name}.json" if "631" in name else "paired-c953-promote-v1.json")
        pair = doc(path)
        a, b = pair["arms"]
        require(pair["status"] == "COMPLETE_PAIRED_SERVICE" and pair["gpu_uuid"] == GPU0
                and pair["both_successful_and_output_lengths_exact"]
                and Path(pair["pair_order"][1]).name == name and b["output_total"] == output_total
                and all(len(arm["all_request_metrics"]) == size and
                        all(row["positive_cuda_steps"] > 0 and row["inclusive_prefill_batch_gpu_ms"] > 0
                            for row in arm["all_request_metrics"].values()) for arm in (a,b)),
                "strict upstream pair drift: " + name)
        proofs[path.name] = sha256(path.read_bytes()).hexdigest()
    return proofs


def last_line(path):
    if not path.is_file():
        return None
    with path.open("rb") as file:
        file.seek(max(0, path.stat().st_size - 16384))
        lines = file.read().splitlines()
    return lines[-1].decode("utf-8", "replace") if lines else None


def monitor(pid, run, log):
    start = process_instance(pid)
    while start is not None and process_instance(pid) == start:
        try:
            uuid, memory, util, active = gpu_snapshot()
            emit("progress", gpu_uuid=uuid, memory=memory, utilization=util, computes=active,
                 timeline=last_line(run / "client-timeline.jsonl"), launch_log=last_line(log))
        except (OSError, subprocess.SubprocessError) as exc:
            emit("monitor_error", error=str(exc))
        time.sleep(20)
    emit("monitor_end", drained=(run / "arm-drained").is_file(), launch_log=last_line(log))


def verify_arm(run, variant):
    from compare import read
    from audit_service import indexes

    sys.path.insert(0, str(WEKA))
    import audit_weka as weka_audit

    _, proof, fixture, outputs = read(run, "frozen-original" if variant == "original" else "forward-plan")
    trace = weka_audit.p.Trace(run)
    ready = trace.doc("ready.json")
    require(ready["gpu_uuid"] == GPU0 and ready["admission"]["gpu_timing"] == "1" and ready["budget"]["budget_pass"],
            "qualification lacks owned GPU0 or positive timing controls")
    native, cuda, _, _, _, _ = indexes(trace, ready["wave"]["pid"])
    prefill = {}
    for key, row in fixture["rows"].items():
        rid = row["rid"]
        steps = native[rid]
        kernels = sorted(cuda[rid], key=lambda e: e["launch_ns"])
        require(steps and len(steps) == len(kernels) and steps[-1][1]["extend_end"] >= row["input_tokens"],
                "qualification prefill missing native or CUDA steps: " + key)
        for kernel, (batch, step) in zip(kernels, steps):
            require(kernel["rids"] == [r["rid"] for r in batch["requests"]]
                    and kernel["extend_tokens"] == sum(r["extend_tokens"] for r in batch["requests"])
                    and kernel["end_ns"] > kernel["start_ns"] and step["extend_tokens"] > 0,
                    "qualification prefill GPU step is unbound: " + key)
        prefill[key] = dict(gpu_steps=len(steps), gpu_ms=sum(k["end_ns"]-k["start_ns"] for k in kernels)/1e6)
    return dict(status="STRICT_QUALIFICATION_PASS", prefill=prefill, output_hashes=outputs,
                packed_decode_forwards=len(proof["timing"]["rows"]), reused_native_pages=proof["reused_native_pages"])


def queue(directory, suffix, resume_original_off):
    from compare import compare

    previous = {}
    if resume_original_off is not None:
        original = OUT / "grid-mirror-qual-meta-g0-original-off-seq-v2"
        strict = resume_original_off / (original.name + "-strict.json")
        require((original / "arm-drained").is_file() and doc(strict)["status"] == "STRICT_QUALIFICATION_PASS"
                and doc(original / "metadata-proof.json")["mode"] == "off", "prior original off is incomplete")
        previous["off"] = original
    plans = []
    launcher = "import sys,gpu0_fallback as g; g.PORT=int(sys.argv.pop(1)); g.main()"
    for index, (variant, mirror) in enumerate(ARMS):
        if resume_original_off is not None and (variant, mirror) == ("original", "off"):
            continue
        name = run_name(variant, mirror, suffix)
        require(not (OUT / name).exists(), "qualification run directory already exists: " + name)
        command = ["numactl", "--all", f"--physcpubind={CLIENT_CPUS}", "--membind=0",
                   sys.executable, "-Bu", "-c", launcher, str(30780+index), variant, mirror, name]
        plans.append((variant,mirror,name,command))
    save(directory / "queue-plan.json", dict(owner_pid=os.getpid(), upstream_owner=UPSTREAM_OWNER,
         upstream=list(UPSTREAM), ordered_commands=[cmd for _,_,_,cmd in plans],
         accepted_original_off=None if resume_original_off is None else dict(run=str(original),
            receipt=str(strict), sha256=sha256(strict.read_bytes()).hexdigest())))
    proofs = wait_for_upstream()
    emit("upstream_accepted", proof_sha256=proofs, **check_idle())
    finished = {}
    for variant, mirror, name, command in plans:
        run = OUT / name
        logfile = directory / (name + ".log")
        check_idle()
        start = time.monotonic()
        with logfile.open("x") as log:
            job = subprocess.Popen(command, cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
            save(directory / (name + "-launch.json"), dict(pid=job.pid, output=str(run), command=command, log=str(logfile)))
            emit("arm_started", run=name, pid=job.pid, log=str(logfile))
            with (directory / (name + "-monitor.jsonl")).open("x") as sidecar_log:
                subprocess.Popen([sys.executable,"-Bu",str(__file__),"monitor",str(job.pid),str(run),str(logfile)],
                                 stdout=sidecar_log,stderr=subprocess.STDOUT)
            code = job.wait()
        require(code == 0 and (run/"arm-drained").is_file(), f"{name} failed ({code}), see {logfile}")
        proof = verify_arm(run, variant)
        proof["wall_seconds_with_startup_and_drain"] = time.monotonic()-start
        save(directory / (name + "-strict.json"), proof)
        emit("arm_accepted", run=name, duration_s=proof["wall_seconds_with_startup_and_drain"])
        if variant == "plan":
            result = compare(previous.get(mirror, OUT / run_name("original",mirror,suffix)), run)
            save(directory / (mirror + "-comparison.json"), result)
            finished[mirror] = result["status"]
            emit("pair_accepted", mirror=mirror, status=result["status"])
    finish = check_idle()
    save(directory / "terminal.json", dict(status="ALL_METADATA_ARMS_ACCEPTED", pairs=finished, gpu=finish))
    emit("queue_complete", pairs=finished, **finish)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    launch = commands.add_parser("queue")
    launch.add_argument("directory", type=Path)
    launch.add_argument("suffix")
    launch.add_argument("--resume-original-off", type=Path)
    watch = commands.add_parser("monitor")
    watch.add_argument("pid", type=int)
    watch.add_argument("run", type=Path)
    watch.add_argument("log", type=Path)
    args = p.parse_args()
    if args.action == "monitor":
        monitor(args.pid, args.run, args.log)
        return
    try:
        queue(args.directory.resolve(), args.suffix, args.resume_original_off)
    except Exception as exc:
        terminal = args.directory / "terminal.json"
        if not terminal.exists():
            save(terminal, dict(status="FAILED_CLOSED", error=str(exc)))
        emit("failed_closed", error=str(exc))
        raise


if __name__ == "__main__":
    main()
