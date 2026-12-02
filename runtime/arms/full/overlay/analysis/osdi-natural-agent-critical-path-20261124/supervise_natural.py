"""Own the one H200 replay and retain status until strict acceptance finishes."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    args = parser.parse_args()
    name = args.name
    run = HERE / name
    log = HERE / (name + ".log")
    audit = HERE / (name + "-audit.json")
    command = [
        "numactl", "--all", "--physcpubind=32-35", "--membind=0", sys.executable, "-Bu",
        str(HERE / "run_natural.py"), name,
    ]
    audit_command = [sys.executable, "-B", str(HERE / "audit_natural.py"), str(run), "--out", str(audit)]
    with ((HERE / (name + "-monitor.jsonl")).open("x") as monitor,
          log.open("x") as runner_log):
        def emit(event, **fields):
            print(json.dumps(dict(event=event, wall_ns=time.time_ns(), **fields)),
                  file=monitor, flush=True)

        if run.exists():
            raise FileExistsError(run)
        launcher = subprocess.Popen(command, stdout=runner_log, stderr=subprocess.STDOUT, cwd=HERE)
        emit("started", owner_pid=os.getpid(), launcher=launcher.pid, command=command,
             cwd=str(HERE), run=str(run), log=str(log), audit_command=audit_command)
        while True:
            try:
                code = launcher.wait(timeout=60)
            except subprocess.TimeoutExpired:
                samples = subprocess.run(
                    ["nvidia-smi", "-i", "0", "--query-gpu=memory.used,utilization.gpu",
                     "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10,
                )
                emit("progress", launcher=launcher.pid,
                     ready=(run / "ready.json").is_file(),
                     successful_target_receipts=sum(
                         path.name != "task_results.json" for path in (run / "sessions").glob("*.json")
                     ), gpu0=samples.stdout.strip() or None)
                continue
            emit("launcher_exit", code=code, drained=(run / "arm-drained").is_file())
            break
        if code != 0 or not (run / "arm-drained").is_file():
            return code or 1
        with (HERE / (name + "-audit.log")).open("x") as audit_log:
            code = subprocess.run(audit_command, stdout=audit_log, stderr=subprocess.STDOUT, cwd=HERE).returncode
        emit("audit_exit", code=code, audit=str(audit), exists=audit.is_file())
        return code


if __name__ == "__main__":
    raise SystemExit(main())
