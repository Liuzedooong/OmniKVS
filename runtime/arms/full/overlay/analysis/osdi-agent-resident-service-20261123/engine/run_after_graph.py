"""Start one frozen Weka arm once a matching mixed-mirror canary has drained."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent


def accepted(arm):
    if not (arm / "arm-drained").exists():
        return False
    receipt = json.loads((arm / "graph-qual-proof.json").read_bytes())
    if (receipt["status"] != "PASS" or not receipt["output_ids_match"]
            or receipt["endpoint_tokens"] != 8192):
        return False
    ev = [e for e in receipt["trace"] if e["event"] == "host_packed_authenticated"]
    if len(ev) != 1 or (ev[0]["original_device_tokens"],ev[0]["original_host_tokens"]) != (4096,4096):
        return False
    builds = json.loads((arm / "resident-profile.json").read_bytes())["source_sha256"]
    names = ("candidate_source", "host_execution", "resident", "resident_fa3", "graph_resident")
    return all(sha256((HERE / (n + ".py")).read_bytes()).hexdigest() == builds[n]["overlay_sha256"] for n in names)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("policy", choices=("keep", "promote"))
    args = parser.parse_args()
    assert not (HERE / args.name).exists()
    until = time.monotonic()+1800
    while time.monotonic() < until:
        for path in sorted(HERE.glob("grid-host-graph-*/graph-qual-proof.json")):
            if accepted(path.parent):
                command = [sys.executable, "-Bu", str(HERE / "run_graph_arm.py"), "631738ac",
                           args.name, args.policy, "--max-prefix-tokens", "172032", "--controlled"]
                print(json.dumps(dict(pid=os.getpid(),receipt=str(path),command=command)), flush=True)
                os.execv(command[0],command)
        time.sleep(5)
    raise TimeoutError("no drained source-matched mixed Host qualification")


if __name__ == "__main__":
    main()
