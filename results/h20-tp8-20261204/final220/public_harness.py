"""External development/calibration entry point using the frozen run.py worker lifecycle.

No audit is invented or borrowed. Wire lanes retain the exact REPLAY_ENV,
compiler census, arrivals, SSE and physical drain produced by run.start().
"""
import argparse
from hashlib import sha256
import importlib
import json
import math
from pathlib import Path
import signal
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def digest(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(8 << 20), b""):
            h.update(data)
    return h.hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def load_runner(source):
    source = Path(source).resolve()
    sys.path.insert(0, str(source))
    runner = importlib.import_module("run")
    if Path(runner.__file__).resolve() != source / "run.py":
        raise ValueError("an already imported run module belongs to a different frozen source")
    return runner


def capture_context(runner, args, profile):
    """Real current host/model/runtime identity, explicitly not a formal GPU preflight."""
    budget = runner.profile_geometry().budget(profile, arm=args.arm)
    info = runner.host_preflight(args, profile, budget)
    info.update(schema="omnikvs_development_host_context_v1", host_checks_complete=True,
                formal_gpu_preflight=False, bundle_source=runner.release_signature(),
                cpu_affinity=runner.host_cpu_ids(), port=args.port,
                prices_sha256=digest(args.prices) if args.prices else None)
    return info


def smoke_info(runner, args, profile, path):
    """Preserve launch_smoke identity checks; omit only its unrelated old audit gate."""
    info = json.loads(Path(path).read_text())
    context_valid = info.get("pass") is True or (
        info.get("schema") == "omnikvs_development_host_context_v1"
        and info.get("host_checks_complete") is True and info.get("formal_gpu_preflight") is False)
    runner.require(context_valid and info["profile"] == profile
                   and info["model"]["model_path"] == str(args.model)
                   and info.get("prices_sha256") == (digest(args.prices) if args.prices else None)
                   and info.get("bundle_source") == runner.release_signature()
                   and info["cpu_affinity"] == runner.host_cpu_ids() and info["port"] == args.port
                   and info["runtime_env"] == (str(args.runtime_env) if args.runtime_env else None)
                   and info["image_id"] == runner.runtime_identity(args)
                   and [(d["uuid"], d["pci"]) for d in runner.gpu_inventory(args.gpus)]
                   == [(d["uuid"], d["pci"]) for d in info["devices"]]
                   and info["ssd"]["mount"] == runner.command(
                       "findmnt", "--target", str(args.ssd), "--noheadings", "--output", "SOURCE,FSTYPE,OPTIONS"),
                   "model, budget, runtime, source or hardware differs from the current context")
    runner.Geometry.from_bytes((args.model / "config.json").read_bytes(), 8, pinned=True)
    runner.require(digest(args.model / "model.safetensors.index.json") == info["model"]["index_sha256"],
                   "model index differs from context")
    return info


def context_copy(args):
    destination = args.out / "preflight/preflight.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = args.preflight.resolve()
    if source != destination.resolve():
        if destination.exists() and destination.read_bytes() != source.read_bytes():
            raise ValueError("the destination already contains a different context")
        if not destination.exists():
            shutil.copyfile(source, destination)
    return destination


def quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def summarize_lane(runner, run, wire=None):
    from evidence import verified_sse, drain_ok
    contract = runner.read_json(run / "requests.json")
    outcomes = runner.read_json(run / "outputs.json")
    runner.require(set(contract) == set(outcomes), "request/output key mismatch")
    runner.require(all(verified_sse(run / "sse" / (name + ".sse"), contract[name], row)
                       for name, row in outcomes.items()), "raw SSE differs from saved output")
    if wire is not None:
        expected = runner.workload.validate_replay(wire.read_bytes(), runner.read_json(run / "profile.json"))
        runner.require(set(contract) == {row["id"] for row in expected}, "wire request membership changed")
        for row in expected:
            saved = contract[row["id"]]
            runner.require(saved["input_sha256"] == runner.workload.token_hash(row["input_ids"])
                           and saved["max_new_tokens"] == row["max_new_tokens"]
                           and saved["salt"] == row.get("salt", "osdi122b-replay"), "wire payload changed")
    ttft = [(row["first_mono_ns"] - row["start_mono_ns"]) / 1e9 for row in outcomes.values()]
    queue = [row["meta"]["queue_time"] for row in outcomes.values() if row["meta"].get("queue_time") is not None]
    cached = {tier: sum(row.get("cache_tokens", {}).get(tier, 0) for row in outcomes.values())
              for tier in ("device", "host", "storage")}
    retractions = sum(row["meta"].get("num_retractions", 0) for row in outcomes.values())
    drain = runner.read_json(run / "physical-drain.json")
    ranks = runner.rank_receipts(run)
    drained = set(map(int, drain["ranks"])) == set(range(8)) and all(
        drain_ok(row) and row["pid"] == ranks[int(rank)]["pid"]
        and row["time_unix"] >= drain["after"] for rank, row in drain["ranks"].items())
    return dict(requests=len(outcomes), output_tokens=sum(len(row["tokens"]) for row in outcomes.values()),
                ttft_mean_s=sum(ttft) / len(ttft), ttft_p50_s=quantile(ttft, .5), ttft_p95_s=quantile(ttft, .95),
                queue_mean_s=sum(queue) / len(queue) if queue else None, queue_samples=len(queue),
                cache_tokens=cached, ssd_fraction_of_adopted_cache_tokens=(cached["storage"] / sum(cached.values())
                                                                          if sum(cached.values()) else None),
                retractions=retractions, all_sse_verified=True, all_rank_fresh_physical_drain=drained,
                wire_sha256=digest(wire) if wire else None,
                formal_qualification_performed=False, quantile_definition="linear interpolation over ordered samples")


def mark_use(args, lane):
    write(args.out / lane / "EXTERNAL_HARNESS_USE.json", dict(
        purpose=args.purpose, lane=lane, source=str(args.source), controller=str(Path(__file__).resolve()),
        controller_sha256=digest(__file__), formal_qualification_performed=False,
        preflight_source=str(args.preflight), preflight_sha256=digest(args.preflight),
        gpu_worker_lifecycle="unchanged frozen run.start; unchanged actual REPLAY_ENV for wire replay",
        triton_seed=str(args.triton_cache_seed) if args.triton_cache_seed else None,
        triton_cache_policy=args.triton_cache_policy))


def replay(runner, args, profile, info):
    runner.workload.validate_replay(args.workload.read_bytes(), profile)
    complete = runner.start(args, profile, info, args.lane)
    runner.require(complete, "wire replay did not complete")
    mark_use(args, args.lane)
    result = summarize_lane(runner, args.out / args.lane, args.workload)
    write(args.out / args.lane / "DEVELOPMENT_RESULT.json", result)
    return result


def fixtures(runner, args, profile, info):
    """Two bounded windows in one real worker; all original mechanism audits preserved."""
    import mechanism_window
    from prices import load_prices
    base_smoke, base_materialize, base_stream = runner.workload.smoke, runner.materialize, mechanism_window.Stream
    observer = HERE / "same_state_observer.py"

    def materialize(*positional, **kwargs):
        argv, env = base_materialize(*positional, **kwargs)
        destination = Path(positional[0])
        independent = positional[6] if len(positional) > 6 else kwargs.get("independent", False)
        if not independent:
            target = destination / "same-state-observer"
            target.mkdir()
            shutil.copyfile(observer, target / "osdi_tp8_live.py")
            env["PYTHONPATH"] = "/run/osdi/same-state-observer:" + env["PYTHONPATH"]
            write(destination / "SAME_STATE_OBSERVER.json", dict(
                source=str(observer), sha256=digest(observer), original_live_module_sha256=digest(args.source / "osdi_tp8_live.py"),
                scope="one observed private/ordinary forward; all 12 dense layers; no extra model request or state mutation"))
        return argv, env

    def smoke(run, port, p, budget, ranks, *, full, alive=None):
        stream = base_stream(run, port)
        class SharedStream:
            def __getattr__(self, name):
                return getattr(stream, name)
            def close(self):
                pass  # One final close after both windows; no request or persistence is omitted.
        mechanism_window.Stream = lambda *_args, **_kwargs: SharedStream()
        try:
            mechanism_window.private_window(run, port, p, budget, ranks, load_prices(args.prices), alive=alive)
            mechanism_window.storage_host_window(run, port, p, budget, ranks, alive=alive)
            return stream.out
        finally:
            mechanism_window.Stream = base_stream
            stream.close()
    runner.materialize, runner.workload.smoke = materialize, smoke
    try:
        reference_ok = runner.start(args, profile, info, "independent", independent=True)
        runner.require(reference_ok, "independent mechanism audit failed; preserve receipts")
        # audit.json is produced by the unmodified repository function, even if sequence peers drift.
        strict_full_ok = runner.start(args, profile, info, "full", reference=args.out / "independent")
    finally:
        runner.materialize, runner.workload.smoke, mechanism_window.Stream = base_materialize, base_smoke, base_stream
    for lane in ("independent", "full"):
        mark_use(args, lane)
    from async_assess import assess
    result = assess(args.source, args.out / "full", args.out / "independent", HERE / "phase230/receipts/ASYNC_POLICY_7faca01.json")
    result["original_full_audit_returned"] = strict_full_ok
    write(args.out / "ASYNC_DEVELOPMENT_QUALIFICATION.json", result)
    return result


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("replay", "fixtures", "capture-context"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ssd", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--runtime-env", type=Path, required=True)
    parser.add_argument("--isolated-rootfs", type=Path, required=True)
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--gpus")
    parser.add_argument("--port", type=int, default=32970)
    parser.add_argument("--arm", choices=("raw", "naive", "strong-gg", "full"), required=True)
    parser.add_argument("--workload", type=Path)
    parser.add_argument("--lane", default="development")
    parser.add_argument("--purpose", choices=("development", "calibration"), required=True)
    parser.add_argument("--prices", type=Path)
    parser.add_argument("--triton-cache-seed", type=Path)
    parser.add_argument("--triton-cache-policy", choices=("strict", "candidate"), default="strict")
    args = parser.parse_args()
    for name in ("source", "model", "out", "ssd", "profile", "runtime_env", "isolated_rootfs", "preflight", "workload", "prices", "triton_cache_seed"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    if not args.lane or Path(args.lane).name != args.lane:
        parser.error("lane must be one directory name")
    if args.action != "capture-context" and not args.preflight:
        parser.error("wire/fixture work requires the actual current context or preflight")
    if args.action == "replay" and not args.workload:
        parser.error("replay requires --workload")
    if args.triton_cache_policy != "strict" and not args.triton_cache_seed:
        parser.error("candidate compiler reuse requires --triton-cache-seed")
    if args.action == "fixtures" and (args.arm != "full" or not args.prices):
        parser.error("fixtures requires --arm full and actual --prices")
    args.serve_only, args.seconds, args.image = False, None, "osdi-qwen35-122b-runtime:20261202"
    return args


def main():
    args = parse()
    runner = load_runner(args.source)
    profile = runner.read_json(args.profile)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action == "capture-context":
        path = args.out / "preflight/preflight.json"
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        write(path, capture_context(runner, args, profile))
        print(path)
        return 0
    info = smoke_info(runner, args, profile, args.preflight)
    context_copy(args)
    result = replay(runner, args, profile, info) if args.action == "replay" else fixtures(runner, args, profile, info)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if args.action == "replay" or result["qualification_pass"] else 2


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("termination requested")))
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        sys.exit(2)
