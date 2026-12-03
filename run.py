#!/usr/bin/env python3
"""Prepare, launch and audit the isolated Qwen3.5-122B TP8 HiCache worker."""
import argparse
import csv
from hashlib import sha256
import json
import os
import signal
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen
from uuid import uuid4

from assemble import BACKEND_EXPECTATIONS, BACKENDS, ENGINE, HERE, ORIGINS, PACKAGE, RUN, digest, materialize, release_signature, write_json
from evidence import audit, rank_receipts, read_json, rows, wait_drain
from osdi_tp8_geometry import GIB, MIB, MODEL_REVISION, Geometry, profile_geometry, require
from prices import load_prices
import workload

INDEX_SHA = "c77116075a29fc3472512618b981645c84752348c350e34a87ca87d7bf6d2ba7"
DEFAULT_IMAGE = "osdi-qwen35-122b-runtime:20261202"
DEFAULT_PROFILE = HERE / "config/smoke.json"
MODEL_ASSET_SUFFIXES = {".json", ".model", ".txt", ".jinja", ".tiktoken", ".vocab", ".merges"}


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def runtime_identity(args):
    if getattr(args, "isolated_rootfs", None):
        from isolated_runtime import identity
        return identity(args.isolated_rootfs, args.runtime_env)
    return command("docker", "image", "inspect", "-f", "{{.Id}}", args.image)


def stop_worker(process, args, name):
    if getattr(args, "isolated_rootfs", None):
        # Only this launch's fresh process group is signalled, never a GPU-wide kill.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=30)
        # A launcher can fail before its already-started rank children exit.
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                break
            time.sleep(.2)
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    elif process.poll() is None:
        subprocess.run(["docker", "stop", "--time", "30", name], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=50)
        process.wait(timeout=60)


def checked_worker(cmd, args, log, timeout):
    if not getattr(args, "isolated_rootfs", None):
        return subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        code = p.wait(timeout=timeout)
        if code:
            raise subprocess.CalledProcessError(code, cmd)
    finally:
        stop_worker(p, args, None)


def model_revision(directory):
    config = directory / "config.json"
    Geometry.from_bytes(config.read_bytes(), 8, pinned=True)
    index = directory / "model.safetensors.index.json"
    require(digest(index) == INDEX_SHA, "official pinned weight index differs")
    model = read_json(index)
    mapping = {}
    for tensor, shard in model["weight_map"].items():
        require(Path(shard).name == shard and shard.endswith(".safetensors"), "invalid shard name")
        mapping.setdefault(shard, set()).add(tensor)
    total = 0
    for name, expected in mapping.items():
        path = directory / name
        with path.open("rb") as stream:
            size_field = stream.read(8)
            require(len(size_field) == 8, f"truncated safetensors header for {name}")
            size, = struct.unpack("<Q", size_field)
            require(0 < size <= 64 * MIB, f"invalid safetensors header for {name}")
            header = json.loads(stream.read(size))
        header.pop("__metadata__", None)
        require(set(header) == expected, f"{name} does not match the official shard index")
        end = 0
        for start, stop in sorted(item["data_offsets"] for item in header.values()):
            require(end == start <= stop, f"invalid extent ordering in {name}")
            end = stop
        require(path.stat().st_size == 8 + size + end, f"incomplete or malformed shard {name}")
        total += end
    require(total == model["metadata"]["total_size"] and (directory / "tokenizer.json").is_file(),
            "incomplete tokenizer/checkpoint payload")
    files = sorted(mapping.keys() | {p.name for p in directory.iterdir()
                                      if p.suffix in MODEL_ASSET_SUFFIXES and p.is_file()})
    return dict(revision=MODEL_REVISION, index_sha256=INDEX_SHA, model_path=str(directory),
                payload_bytes=total, shards=len(mapping), payload_verified="headers and sizes",
                files={name: model_file_identity(directory / name) for name in files})


def model_file_identity(path):
    source = path.resolve(strict=True)
    stat = source.stat()
    require(source.is_file(), f"not a file in the snapshot: {path.name}")
    return dict(source=str(source), bytes=stat.st_size, device=stat.st_dev,
                inode=stat.st_ino, mtime_ns=stat.st_mtime_ns, ctime_ns=stat.st_ctime_ns)


def model_mounts(directory, files, projection):
    current = {name: model_file_identity(directory / name) for name in files}
    require(current == files, "model file, symlink target or file metadata changed after preflight")
    if all((directory / name) == Path(row["source"]) for name, row in files.items()):
        return [(directory, "/model", "readonly")]
    projection.mkdir(exist_ok=True)
    # Flat, empty mountpoints make the original names visible without copying
    # the data or asking runc to resolve a symlink inside an incomplete cache.
    result = [(projection, "/model", "readonly")]
    for name, row in files.items():
        require(Path(name).name == name, f"invalid model projection name: {name}")
        (projection / name).touch(exist_ok=True)
        result.append((Path(row["source"]), f"/model/{name}", "readonly"))
    return result


def check_port(port):
    require(1 <= port <= 65535, "invalid loopback server port")
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind(("127.0.0.1", port))
        except OSError as exc:
            raise ValueError(f"loopback port {port} is unavailable; use --port") from exc


def gpu_inventory(selector):
    raw = command("nvidia-smi", "--query-gpu=uuid,name,pci.bus_id,memory.total,memory.free,compute_cap",
                  "--format=csv,noheader,nounits")
    devices = []
    for uuid, name, bus, total, free, sm in csv.reader(raw.splitlines(), skipinitialspace=True):
        devices.append(dict(uuid=uuid, name=name, pci=bus, total_mib=int(total), free_mib=int(free), sm=sm))
    if selector:
        requested = selector.split(",")
        index = {d["uuid"]: d for d in devices}
        devices = [index[key] for key in requested]
    require(len(devices) == len({p["uuid"] for p in devices}) == 8
            and len({(d["sm"], d["total_mib"]) for d in devices}) == 1
            and all(float(d["sm"]) >= 8 for d in devices), "need eight matching CUDA devices (SM80 or newer)")
    return devices


def ssd_topology(directory, source):
    device = source.split("[", 1)[0]
    if Path(device).is_block_device():
        topology = command("lsblk", "-s", "-n", "-o", "NAME,ROTA,TRAN", device)
        leaf = [row.split() for row in topology.splitlines() if len(row.split()) == 3]
        require(leaf and all(row[1] == "0" and row[2] in ("nvme", "sata", "sas") for row in leaf),
                f"unable to certify SSD backing for {source}")
        return topology
    # A Kubernetes bind mount can expose a filesystem without /dev/mapper's
    # host symlinks. Trace the mount's kernel device number to its real NVMe leaves.
    major_minor = command("findmnt", "--target", str(directory), "--noheadings", "--output", "MAJ:MIN")
    origin = Path("/sys/dev/block") / major_minor
    require(origin.exists(), f"missing kernel block identity for {source}")
    pending, seen, leaves = [origin.resolve()], set(), []
    while pending:
        node = pending.pop().resolve()
        if node in seen:
            continue
        seen.add(node)
        children = list((node / "slaves").glob("*"))
        if children:
            pending.extend(children)
            continue
        disk = node.parent if (node / "partition").exists() else node
        rotational = (disk / "queue/rotational").read_text().strip()
        require(rotational == "0" and "/nvme/" in str(disk),
                f"not a verified nonrotational NVMe leaf: {disk}")
        leaves.append(dict(device=node.name, kernel_path=str(node), disk=str(disk), rotational=rotational, transport="nvme"))
    require(bool(leaves), "no physical SSD leaves resolved")
    return json.dumps(dict(method="kernel major:minor and sysfs slaves", major_minor=major_minor,
                           leaves=leaves), sort_keys=True)


def host_preflight(args, profile, budget):
    require(sys.platform == "linux", "onsite preflight requires Linux")
    require(args.ssd.is_dir(), "SSD mount root must exist")
    mount = command("findmnt", "--target", str(args.ssd), "--noheadings", "--output", "SOURCE,FSTYPE,OPTIONS")
    src, fstype, options = mount.split(maxsplit=2)
    require(fstype in ("ext4", "xfs") and "rw" in options.split(","), f"unsupported NIXL POSIX backing {mount}")
    topology = ssd_topology(args.ssd, src)
    free = shutil.disk_usage(args.ssd).free
    require(free >= budget["ssd_cap_bytes"] + 4 * GIB, "SSD free bytes below test budget and headroom")
    profile_memory = budget["host_charged_global"] + 8 * GIB
    meminfo = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    require(int(meminfo["MemAvailable"].split()[0]) * 1024 >= profile_memory, "insufficient Linux Host memory")
    model = model_revision(args.model)
    devices = gpu_inventory(args.gpus)
    min_hbm = (model["payload_bytes"] // 8 + budget["native_kv_per_rank"] + budget["native_state_per_rank"]
               + (budget["slab_mib"] + budget["private_graph_mib"] + budget["restore_credit_mib"]
                  + profile["hbm_headroom_mib_per_rank"]) * MIB)
    require(all(d["free_mib"] * MIB >= min_hbm for d in devices), "GPU free HBM below estimated startup budget")
    return dict(model=model, devices=devices, topology=command("nvidia-smi", "topo", "-m"),
                ssd=dict(mount=mount, topology=topology, free_bytes=free), min_hbm_per_rank=min_hbm,
                profile=profile, budget=budget, runtime_env=str(args.runtime_env) if args.runtime_env else None,
                image_id=runtime_identity(args))


def container(args, run, ssd, devices, profile, model, name=None, env=None):
    mounts = [(HERE, PACKAGE, "readonly"), (run / "work", "/work", "readonly"), (run, RUN, ""),
              (ssd, "/ssd", "")]
    mounts += model_mounts(args.model, model["files"], run / "model-mount")
    if args.runtime_env:
        mounts.append((args.runtime_env, "/runtime", "readonly"))
    uuids = ",".join(d["uuid"] for d in devices)
    if getattr(args, "isolated_rootfs", None):
        require(args.runtime_env is not None, "isolated rootfs requires an explicit runtime venv")
        spec = run / "isolated-launch.json"
        write_json(spec, dict(rootfs=str(args.isolated_rootfs), mounts=[(str(a),b,c) for a,b,c in mounts],
                             env={**(env or {}), "CUDA_VISIBLE_DEVICES": uuids}, shm_gib=profile["shm_gib"],
                             runtime_identity=runtime_identity(args)))
        return ["unshare", "--mount", "--propagation", "private", sys.executable,
                str(HERE / "isolated_runtime.py"), str(spec)]
    switches = ["docker", "run", "--rm", "--pull=never", "--network=host", "--ulimit", "memlock=-1:-1",
                "--shm-size", f'{profile["shm_gib"]}g', "--gpus", '"device=' + uuids + '"']
    if name:
        switches += ["--name", name]
    for local, remote, mode in mounts:
        require("," not in str(local), "Docker mount path contains a comma")
        switches += ["--mount", f"type=bind,src={local},dst={remote}" + (f",{mode}" if mode else "")]
    for key, value in {**(env or {}), "CUDA_VISIBLE_DEVICES": uuids}.items():
        switches += ["--env", f"{key}={value}"]
    return [*switches, "--entrypoint", "/runtime/bin/python", args.image]


def host_cpu_ids():
    return sorted(os.sched_getaffinity(0))


def new_ssd(args, name):
    root = Path(tempfile.mkdtemp(prefix=f"osdi122b-{name}-", dir=args.ssd))
    (root / "cache").mkdir()
    return root


def init_run(run, lane, profile, arm):
    for name in ("metrics", "triton"):
        (run / name).mkdir()
    write_json(run / "mode-control.json", {
        "mode": "GG" if arm in {"full", "strong-gg"} else "NATIVE_RAW",
        "epoch": 0, "active_limit": profile["max_running_requests"], "stage": lane,
    })


def run_preflight(args, profile):
    run = args.out / "preflight"
    budget = profile_geometry().budget(profile)
    check_port(args.port)
    info = host_preflight(args, profile, budget)
    cpus = host_cpu_ids()
    info.update(bundle_source=release_signature(), cpu_affinity=cpus, port=args.port)
    if args.prices:
        load_prices(args.prices)
    info["prices_sha256"] = digest(args.prices) if args.prices else None
    _, full_env = materialize(run, "full", profile, budget, cpus, args.port)
    init_run(run, "full-preflight", profile, "full")
    ssd = new_ssd(args, "preflight")
    info["ssd"]["scratch"] = str(ssd)
    write_json(run / "host-preflight.json", info)
    common = container(args, run, ssd, info["devices"], profile,
                       info["model"],
                       env={**full_env, "PYTHONDONTWRITEBYTECODE": "1",
                            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    with (run / "preflight.log").open("wb") as log:
        for argv in (["-m", "unittest", "discover", "-s", f"{PACKAGE}/backend-study/fa3-flashinfer", "-p", "test_fa3_flashinfer_reference.py", "-v"],
                     [f"{PACKAGE}/backend_gpu_probe.py"],
                     [f"{PACKAGE}/runtime_check.py", "check"],
                     ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=8",
                      f"{PACKAGE}/runtime_check.py", "nccl"]):
            checked_worker([*common, *argv], args, log, 450)
        overlay_checks = {}
        for arm in ORIGINS:
            lane, env = run, full_env
            if arm != "full":
                lane = run / f"{arm}-overlay"
                _, env = materialize(lane, arm, profile, profile_geometry().budget(profile, arm=arm), cpus, args.port)
                init_run(lane, f"{arm}-preflight", profile, arm)
            if arm == "full" and args.prices:
                shutil.copyfile(args.prices, lane / "prices.json")
                env["OSDI_H20_WAIT_PRICES"] = f"{RUN}/prices.json"
            cmd = container(args, lane, ssd, info["devices"], profile, info["model"], env=env)
            checked_worker([*cmd, f"{PACKAGE}/runtime_check.py", "overlay"], args, log, 450)
            overlay_checks[arm] = read_json(lane / "overlay-preflight.json")
    rank_checks = [read_json(run / f"nccl-rank-{i}.json") for i in range(8)]
    require(all(r["rank"] == i and r["value"] == 36 and r["free_bytes"] >= info["min_hbm_per_rank"]
                for i, r in enumerate(rank_checks)), "on-device NCCL/HBM preflight did not pass")
    write_json(run / "preflight.json", {"pass": True, **info,
                                       "container": read_json(run / "container-preflight.json"),
                                       "overlays": overlay_checks, "nccl": rank_checks})
    (ssd / "cache").rmdir()
    ssd.rmdir()
    print(run / "preflight.json")


def wait_ready(process, run, port, profile):
    start = time.monotonic()
    while time.monotonic() - start < 1500:
        require(process.poll() is None, "SGLang exited before ready, inspect server.log")
        # /server_info responds before SGLang's built-in warmup is complete.
        # Keep that startup work outside every arm's measured request window.
        if "The server is fired up and ready to roll!" not in (run / "server.log").read_text(errors="replace"):
            time.sleep(1)
            continue
        if all((run / f"rank-{i}-ready.json").is_file() for i in range(8)):
            try:
                with urlopen(f"http://127.0.0.1:{port}/server_info", timeout=5) as response:
                    server = json.load(response)
            except OSError:
                time.sleep(1)
                continue
            ranks = rank_receipts(run)
            require(tuple(server[k] for k in ("tp_size", "ep_size", "dp_size", "pp_size")) == (8, 1, 1, 1)
                    and all(server[k] == BACKEND_EXPECTATIONS[k] for k in BACKENDS)
                    and server["max_total_tokens"] == profile["native_slots"], "live server config drift")
            pids = {r["pid"] for r in ranks.values()}
            host = {r["pid"]: r for r in rows(run / "host-compression.jsonl", live=True)
                    if r.get("event") == "rev15_cache_budget_verified" and r.get("pid") in pids}
            require(pids == host.keys() and all(r["budget_pass"] and
                    r["cache_data_and_reservations_bytes"] <= profile["host_cap_mib_per_rank"] * MIB
                    for r in host.values()), "live Host quota or receipt drift")
            write_json(run / "ready.json", dict(ranks=ranks, server=server, host=host))
            return ranks
        time.sleep(1)
    raise TimeoutError("eight workers did not reach live readiness")


def failure(run, exc):
    if run.is_dir():
        report = {i: {"readiness": {"status": "已触发" if (run / f"rank-{i}-ready.json").is_file() else "失败"}}
                  for i in range(8)}
        write_json(run / "failure.json", {"pass": False, "ranks": report, "error": str(exc)})


def triton_artifacts(run):
    cache = run / "triton"
    started_ns = time.monotonic_ns()
    files, unstable = {}, []
    for path in sorted(cache.rglob("*")):
        if path.suffix not in {".cubin", ".ptx"}:
            continue
        name = path.relative_to(cache).as_posix()
        try:
            before = path.stat()
            with path.open("rb") as stream:
                checksum = sha256()
                for block in iter(lambda: stream.read(MIB), b""):
                    checksum.update(block)
            after = path.stat()
        except FileNotFoundError:
            unstable.append(name)
            continue
        if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            unstable.append(name)
            continue
        files[name] = {"bytes": after.st_size, "sha256": checksum.hexdigest(),
                       "mtime_ns": after.st_mtime_ns}
    return {"files": files, "unstable": unstable, "started_mono_ns": started_ns,
            "ended_mono_ns": time.monotonic_ns()}


def start(args, profile, info, lane, independent=False, reference=None):
    run = args.out / lane
    arm = args.arm
    budget = profile_geometry().budget(profile, arm=arm)
    check_port(args.port)
    free_ssd = shutil.disk_usage(args.ssd).free
    require(free_ssd >= budget["ssd_cap_bytes"] + 4 * GIB,
            f"insufficient fresh SSD space for {lane}; earlier lane namespaces may be retained")
    try:
        argv, env = materialize(run, arm, profile, budget, info["cpu_affinity"], args.port,
                                independent, replay=bool(args.workload))
        ssd = new_ssd(args, lane)
        init_run(run, lane, profile, arm)
        if arm == "full" and args.prices:
            shutil.copyfile(args.prices, run / "prices.json")
            env["OSDI_H20_WAIT_PRICES"] = f"{RUN}/prices.json"
        env["OSDI_TP8_SHARED_NUMERICS"] = "1" if arm == "full" and not (independent or args.workload or args.serve_only) else "0"
        write_json(run / "command.json", {"env": env, "args": argv})
        if getattr(args, "triton_cache_seed", None):
            from triton_seed import seed_cache
            seed_cache(args.triton_cache_seed, run)
        name = f"osdi-122b-{uuid4().hex[:12]}"
        cmd = container(args, run, ssd, info["devices"], profile, info["model"], name, env)
        write_json(run / "launch.json", {"arm": arm, "ssd": str(ssd), "container": name, "argv": argv,
                                       "ssd_free_before_lane": free_ssd,
                                       "preflight": digest(args.out / "preflight/preflight.json")})
        with (run / "server.log").open("wb") as log:
            process = subprocess.Popen([*cmd, "-u", "-m", "sglang.launch_server", *argv],
                                       stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=bool(getattr(args, "isolated_rootfs", None)))
            try:
                ranks = wait_ready(process, run, args.port, profile)
                print(f"{lane} READY {run}", flush=True)
                if args.serve_only:
                    return process.wait() == 0
                if args.action == "pressure":
                    from pressure import probe
                    return probe(run, args.port, args.workload, profile, ranks, args.seconds,
                                 alive=lambda: process.poll() is None)
                if args.workload:
                    census = {"before_replay": triton_artifacts(run)}
                    outputs, census["after_responses"] = workload.replay(
                        run, args.port, profile, args.workload, on_complete=lambda: triton_artifacts(run))
                else:
                    outputs = workload.smoke(run, args.port, profile, budget, ranks, full=arm == "full",
                                             alive=lambda: process.poll() is None)
                after = max(r["ended_ns"] for r in outputs.values()) / 10**9
                drain = wait_drain(run, ranks, after, alive=lambda: process.poll() is None)
                write_json(run / "physical-drain.json", {"after": after, "ranks": drain})
                if args.workload:
                    census["after_drain"] = triton_artifacts(run)
                    write_json(run / "triton-replay.json", census)
            finally:
                stop_worker(process, args, name)
        return True if args.workload else audit(run, reference)["pass"]
    except FileExistsError as exc:
        # materialize exclusively creates the lane. Preserve an earlier run's receipts.
        if exc.filename != str(run):
            failure(run, exc)
        raise
    except BaseException as exc:
        failure(run, exc)
        raise


def launch_smoke(args, profile):
    ready = args.out / "preflight/preflight.json"
    info = read_json(ready)
    require(info["pass"] and info["profile"] == profile and info["model"]["model_path"] == str(args.model)
            and info.get("prices_sha256") == (digest(args.prices) if args.prices else None)
            and info.get("bundle_source") == release_signature()
            and info["cpu_affinity"] == host_cpu_ids() and info["port"] == args.port
            and info["runtime_env"] == (str(args.runtime_env) if args.runtime_env else None)
            and info["image_id"] == runtime_identity(args)
            and [(d["uuid"], d["pci"]) for d in gpu_inventory(args.gpus)] ==
                [(d["uuid"], d["pci"]) for d in info["devices"]]
            and info["ssd"]["mount"] == command("findmnt", "--target", str(args.ssd), "--noheadings",
                                                  "--output", "SOURCE,FSTYPE,OPTIONS"),
            "model, budget, runtime, or hardware changed after preflight")
    Geometry.from_bytes((args.model / "config.json").read_bytes(), 8, pinned=True)
    require(digest(args.model / "model.safetensors.index.json") == info["model"]["index_sha256"],
            "model index changed after preflight")
    if args.action == "pressure":
        return start(args, profile, info, "strong-gg-pressure-" + digest(args.workload)[:12])
    if args.workload:
        require(read_json(args.out / args.arm / "audit.json")["pass"], f"{args.arm} mechanism smoke has not passed")
        return start(args, profile, info, args.arm + "-replay")
    if args.serve_only:
        return start(args, profile, info, args.arm + "-serve")
    if args.arm != "full":
        return start(args, profile, info, args.arm)
    # Two clean, sequential arms on the same topology, policy and fixture.
    if not start(args, profile, info, "independent", independent=True):
        return False
    return start(args, profile, info, "full", reference=args.out / "independent")


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "pressure", "smoke", "replay", "audit", "serve"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ssd", type=Path, help="NVMe SSD mount directory (default: --out)")
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--runtime-env", type=Path, help="existing pinned Python 3.12 venv instead of the built image venv")
    parser.add_argument("--isolated-rootfs", type=Path,
                        help="existing private rootfs in the allocated Pod; no Docker daemon required")
    parser.add_argument("--gpus", help="comma-separated eight GPU UUIDs, in rank order (default: all eight)")
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--port", type=int, default=32962)
    parser.add_argument("--arm", choices=("all", *ORIGINS), default="all")
    parser.add_argument("--workload", type=Path)
    parser.add_argument("--seconds", type=int, help="optional site time budget after worker readiness")
    parser.add_argument("--prices", type=Path, help="measured H20 bounded-wait costs for Full")
    parser.add_argument("--triton-cache-seed", type=Path,
                        help="completed same-arm lane whose compiler cache seeds a fresh replay worker")
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.triton_cache_seed and (args.action != "replay" or args.arm == "all"):
        parser.error("--triton-cache-seed requires replay with one explicit arm")
    if args.action != "audit":
        if args.model is None:
            parser.error("--model is required for preflight and smoke")
        args.model = args.model.resolve()
        args.ssd = (args.ssd or args.out).resolve()
        args.runtime_env = args.runtime_env.resolve() if args.runtime_env else None
        args.isolated_rootfs = args.isolated_rootfs.resolve() if args.isolated_rootfs else None
    args.serve_only = args.action == "serve"
    if args.action == "serve" and args.arm == "all":
        parser.error("serve requires one --arm")
    if args.action in {"pressure", "replay"} and not args.workload:
        parser.error(f"{args.action} requires --workload")
    if args.action == "pressure":
        if args.arm not in {"all", "strong-gg"} or (args.seconds is not None and args.seconds <= 0):
            parser.error("pressure uses strong-gg and requires a positive deadline")
        args.arm = "strong-gg"
    elif args.seconds is not None:
        parser.error("--seconds applies to pressure only")
    if args.workload and args.action not in {"pressure", "replay", "audit"}:
        parser.error("--workload applies to pressure, replay or audit")
    return args


def main():
    args = parse()
    if args.action == "audit":
        if args.workload:
            from evidence import compare
            result = compare(args.out, args.workload)
            print(args.out / "four-arm.json")
            return 0 if result["pass"] else 1
        if args.arm == "all":
            result = {arm: audit(args.out / arm, args.out / "independent" if arm == "full" else None)
                      for arm in ORIGINS}
            write_json(args.out / "qualification.json", result)
            return 0 if all(row["pass"] for row in result.values()) else 1
        lane = args.out / args.arm
        reference = args.out / "independent"
        try:
            result = audit(lane, reference if args.arm == "full" else None)
        except (OSError, ValueError, KeyError, TypeError) as error:
            if not lane.is_dir():
                raise
            result = {
                "pass": False, "error": str(error),
                "ranks": {i: {
                    "readiness": {"status": "已触发" if (lane / f"rank-{i}-ready.json").is_file() else "失败"},
                    "mechanism_audit": {"status": "失败", "reason": "incomplete or inconsistent evidence"},
                } for i in range(8)},
            }
            write_json(lane / "audit.json", result)
        print(lane / "audit.json")
        return 0 if result["pass"] else 1
    args.out.mkdir(parents=True, exist_ok=True)
    p = read_json(args.profile)
    if args.action == "preflight":
        run_preflight(args, p)
        return 0
    if args.action in {"pressure", "replay"}:
        contract = workload.validate_replay(args.workload.read_bytes(), p)
        if args.action == "pressure":
            from pressure import check_focus
            check_focus(contract)
            require(args.seconds is None or max(r["arrival_s"] for r in contract) < args.seconds,
                    "pilot reservations exceed the time limit; select a shorter closed window")
        else:
            require("pressure_focus" not in contract[0], "pressure-only wire supplied to formal replay")
    arms = tuple(ORIGINS) if args.arm == "all" else (args.arm,)
    for arm in arms:
        args.arm = arm
        if not launch_smoke(args, p):
            return 1
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("termination requested")))
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        sys.exit(2)
