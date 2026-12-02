"""Reviewed CPU envelopes; larger allocations remain single-arm experiments."""
from __future__ import annotations
import copy
import fcntl
import os
from pathlib import Path
import re

CPU_PRESETS = {
    "baseline8": {"threads": 8, "workers": (2, 4)},
    "local16": {"threads": 16, "workers": (4,)},
    "local24": {"threads": 24, "workers": (4,)},
}
CPU_CODEC_POLICIES = ("baseline", "optimized")


def cpu_set(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]+(?:-[0-9]+)?(?:,[0-9]+(?:-[0-9]+)?)*", value):
        raise ValueError("invalid CPU set")
    result = set()
    for item in value.split(","):
        vals = [int(x) for x in item.split("-")]
        if vals[-1] < vals[0]:
            raise ValueError("invalid CPU range")
        part = set(range(vals[0], vals[-1] + 1))
        if part & result:
            raise ValueError("duplicate CPU")
        result |= part
    return result


def cpu_string(values):
    values = sorted(values)
    groups = []
    for value in values:
        if groups and value == groups[-1][1] + 1:
            groups[-1][1] = value
        else:
            groups.append([value, value])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in groups)


def preset_device(device, preset):
    if preset not in CPU_PRESETS:
        raise ValueError("unsupported CPU preset")
    out = copy.deepcopy(device)
    if preset == "baseline8":
        return out
    gpu = out["gpu_index"]
    compute = {0: "0-7,64-71", 1: "16-23,80-87"}
    codec = {
        "local16": {0: "8-23", 1: "0-15"},
        "local24": {0: "8-31", 1: "0-15,24-31"},
    }
    if gpu not in compute or out["numa_node"] != 0 or cpu_set(out["compute_cpus"]) != cpu_set(compute[gpu]):
        raise ValueError("expanded preset requires the reviewed H200 NUMA0 site layout")
    out["codec_cpus"] = codec[preset][gpu]
    out["server_cpus"] = cpu_string(cpu_set(out["compute_cpus"]) | cpu_set(out["codec_cpus"]))
    return out


def validate_cpu_options(a):
    preset = getattr(a, "cpu_preset", "baseline8")
    spec = CPU_PRESETS.get(preset)
    if spec is None or a.cpu_total_threads != spec["threads"] or a.cpu_workers not in spec["workers"]:
        raise ValueError("unsupported CPU preset, worker count or total codec threads")
    if getattr(a, "cpu_codec_policy", "baseline") not in CPU_CODEC_POLICIES:
        raise ValueError("unsupported CPU codec policy")
    compute, codec, server, client = (cpu_set(getattr(a, key)) for key in
                                      ("compute_cpus", "codec_cpus", "server_cpus", "client_cpus"))
    if len(compute) != 16 or len(codec) != spec["threads"] or compute & codec or not (compute | codec) <= server or server & client:
        raise ValueError("invalid CPU compute/codec/client envelope")
    return {"preset": preset, "total_codec_threads": a.cpu_total_threads,
            "workers": a.cpu_workers, "threads_per_worker": a.cpu_total_threads // a.cpu_workers,
            "compute_logical_cpus": sorted(compute), "codec_logical_cpus": sorted(codec)}


def cpu_topology(cpus):
    result = {}
    for cpu in sorted(cpus):
        path = Path("/sys/devices/system/cpu") / ("cpu" + str(cpu))
        topo = path / "topology"
        package = int((topo / "physical_package_id").read_text())
        core = int((topo / "core_id").read_text())
        nodes = [int(p.name[4:]) for p in path.glob("node[0-9]*")]
        if len(nodes) != 1:
            raise ValueError("cannot resolve CPU NUMA node")
        result[cpu] = {"physical_core": (package, core), "numa_node": nodes[0]}
    return result


def validate_plan_cpu(plan, topology=None, allowed=None):
    from types import SimpleNamespace
    preset = plan.get("cpu_preset", "baseline8")
    if preset not in CPU_PRESETS:
        raise ValueError("unsupported CPU preset")
    if preset != "baseline8" and len(plan["arms"]) != 1:
        raise ValueError("expanded CPU presets require exactly one arm")
    specs, used = [], []
    for arm in plan["arms"]:
        original = next((d for d in plan["site"]["devices"] if d["gpu_index"] == arm["gpu_index"]), None)
        if original is None:
            raise ValueError("GPU has no canonical site device")
        expected = preset_device(original, preset)
        for key in ("server_cpus", "compute_cpus", "codec_cpus", "client_cpus"):
            if cpu_set(arm[key]) != cpu_set(expected[key]):
                raise ValueError("CPU layout differs from selected preset: " + key)
        if arm["numa_node"] != expected["numa_node"]:
            raise ValueError("CPU NUMA node differs from preset")
        option = SimpleNamespace(**{**plan["common"], **arm, "cpu_preset": preset,
                                    "cpu_codec_policy": plan.get("cpu_codec_policy", "baseline")})
        specs.append(validate_cpu_options(option))
        server, client = cpu_set(arm["server_cpus"]), cpu_set(arm["client_cpus"])
        if allowed is not None and not (server | client) <= allowed:
            raise ValueError("requested CPUs unavailable")
        if topology is not None:
            physical = lambda values: {tuple(topology[cpu]["physical_core"]) for cpu in values}
            compute, codec = cpu_set(arm["compute_cpus"]), cpu_set(arm["codec_cpus"])
            if len(physical(compute)) != 8 or len(physical(codec)) != len(codec) or physical(compute) & physical(codec):
                raise ValueError("CPU preset violates physical-core isolation")
            if any(topology[cpu]["numa_node"] != arm["numa_node"] for cpu in compute | codec):
                raise ValueError("compute or codec CPU is outside the declared NUMA node")
            used.extend((physical(server), physical(client)))
        else:
            used.extend((server, client))
    if any(a & b for i, a in enumerate(used) for b in used[i + 1:]):
        raise ValueError("cross-arm or client CPU overlap")
    return specs


def lock_cpu_resources(a, root):
    """All current arms take the same physical-core locks, across GPU IDs."""
    cpus = cpu_set(a.server_cpus) | cpu_set(a.client_cpus)
    topology = cpu_topology(cpus)
    cores = sorted({tuple(row["physical_core"]) for row in topology.values()})
    locks = []
    try:
        for package, core in cores:
            path = Path(root) / "rev12" / f"cpu-package{package}-core{core}.lock"
            handle = path.open("a+")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BaseException:
                handle.close()
                raise RuntimeError(f"CPU physical core package {package} core {core} is reserved by another benchmark arm")
            locks.append(handle)
    except BaseException:
        for handle in locks:
            handle.close()
        raise
    return locks
