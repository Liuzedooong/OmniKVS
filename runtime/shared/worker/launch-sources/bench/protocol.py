"""One source of truth for profiles, physical budgets and runtime identities."""
from __future__ import annotations
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import time

ROOT = Path(os.environ.get("OSDI_ROOT", os.environ.get("REV15_ROOT", Path(__file__).resolve().parents[1]))).resolve()
BENCH = ROOT / "bench"
MODES = ("NATIVE_RAW", "GG", "CG", "CC")
NATURAL_PREFILL_PROFILES = (
    "M-NATURAL-PREFILL-32K-T2", "M-NATURAL-PREFILL-16K-T2",
    "M-NATURAL-INTERLEAVED-32K-T2", "M-NATURAL-INTERLEAVED-16K-T2",
    "M-NATURAL-DELAYED-COLD-16K-T2", "M-NATURAL-STREAM-16K-T2", "M-NATURAL-STREAM-24K-T2", "M-NATURAL-STREAM-24K-T4",
    "M-NATURAL-STREAM-24K-HOST-STATIC", "M-NATURAL-STREAM-24K-HOST-BALANCED",
)
SIBLING_PROFILES = (
    "M-SIBLING-OBSERVE", "M-SIBLING-HANDOFF", "M-SIBLING-NOMINATE", "M-SIBLING-NATIVE",
    "M-SIBLING-EXTERNAL-REF", "M-SIBLING-EXTERNAL-NOMINATE", "M-SIBLING-FIXED64",
)
PUBLICATION_PROFILES = (
    "M-PUBLISH-PRESSURE", "M-PUBLISH-LEAF", "M-PUBLISH-DEMAND",
    "M-PUBLISH-SHORT-SERIAL-DEVICE", "M-READ-DEVICE-1K", "M-READ-DEVICE-4K",
    "M-READ-QUIET-DEEP", "M-READ-QUIET-SHALLOW", "M-READ-BUSY-DEEP", "M-READ-BUSY-SHALLOW",
    "M-READ-QUIET-SSD-SHALLOW", "M-READ-BUSY-SSD-SHALLOW",
    "M-READ-BUSY-DEEP-ORDER", "M-READ-BUSY-SSD-SHALLOW-ORDER",
    "M-READ-HOST-QUIET-DEEP", "M-READ-HOST-QUIET-SHALLOW",
    "M-PUBLISH-SHORT", "M-PUBLISH-SHORT-SERIAL", "M-PUBLISH-SHORT-FRONTIER",
    "M-LAYER-BRANCH-REFERENCE", "M-LAYER-BRANCH-LONG-GAP-REFERENCE",
    "M-LAYER-BRANCH-LONG-GAP-READ-CREDIT", "M-LAYER-BRANCH-LONG-GAP-MIRROR",
    "M-RESTORE-PRESSURE-REFERENCE", "M-RESTORE-PRESSURE-MIRROR", "M-RESTORE-PRESSURE-FIXED-RING",
    "M-RESTORE-PRESSURE-VICTIM-TRACE", "M-RESTORE-PRESSURE-MIRROR-FIRST",
    "M-RESTORE-HELDOUT-REFERENCE", "M-RESTORE-HELDOUT-FIXED-RING", "M-RESTORE-HELDOUT-MIRROR",
    "M-RESTORE-HELDOUT-ADMISSION-COMMIT",
    "M-RESTORE-HELDOUT-FIXED-WIRE", "M-RESTORE-HELDOUT-WINDOW-WIRE",
)
JOINT_ENDPOINT_PROFILES = (
    *PUBLICATION_PROFILES, *SIBLING_PROFILES,
    "M-JOINT-ENDPOINTS-76", "M-JOINT-ENDPOINTS-86", "M-JOINT-ENDPOINTS-86-TAIL",
    "M-JOINT-EDIT-DISCOVERY", "M-JOINT-EDIT-GRID4K", "M-JOINT-EDIT-LONG-GAP", "M-JOINT-EDIT-LONG-GAP-76",
    "M-HELDOUT-PHASE-86", "M-HELDOUT-PHASE-FINISH",
)
WEKA_HQ_STATIC_PROFILES = ("M-MIX8-HQ-HOST-STATIC", "M-MIX8-HQ-HOST-BALANCED")
HQ_SERVING_PROFILES = NATURAL_PREFILL_PROFILES + WEKA_HQ_STATIC_PROFILES + JOINT_ENDPOINT_PROFILES
from cpu_policy import CPU_PRESETS, CPU_CODEC_POLICIES, preset_device, validate_plan_cpu
from encode_placement.entry import validate_scope as validate_encode_scope


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def merged(a, b):
    a = copy.deepcopy(a)
    for key, val in b.items():
        a[key] = merged(a[key], val) if isinstance(val, dict) and isinstance(a.get(key), dict) else copy.deepcopy(val)
    return a


def profile(name):
    data = read(BENCH / "profiles.json")
    if name not in data["profiles"]:
        raise ValueError("unknown profile " + name)
    def selected(key, seen):
        if key in seen:
            raise ValueError("profile inheritance cycle")
        p = data["profiles"][key]
        base = selected(p["extends"], seen | {key}) if "extends" in p else {}
        return merged(base, {k: v for k, v in p.items() if k != "extends"})
    p = merged(data["defaults"], selected(name, set()))
    for key in ("compressed_host_gb", "native_host_gb"):
        if type(p[key]) is not int or p[key] <= 0:
            raise ValueError(f"{key} must be a positive integer accepted by SGLang --hicache-size")
    if p["workload"]["kind"] != "short":
        p["workload"] = merged(data["workload_defaults"], p["workload"])
    p["profile"] = name
    chunk = p.get("chunked_prefill_size", 4096)
    if type(chunk) is not int or chunk <= 0 or chunk % 256 or chunk > min(p["hbm_tokens"], p["context_length"]):
        raise ValueError("chunked_prefill_size must be a positive multiple of 256 within HBM/context limits")
    p["chunked_prefill_size"] = chunk
    if p["placement"] != "host_and_ssd":
        raise ValueError("main profiles require compressed Host and SSD")
    if not 0 < p["ssd_low_gib"] < p["ssd_high_gib"] < p["ssd_cap_gib"]:
        raise ValueError("invalid SSD watermarks")
    if p["workload"]["total_s"] + p["quiescence_timeout"] + 35 >= p["hard_seconds"]:
        raise ValueError("workload leaves no startup and cleanup budget")
    return p


def bundle_files():
    return sorted(p for p in BENCH.rglob("*") if p.is_file() and
                  (p.suffix in (".py", ".json", ".md", ".sh", ".patch") or
                   (p.parent == BENCH / "cpu_codec" and p.name in ("rev3_int4_simd.cpp", "libcpu_int4.so")) or
                   (p.parent == BENCH / "natural_pressure" and p.name == "libservice_hq.so") or
                   p == BENCH / "interference_micro" / "heavy_cpu_hq.cpp") and
                  "__pycache__" not in p.parts and "runs" not in p.parts and
                  p.name not in ("deployment.json", "qualification.json"))


def bundle_manifest():
    entries = {str(p.relative_to(ROOT)): sha(p) for p in bundle_files()}
    raw = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    return {"schema": "osdi_bench_bundle_v1", "bundle_sha256": hashlib.sha256(raw).hexdigest(), "files": entries}


def verify_deployment():
    expected = read(BENCH / "deployment.json")
    actual = bundle_manifest()
    if expected.get("bundle_sha256") != actual["bundle_sha256"] or expected.get("files") != actual["files"]:
        raise ValueError("benchmark source/config drift: sync the canonical local bench directory before launch")
    return actual


def validate_restore_scope(policy, profile_name, modes, timing, checkpoint, pool, hold, scratch, provenance, common):
    """The static GPU-credit control retains the original MIX Host budgets."""
    if policy == "cpu_optimized":
        if (profile_name not in ("S-H", "S-S", "M-S-T2", "M-MIX8-T2", "M-MIX16-T2", "M-CPU-DECODE-T2", "M-CPU-DECODE-T2-P90", "M-PLACEMENT-T2", *HQ_SERVING_PROFILES) or
                checkpoint != "strong_legal" or hold != "off" or scratch is not None or provenance != "off" or
                common.get("host_total_mb") != 24576 or common.get("restore_mb") != 1408 or
                common.get("mamba_cache") is not None):
            raise ValueError("CPU optimized restore requires a qualified Host/SSD profile, strong_legal, hold off, no scratch/provenance, automatic states and original Host budgets")
        return
    if policy != "encoded_credit_gpu1792":
        return
    if (list(modes) != ["GG"] or
            (profile_name, timing) not in (("M-MIX8-T2", "late"), ("M-MIX16-T2", "late")) or
            checkpoint != "strong_legal" or pool != "on" or hold != "off" or
            scratch is not None or provenance != "off" or common.get("host_total_mb") != 24576 or
            common.get("restore_mb") != 1408 or common.get("raw_pool_mb") != 2048):
        raise ValueError("GPU1792 control requires single GG, MIX late, strong_legal, pool on, hold off, no scratch/provenance, and original Host budgets")


def make_plan(name, modes, tag=None, gpu=0, checkpoint_policy="strong_legal", restore_policy="encoded_credit", pool_observer="off", hold_policy="off", prefetch_timing="legacy", gg_pack_scratch=None, provenance_observer="off", cpu_codec_policy="baseline", cpu_preset="baseline8", encode_placement="default", placement_policy="off"):
    if cpu_codec_policy not in CPU_CODEC_POLICIES or cpu_preset not in CPU_PRESETS:
        raise ValueError("unsupported CPU codec policy or preset")
    if cpu_preset != "baseline8" and len(modes) != 1:
        raise ValueError("expanded CPU presets require exactly one arm")
    if prefetch_timing not in ("legacy", "early", "late", "late_lookahead"):
        raise ValueError("invalid prefetch timing")
    if prefetch_timing != "legacy" and (name not in ("M-S-T2", "M-S-T2-NEXT", "M-MIX8-T2", "M-MIX16-T2", "M-CPU-DECODE-T2", "M-CPU-DECODE-T2-P90", "M-PLACEMENT-T2", *HQ_SERVING_PROFILES) or (name in ("M-MIX8-T2", "M-MIX16-T2", "M-CPU-DECODE-T2", "M-CPU-DECODE-T2-P90", "M-PLACEMENT-T2", *HQ_SERVING_PROFILES) and prefetch_timing != "late") or pool_observer != "on" or hold_policy != "off" or checkpoint_policy != "strong_legal"):
        raise ValueError("timing experiment requires M-S-T2, pool on, hold off, strong_legal")
    import sys
    sys.path.insert(0, str(BENCH))
    from capacity import estimate, scheduler_capacity
    if hold_policy not in ("off", "on"):
        raise ValueError("hold_policy must be off or on")
    if hold_policy == "on" and (pool_observer != "on" or checkpoint_policy != "strong_legal" or name not in ("M-H-T2", "M-S-T2")):
        raise ValueError("hold on requires M-H-T2/M-S-T2, pool observer on, strong_legal")
    if pool_observer not in ("off", "on"):
        raise ValueError("pool_observer must be off or on")
    if pool_observer == "on" and checkpoint_policy != "strong_legal":
        raise ValueError("pool observer requires strong_legal")
    if restore_policy not in ("a3", "encoded_credit", "encoded_credit_gpu1792", "cpu_optimized"):
        raise ValueError("restore_policy must be a3, encoded_credit, encoded_credit_gpu1792 or cpu_optimized")
    if checkpoint_policy not in ("guard", "strong_legal"):
        raise ValueError("checkpoint_policy must be guard or strong_legal")
    p, site = profile(name), read(BENCH / "site.json")
    if cpu_preset != "baseline8":
        p["cpu_workers"] = 4
        p["cpu_total_threads"] = CPU_PRESETS[cpu_preset]["threads"]
    modes = [x.strip().upper() for x in modes]
    validate_encode_scope(encode_placement,modes,restore_policy,cpu_codec_policy,gg_pack_scratch)
    if placement_policy not in ('off','observe','resource_temporal','opportunistic_temporal'):
        raise ValueError('unsupported placement policy')
    if placement_policy != 'off':
        if (len(modes)!=1 or modes[0] not in ('GG','CG') or
                name not in ('S-S','M-MIX8-T2','M-PLACEMENT-T2', *HQ_SERVING_PROFILES) or
                cpu_codec_policy!='optimized' or cpu_preset!='local24' or restore_policy!='cpu_optimized' or
                checkpoint_policy!='strong_legal' or hold_policy!='off' or gg_pack_scratch is not None or
                provenance_observer!='off' or encode_placement not in ('default','cpu_temporal')):
            raise ValueError('placement research requires one GG/CG arm, frozen strong CPU, original budgets and common legal checkpoint')
        if placement_policy in ('resource_temporal','opportunistic_temporal') and (modes!=['GG'] or encode_placement!='default'):
            raise ValueError('resource temporal routing requires GG/default')
    if name=='M-PLACEMENT-T2' and placement_policy=='off':
        raise ValueError('placement workload requires common lifecycle observation and source-snapshot correction')
    if name in HQ_SERVING_PROFILES:
        expected_pool_mb = 4096 if name == "M-NATURAL-STREAM-24K-T4" else 2048
        expected_chunk = 32768 if name.endswith("-32K-T2") else 16384
        if name in (*PUBLICATION_PROFILES, *SIBLING_PROFILES, *WEKA_HQ_STATIC_PROFILES, "M-JOINT-EDIT-GRID4K", "M-JOINT-EDIT-LONG-GAP", "M-JOINT-EDIT-LONG-GAP-76",
                    "M-HELDOUT-PHASE-86", "M-HELDOUT-PHASE-FINISH"):
            expected_chunk = 4096
        if p.get("host_kv_percent_by_mode") and any(mode not in p["host_kv_percent_by_mode"] for mode in modes):
            raise ValueError("static Host profile requires a frozen partition for the selected mode")
        native_control = name == "M-NATURAL-STREAM-24K-HOST-STATIC" and modes == ["NATIVE_RAW"]
        if (placement_policy != ("off" if native_control else "observe") or encode_placement != "default" or
                len(modes) != 1 or (not native_control and modes[0] not in ("GG", "CG")) or
                cpu_codec_policy != "optimized" or cpu_preset != "local24" or
                restore_policy != "cpu_optimized" or checkpoint_policy != "strong_legal" or
                prefetch_timing != "late" or pool_observer != "on" or hold_policy != "off" or
                gg_pack_scratch is not None or provenance_observer != "off" or
                p["mamba_cache"] is not None or p["raw_pool_mb"] != expected_pool_mb or
                p["host_total_mb"] != 24576 or p["restore_mb"] != 1408 or
                p["chunked_prefill_size"] != expected_chunk):
            raise ValueError("natural prefill requires one static GG/CG arm, observe/default, strong CPU, late, legal checkpoints, pool on, hold off, automatic states and fixed budgets/chunk")
    validate_restore_scope(restore_policy,name,modes,prefetch_timing,checkpoint_policy,
                           pool_observer,hold_policy,gg_pack_scratch,provenance_observer,p)
    if provenance_observer not in ("off", "on"):
        raise ValueError("invalid provenance observer mode")
    if provenance_observer == "on" and (name != "M-S-T2-NEXT" or modes != ["GG"] or prefetch_timing != "late" or checkpoint_policy != "strong_legal" or restore_policy != "encoded_credit" or pool_observer != "on" or hold_policy != "off" or gg_pack_scratch is not None):
        raise ValueError("provenance observer requires NEXT single GG, late, strong/encoded, pool on, hold off and default scratch")
    if name == "M-S-T2-NEXT" and (modes != ["GG"] or prefetch_timing != "late" or checkpoint_policy != "strong_legal" or restore_policy != "encoded_credit" or pool_observer != "on" or hold_policy != "off" or gg_pack_scratch is not None):
        raise ValueError("natural continuation diagnostic requires single GG, late, strong_legal, encoded_credit, pool on, hold off and frozen default scratch")
    if gg_pack_scratch is not None:
        if gg_pack_scratch not in ("observe", "ordered"):
            raise ValueError("invalid GG scratch policy")
        if modes != ["GG"] or (name, prefetch_timing) not in (("S-S", "legacy"), ("M-S-T2", "late")) or checkpoint_policy != "strong_legal" or restore_policy != "encoded_credit" or hold_policy != "off":
            raise ValueError("GG scratch requires a single GG arm, S-S legacy or M-S-T2 late, strong_legal, encoded_credit and hold off")
    if not modes or any(x not in MODES for x in modes) or len(set(modes)) != len(modes):
        raise ValueError("modes must be distinct NATIVE_RAW,GG,CG,CC")
    if p["workload"].get("qa") is True and (len(modes) != 2 or set(modes) != {"GG", "NATIVE_RAW"}):
        raise ValueError("QA profiles require exactly GG and NATIVE_RAW together")
    if p["workload"].get("teacher_forced") is True and (len(modes) != 2 or set(modes) != {"GG", "NATIVE_RAW"}):
        raise ValueError("teacher-forced profiles require exactly GG and NATIVE_RAW together")
    if len(modes) > p["max_parallel_arms"]:
        raise ValueError(f"{name} supports at most {p['max_parallel_arms']} concurrent arms; run sequentially with the same trace")
    tag = tag or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,60}", tag):
        raise ValueError("invalid run tag")
    pair_id = f"osdi-pair-{name.lower()}-{tag}"
    arms = []
    for i, mode in enumerate(modes):
        device = preset_device(site["devices"][gpu if len(modes) == 1 else i], cpu_preset)
        host_gb = p["native_host_gb"] if mode == "NATIVE_RAW" else p["compressed_host_gb"]
        host_kv_percent = p.get("host_kv_percent_by_mode", {}).get(mode)
        capacity = estimate(p["hbm_tokens"], p["mamba_cache"], host_gb, mode, p["raw_pool_mb"],
                            p["restore_mb"], host_kv_percent=host_kv_percent)
        charge = capacity["required_total_bytes"]
        if charge is None:
            charge = capacity["host_budget_upper_bound_bytes"]
        if charge > p["host_total_mb"] * 1024**2:
            raise ValueError("Host allocation estimate exceeds the physical cap")
        arm = {**device, "mode": mode, "run_id": f"osdi-{name.lower()}-{tag}-{mode.lower()}-g{device['gpu_index']}",
               "host_gb": host_gb, "port": site["port_base"] + device["gpu_index"], "capacity_estimate": capacity}
        if host_kv_percent is not None:
            arm["host_kv_percent"] = host_kv_percent
        arms.append(arm)
    workload = copy.deepcopy(p["workload"])
    workload.update(pair_id=pair_id, pair_members=[a["run_id"] for a in arms], profile=name,
                    coverage_tier=p["coverage_tier"])
    if workload.get("qa") is True:
        workload["qa_root"] = site["remote_root"]
    common = {k: v for k, v in p.items() if k not in ("workload", "compressed_host_gb", "native_host_gb", "host_kv_percent_by_mode")}
    short = workload["kind"] == "short"
    concurrency = {
        "declared_source_root_count": None if short else workload["target_count"] + workload.get("pressure_count", 0),
        "http_inflight_cap": 1 if short else workload["inflight_cap"],
        "warm_http_inflight_cap": 1 if short else workload.get("warm_inflight_cap", workload["inflight_cap"]),
        "http_phases": [{"label": x["label"], "seconds": x["seconds"], "inflight_cap": x["inflight_cap"]}
                        for x in workload.get("phases", [])],
        "scheduler": scheduler_capacity(p["hbm_tokens"], p["mamba_cache"], p["max_running"]),
        "note": "HTTP caps include queued parent/child requests. They are not GPU execution or scheduler running counts.",
    }
    result = {**({"placement_policy":placement_policy} if placement_policy!="off" else {}), **({"encode_placement":encode_placement} if encode_placement!="default" else {}), **({"cpu_codec_policy": cpu_codec_policy} if cpu_codec_policy != "baseline" else {}), **({"cpu_preset": cpu_preset} if cpu_preset != "baseline8" else {}), **({"provenance_observer": "on"} if provenance_observer == "on" else {}), **({"gg_pack_scratch": gg_pack_scratch} if gg_pack_scratch is not None else {}), "schema": "osdi_bench_plan_v1", "pair_id": pair_id, "checkpoint_policy": checkpoint_policy, "restore_policy": restore_policy, "pool_observer": pool_observer, "hold_policy": hold_policy, "prefetch_timing": prefetch_timing,
            "common": common, "arms": arms,
            "workload": workload, "concurrency": concurrency, "site": site, "bundle": bundle_manifest(),
            "budget_note": "Host is cache backing plus explicit capture/restore reservations. SSD cap is monitored, not a filesystem hard quota; any observed breach invalidates the run.",
            "performance_note": "Coverage does not require positive compression speedup. Negative results and unfinished requests are retained."}

    validate_plan_cpu(result)
    return result
