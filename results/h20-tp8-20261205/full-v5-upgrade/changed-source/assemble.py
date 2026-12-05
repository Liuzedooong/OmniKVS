"""Materialize a frozen worker and write its live launch receipts."""
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

from osdi_tp8_geometry import HOST_KV_PERCENT, require
from h20_rolling_policy import RAW_POOL_MIB, RESTORE_POOL_MIB

HERE = Path(__file__).resolve().parent
SITE = "env/sglang/lib/python3.12/site-packages"
IMAGE = "nvcr.io/nvidia/pytorch@sha256:f3b4a33fd60d5e0358287bb44d57e91eda45e8f1681fef1bfd6c969371417130"
RUN = "/run/osdi"
ENGINE = f"/work/{SITE}"
PACKAGE = "/opt/osdi"
ORIGINS = {
    "raw": "d143e938eac22f3460c75063db6e7ab677ae9a156b5cdb47c4776f1676d92265",
    "naive": "dec47f82cc629699402f162b882e95e20338009578647c1e3e5bfee031720cc4",
    "strong-gg": "683529fd2de322f1d51b9109188a5b5db42c0654130de61224a0ebdfc01d1592",
    "full": "ac16ecfaad656c7f38b37fa814d42d40244e0e69bcc5a38ef4ed38dfdaadccbb",
}
BACKENDS = ("attention_backend", "prefill_attention_backend", "decode_attention_backend",
            "linear_attn_backend", "linear_attn_prefill_backend", "linear_attn_decode_backend", "mamba_backend")
BACKEND_EXPECTATIONS = {k: ("flashinfer" if k in {"linear_attn_prefill_backend", "linear_attn_decode_backend"} else "triton") for k in BACKENDS}
REPLAY_ENV = {"GPU_TIMING": "1", "OSDI_PRIVATE_TRITON_MODE": "cold",
              "OSDI_TP8_REPLAY_PREFILL_ONLY": "1", "OSDI_TP_STORAGE_PROFILE_VOTES": "0",
              "OSDI_TP8_SHARED_NUMERICS": "0", "OSDI_DECODE_PAGE_EPOCHS": ""}
PREFETCH = {"raw": "late", "naive": "early", "strong-gg": "early", "full": "early"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def release_signature():
    files = [*HERE.glob("*.py"), HERE / "Dockerfile", HERE / "vendor/seal.json",
             *HERE.glob("config/*"), *HERE.joinpath("backend-study/fa3-flashinfer").glob("*.py"), *HERE.joinpath("runtime").rglob("*")]
    return hashlib.sha256(json.dumps(
        [(str(path.relative_to(HERE)), digest(path)) for path in sorted(files) if path.is_file()],
        separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def extract(archive, target, prefixes):
    with tarfile.open(archive) as source:
        for member in source:
            parts = Path(member.name).parts
            if not parts or parts[0] not in prefixes:
                continue
            require(member.isfile() and ".." not in parts and not Path(member.name).is_absolute(),
                    f"invalid worker archive member {member.name}")
            file = target / member.name
            file.parent.mkdir(parents=True, exist_ok=True)
            with source.extractfile(member) as entry, file.open("wb") as out:
                shutil.copyfileobj(entry, out)


def stage_environment(work, profile, budget, arm, cpus, independent):
    path = HERE / "runtime/arms" / arm / "environment.json"
    env = json.loads(path.read_text())
    for path in env["PYTHONPATH"].split(":"):
        if path not in {PACKAGE, ENGINE}:
            require(path.startswith("/work/") and (work / path[6:]).is_dir(), f"missing Python path {path}")
    threads = profile["cpu_threads_per_rank"]
    require(len(cpus) >= 8 * threads + 2, "need disjoint codec CPU sets and at least two foreground CPUs")
    codec = cpus[-8 * threads:]
    fmt = lambda group: ",".join(map(str, group))
    env.update(
        HOME=RUN, HF_HOME=f"{RUN}/hf", TRITON_CACHE_DIR=f"{RUN}/triton",
        OSDI_PRIVATE_TRITON_MODE="cold", OSDI_TP_STORAGE_SIZE="8", GPU_TIMING="1",
        OSDI_WEKA_RIDS="[]",
        OSDI_HOST_CAP_MIB=str(profile["host_cap_mib_per_rank"]),
        OSDI_SSD_CAP_GIB=str(profile["ssd_gib"]), OSDI_SSD_HIGH_GIB=str(profile["ssd_gib"] * 5 // 6),
        OSDI_SSD_LOW_GIB=str(profile["ssd_gib"] * 2 // 3),
        OSDI_RESTORE_WAVE_MIB=str(budget["restore_wave_mib"]),
        OSDI_RESTORE_CREDIT_MIB=str(budget["restore_credit_mib"]),
        OSDI_TP_STORAGE_GG_SLAB_MIB=str(budget["slab_mib"]),
        OSDI_TP_STORAGE_GRAPH_MIB=str(budget["private_graph_mib"]),
        OSDI_MISSING_DECODE_GRAPH_EXTRA_BYTES=str(budget["private_graph_mib"] * 2**20),
        REV15_HOST_TOTAL_MB=str(profile["host_cap_mib_per_rank"]),
        REV15_RAW_POOL_MB=str(RAW_POOL_MIB if arm in {"full", "strong-gg"} else 1024),
        REV9_RESTORE_MB=str(RESTORE_POOL_MIB if arm in {"full", "strong-gg"} else 704),
        REV15_RESTORE_GPU_CREDIT_MB=str(budget["restore_credit_mib"]),
        OSDI_HOST_KV_PERCENT=str(HOST_KV_PERCENT[arm]),
        REV15_CPU_TOTAL_THREADS=str(threads), REV2_CODEC_THREADS=str(threads),
        REV15_CPU_WORKERS="2", REV15_COMPUTE_CPUS=fmt(cpus[:-8 * threads]),
        REV15_CODEC_CPUS=fmt(codec),
        OSDI_TP_STORAGE_CODEC_CPUSETS=";".join(fmt(codec[i * threads:(i + 1) * threads]) for i in range(8)),
        OSDI_TP8_PROFILE=f"{RUN}/profile.json",
    )
    require(env.get("OSDI_PREFETCH_TIMING") == PREFETCH[arm]
            and env.get("OSDI_TP2_ONE_BLOCKED_HEAD_BYPASS", "0") == str(int(arm == "full"))
            and env.get("OSDI_PLAIN_NATIVE_HICHQ4", "0") == str(int(arm == "naive"))
            and env.get("REV15_MODE") == ("GG" if arm in {"strong-gg", "full"} else "NATIVE_RAW"),
            f"frozen worker policy changed for {arm}")
    if arm == "full":
        env.update(OSDI_FULL_HISTORY_TP_SIZE="8", OSDI_TP2_USE_WORK_INCUMBENT="1",
                   OSDI_TP2_REPAIR_QUALIFICATION_REQUIRED="0")
        if independent:
            env.update(OSDI_CEILING_DIRECT_VIEW="0", OSDI_PACKED_FRAME_RETENTION="0",
                       OSDI_STRICT_MULTI_SHARE="0", OSDI_STRICT_STEP_READ_PLAN="0",
                       OSDI_JOIN_READY_HISTORY_VIEW="0", OSDI_STRICT_PARTIAL_SHARED_RANGE="0",
                       OSDI_STRICT_PARTIAL_NATIVE_PAGES="0", OSDI_ONLINE_COHORT_RULE="off",
                       OSDI_TP8_INDEPENDENT_REFERENCE="1")
    if arm == "full":
        env.pop("OSDI_SLAB_ROLLING_MAX_TOKENS", None)
        env.pop("OSDI_ROLLING_MAX_STEP_RATIO", None)
        env.update(OSDI_FULL_V2="1", OSDI_BACKFILL_NS="16000000000",
                   OSDI_HOLD_S="12", OSDI_MAX_HOLD_S="12",
                   OSDI_ROLLING_MAX_EXTRA_S="6.0", OSDI_ROLLING_MAX_OUTPUT_TOKENS="256",
                   OSDI_ROLLING_EAGER_FIXED_S="0.075", OSDI_ROLLING_MAX_EAGER_WALL_S="1.5",
                   OSDI_ROLLING_MAX_BATCH_EXTRA_S="2.5",
                   OSDI_HEAD_HOT_CACHE_TOKENS="16384",
                   OSDI_HEAD_MAX_WAIT_S="6", OSDI_HEAD_MAX_BYPASSES="1",
                   OSDI_BYPASS_MAX_UNCACHED_TOKENS="32768", OSDI_BYPASS_MAX_INPUT_TOKENS="49152",
                   OSDI_BYPASS_MAX_OUTPUT_TOKENS="512",
                   OSDI_FULL_V5_BOUNDARY_MAMBA="1",
                   OSDI_FULL_V5_PREFETCH_PERCENT="39",
                   OSDI_FULL_V5_PREFETCH_HEAD_PERCENT="65")
    if arm in {"full", "strong-gg"}:
        env.update(OSDI_PLACEMENT_OBSERVATION="timing", OSDI_H20_TIMING_DIR=RUN,
                   OSDI_H20_STORAGE_DIAGNOSTIC="1")
    if "OSDI_CPU_AFFINITY_MANIFEST" in env:
        affinity = json.loads(env["OSDI_CPU_AFFINITY_MANIFEST"])
        affinity["upstream_template_cpu_partition_by_rank"] = affinity["cpu_partition_by_rank"]
        affinity.update(cpu_partition_by_rank=[fmt(codec[i * threads:(i + 1) * threads]) for i in range(8)],
                        default_total_threads=threads, allowed_total_threads=[threads],
                        preset="h20-tp8-runtime", cpu_presets=["h20-tp8-runtime"],
                        runtime_partition_source="OSDI_TP_STORAGE_CODEC_CPUSETS")
        env["OSDI_CPU_AFFINITY_MANIFEST"] = json.dumps(affinity, separators=(",", ":"))
    # Update the source seals used by the active installation hooks.
    def reseal(values):
        if isinstance(values, list):
            return [reseal(x) for x in values]
        if not isinstance(values, dict):
            return values
        result = {k: reseal(v) for k, v in values.items()}
        for key in ("target", "container_target", "helper_target", "library_target", "wrapper_target"):
            path = result.get(key, "")
            if not isinstance(path, str) or not path.startswith("/work/"):
                continue
            deployed = work / path[6:]
            if deployed.is_file():
                fields = {"target": ("effective_sha256", "sha256"), "container_target": ("effective_sha256",),
                          "helper_target": ("helper_sha256",), "library_target": ("library_sha256",),
                          "wrapper_target": ("wrapper_sha256",)}[key]
                for field in fields:
                    if isinstance(result.get(field), str):
                        result[field] = digest(deployed)
            elif deployed.is_dir() and isinstance(result.get("sha256"), dict):
                for name in result["sha256"].keys():
                    if (deployed / name).is_file():
                        result["sha256"][name] = digest(deployed / name)
        return result
    for key, value in tuple(env.items()):
        if key.endswith("_MANIFEST") and value.startswith("{"):
            env[key] = json.dumps(reseal(json.loads(value)), separators=(",", ":"))
    if "OSDI_RESTORE_EXPECTED_TARGET" in env:
        env["OSDI_RESTORE_EXPECTED_SHA"] = digest(work / env["OSDI_RESTORE_EXPECTED_TARGET"][6:])
    env["OSDI_TP_STORAGE_MODULE_SHA256"] = digest(work / env["OSDI_TP_STORAGE_MODULE_DIR"][6:] / "tp2_storage.py")
    return env


def server_args(profile, port):
    command = json.loads((HERE / "runtime/server-args.json").read_text())
    changes = {
        "--served-model-name": "Qwen/Qwen3.5-122B-A10B",
        "--port": port, "--tp-size": 8, "--max-mamba-cache-size": profile["recurrent_slots"],
        "--context-length": profile["context"], "--max-total-tokens": profile["native_slots"],
        "--max-running-requests": profile["max_running_requests"], "--chunked-prefill-size": 4096,
        "--hicache-size": profile["host_pool_arg_gb_per_rank"],
        "--cuda-graph-max-bs-decode": profile["max_running_requests"], "--export-metrics-to-file-dir": f"{RUN}/metrics",
    }
    for name, value in changes.items():
        command[command.index(name) + 1] = str(value)
    i = command.index("--hicache-storage-backend-extra-config") + 1
    storage = json.loads(command[i])
    storage.update(l3_cleaner_high_watermark=profile["ssd_gib"] * 5 // 6,
                   l3_cleaner_low_watermark=profile["ssd_gib"] * 2 // 3)
    command[i] = json.dumps(storage)
    from backend_integration import update_server_args
    return update_server_args(command)


def materialize(destination, arm, profile, budget, cpus, port, independent=False, *, replay=False):
    destination.mkdir(parents=True, exist_ok=False)
    seal = json.loads((HERE / "vendor/seal.json").read_text())
    archive = HERE / "vendor/sglang-runtime.tar.gz"
    require(digest(archive) == seal["engine_sha256"] and seal["origins"] == ORIGINS,
            "pinned engine snapshot or worker origins changed")
    work = destination / "work"
    work.mkdir()
    extract(archive, destination, {"engine"})
    engine = work / SITE
    engine.parent.mkdir(parents=True)
    (destination / "engine").rename(engine)
    shutil.copytree(HERE / "runtime/shared", work, dirs_exist_ok=True)
    shutil.copytree(HERE / "runtime/arms" / arm / "overlay", work, dirs_exist_ok=True)
    from backend_integration import patch_materialized
    patch_materialized(work, arm, destination)
    env = stage_environment(work, profile, budget, arm, cpus, independent)
    env.update(SGLANG_USE_SGL_FA3_KERNEL="1", OSDI_BACKEND_STUDY_PRIVATE_FA3="1",
               OSDI_BACKEND_STUDY_EVENTS=f"{RUN}/residency.jsonl",
               PYTHONPATH="/work/worker/backend-study:/opt/sglang-0521/lib/python3.12/site-packages/nvidia_cutlass_dsl/dsl_packages:" + env["PYTHONPATH"])
    if replay:
        env.update(REPLAY_ENV)
    args = server_args(profile, port)
    write_json(destination / "profile.json", profile)
    write_json(destination / "command.json", {"env": env, "args": args})
    deployed = {str(p.relative_to(work)): digest(p) for p in work.rglob("*") if p.is_file()}
    provenance = {}
    if arm == "full":
        source = HERE / "vendor/full-v3-mounts.json"
        require(digest(source) == seal["full_origin_files_sha256"], "Full source inventory changed")
        origin = json.loads(source.read_bytes())
        require(origin["worker_sha256"] == ORIGINS[arm] and len(origin["files"]) == 108
                and origin["files"].keys() <= deployed.keys(), "incomplete Full v3 source mounts")
        provenance = {"source_file_count": len(origin["files"]),
                      "source_files_sha256": seal["full_origin_files_sha256"],
                      "adapted_files": sorted(p for p, h in origin["files"].items() if deployed[p] != h)}
    write_json(destination / "mounts.json", dict(
        source_worker=ORIGINS[arm], engine=seal["sglang_commit"], effective=deployed,
        arm=arm, independent=independent, **provenance))
    return args, env
