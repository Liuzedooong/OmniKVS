"""Explicit server launch; no chain of version-specific string patches."""
import json
from pathlib import Path
import re
import shlex


def build_launch(a):
    root = Path(a.root)
    chunk = getattr(a, "chunked_prefill_size", 4096)
    if type(chunk) is not int or chunk <= 0 or chunk % 256 or chunk > min(a.hbm_tokens, a.context_length):
        raise ValueError("invalid chunked prefill size")
    rel = Path(a.backend_snapshot).resolve().relative_to(root)
    for value in (a.compute_cpus, a.codec_cpus):
        if not re.fullmatch(r"[0-9,-]+", value):
            raise ValueError("invalid CPU affinity")
    out = "/work/analysis/" + a.run_id
    pair = "/work/analysis/" + a.pair_id
    backend = {"backend_name": "rev2_raw_nixl", "module_path": "rev2_raw_nixl",
               "class_name": "Rev2RawNixl", "interface_v1": True,
               "use_direct_io": True, "l3_cleaner_enabled": True,
               "l3_cleaner_high_watermark": 100 * a.ssd_high_gib / a.ssd_cap_gib,
               "l3_cleaner_low_watermark": 100 * a.ssd_low_gib / a.ssd_cap_gib}
    env = {
        "HOME": "/work", "HF_HOME": "/work/cache/huggingface", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": f"/work/analysis/{a.run_id}/launch-sources/bench/observability:/work/analysis/{a.run_id}/launch-sources/bench/checkpoint:/work/{rel}/host_override_v15:/work/{rel}",
        "OMP_NUM_THREADS": "8", "OMP_WAIT_POLICY": "PASSIVE",
        # Pin the previously observed default; otherwise an inherited override
        # silently changes the state-slot ratio and resolved running ceiling.
        "SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK": "0",
        "TRITON_CACHE_DIR": f"/work/cache/rev15-gpu{a.gpu_index}/triton",
        "OSDI_RESTORE_POLICY": a.restore_policy, "OSDI_RESTORE_EXPECTED_SHA": a.restore_effective_sha,
        "OSDI_RESTORE_EXPECTED_TARGET": f"/work/{rel}/rev15_restore.py",
        "REV15_MODE": a.mode, "REV15_HOST_TOTAL_MB": a.host_total_mb,
        "REV15_RAW_POOL_MB": a.raw_pool_mb, "REV15_CPU_WORKERS": a.cpu_workers,
        "REV15_CPU_TOTAL_THREADS": a.cpu_total_threads,
        "REV15_COMPUTE_CPUS": a.compute_cpus, "REV15_CODEC_CPUS": a.codec_cpus,
        "REV15_QUIESCENCE_PATH": out + "/quiescence.jsonl", "REV15_TRACE": out + "/host-compression.jsonl",
        "REV9_RESTORE_MB": a.restore_mb,
        "REV5_MODE_CONTROL": out + "/mode-control.json", "REV3_HOST_TRACE": out + "/host-compression.jsonl",
        "REV2_CODEC_THREADS": 8, "REV2_CODEC_ARENA_MIB": 640, "REV2_CODEC_COMPONENTS": "k,v,temporal,conv",
        "REV2_CODEC_MATH": "reciprocal", "REV2_HETERO_GPU_MIB": 16384,
        "REV2_HETERO_ENCODE_ROWS": 8, "REV2_HETERO_DECODE_BLOCK": 4096,
        "REV2_CODEC_TRACE": out + "/codec.jsonl", "REV2_HETERO_TRACE": out + "/hetero.jsonl",
        "REV2_ENDPOINT_TRACE": out + "/endpoint-guard.jsonl",
        "SGLANG_HICACHE_NIXL_BACKEND_PLUGIN": "POSIX", "SGLANG_HICACHE_NIXL_BACKEND_STORAGE_DIR": "/ssd/cache",
        "E1_TRACE_RECOMPUTE": 0, "E1_TRACE_RESET_BACKLOG": 1, "E1_CONTEXT_NIXL_TRACE": out + "/transfers.jsonl",
        "REV16_METRICS_PATH": out + "/rev16-metrics.jsonl", "REV17_TRACE": out + "/rev17-telemetry.jsonl",
        "REV18_SSD_TRACE": out + "/rev18-ssd.jsonl", "REV19_SCHED_TRACE": out + "/rev19-scheduler.jsonl",
        "REV19_PLAN": out + "/workload-plan.json", "REV19_EVENTS": out + "/workload-events.jsonl",
        "REV19_WARM_READY": pair + "/workload-barrier/warm-ready-" + a.run_id + ".json",
        "OSDI_SSD_HIGH_GIB": a.ssd_high_gib, "OSDI_SSD_LOW_GIB": a.ssd_low_gib,
        "OSDI_SSD_CAP_GIB": a.ssd_cap_gib, "OSDI_WORKLOAD_KIND": a.workload_kind,
    }
    if a.restore_policy == "encoded_credit_gpu1792" or (a.restore_policy == "cpu_optimized" and a.mode in ("GG", "CG")):
        env["REV15_RESTORE_GPU_CREDIT_MB"] = "1792"
    if a.restore_policy == "cpu_optimized":
        env["REV15_CC_RESTORE_PARALLEL"] = "1" if a.mode == "CC" else "0"
        env["OSDI_CPU_RESTORE_WORKER_MANIFEST"] = a.cpu_restore_worker_manifest
    if getattr(a,"cpu_preset","baseline8") != "baseline8":
        env["OSDI_CPU_AFFINITY_MANIFEST"] = a.cpu_affinity_manifest
    if getattr(a,"placement_policy","off") != "off":
        env["OSDI_PLACEMENT_POLICY"] = a.placement_policy
        env["OSDI_PLACEMENT_STATIC"] = getattr(a,"encode_placement","default")
        env["REV15_ENCODE_PLACEMENT"] = getattr(a,"encode_placement","default")
        env["OSDI_PLACEMENT_POLICY_MANIFEST"] = a.placement_policy_manifest
        env["OSDI_PLACEMENT_TRACE"] = out + "/placement-policy.jsonl"
        env["PYTHONPATH"] += f":/work/analysis/{a.run_id}/launch-sources/bench/placement_policy"
    elif getattr(a,"encode_placement","default") != "default":
        env["REV15_ENCODE_PLACEMENT"] = a.encode_placement
        env["OSDI_ENCODE_PLACEMENT_MANIFEST"] = a.encode_placement_manifest
        env["PYTHONPATH"] += f":/work/analysis/{a.run_id}/launch-sources/bench/encode_placement"
    if getattr(a, "host_kv_percent", None) is not None:
        env["OSDI_HOST_KV_PERCENT"] = a.host_kv_percent
    if getattr(a, "publish_order", None):
        if a.publish_order not in ("observe", "deepest", "demand") or a.mode != "GG" or a.placement_policy != "observe":
            raise ValueError("publication order requires qualified strong GG placement observation")
        env["OSDI_PUBLISH_ORDER"] = a.publish_order
    if getattr(a, "publish_frontier", None):
        if a.publish_frontier not in ("serial", "frontier") or getattr(a, "publish_order", None) != "observe":
            raise ValueError("insert publication requires the same passive GG accounting on both arms")
        env["OSDI_PUBLISH_FRONTIER"] = a.publish_frontier
    if getattr(a, "mamba_mirror_source", None):
        ring = getattr(a, "restore_state_ring", 0)
        observe_victim = getattr(a, "observe_mamba_victim", False)
        if observe_victim:
            env["OSDI_NATIVE_MAMBA_VICTIM_OBSERVER"] = "1"
        if getattr(a, "observe_mamba_backup_victim", False):
            env["OSDI_NATIVE_MAMBA_BACKUP_VICTIM_OBSERVER"] = "1"
        if ring:
            env["OSDI_RESTORE_STATE_RING"] = ring
        elif getattr(a, "prefer_mamba_mirror", False):
            env["OSDI_MAMBA_MIRROR_RECLAIM"] = "before_native"
        elif getattr(a, "fallback_mamba_mirror", False) or not observe_victim:
            env["OSDI_MAMBA_MIRROR_RECLAIM"] = "1"
    if getattr(a, "restore_admission_commit", False):
        if (a.profile != "M-RESTORE-HELDOUT-ADMISSION-COMMIT" or a.mode != "GG"
                or a.prefetch_timing != "late" or a.hold_policy != "off"
                or getattr(a, "restore_state_ring", 0) != 2):
            raise ValueError("restore admission commit requires the fixed-ring GG late control")
        env["OSDI_RESTORE_ADMISSION_COMMIT"] = "1"
    if getattr(a, "restore_oversize_waves", False):
        if (a.profile != "M-RESTORE-HELDOUT-WINDOW-WIRE" or a.mode != "GG"
                or a.restore_policy != "cpu_optimized" or a.prefetch_timing != "late"
                or a.hold_policy != "off" or getattr(a, "service_codec", None) != "HICHQ4-v1"
                or getattr(a, "restore_state_ring", 0) != 2):
            raise ValueError("bounded restore waves require the strong GG HQ fixed-ring profile")
        env["OSDI_RESTORE_OVERSIZE_WAVES"] = "1"
    if getattr(a, "restore_state_credit", 0):
        if (a.restore_state_credit not in (1, 2) or a.mode != "GG" or a.prefetch_timing != "late"
                or a.restore_policy != "cpu_optimized" or a.pool_observer != "on"
                or a.publish_frontier != "serial"):
            raise ValueError("restore state credit requires the strong single-GG cache path")
        env["OSDI_RESTORE_STATE_CREDIT"] = a.restore_state_credit
    if getattr(a, "read_endpoint", None):
        if (a.read_endpoint not in ("cold", "gap1024", "gap4096", "observe4096", "ssd_gap1024") or a.prefetch_timing != "late"
                or a.mode != "GG" or a.service_codec != "HICHQ4-v1" or a.publish_frontier != "serial"):
            raise ValueError("read endpoint controls require late strong HQ GG and serial publication")
        env["OSDI_READ_ENDPOINT"] = a.read_endpoint
    if getattr(a, "disable_consecutive_prefill_overlap", False):
        env["SGLANG_DISABLE_CONSECUTIVE_PREFILL_OVERLAP"] = "1"
    if getattr(a, "endpoint_handoff", None):
        if a.endpoint_handoff not in ("observe", "handoff", "nominate") or a.prefetch_timing != "late" or a.mode != "GG":
            raise ValueError("unsupported endpoint handoff configuration")
        env["OSDI_ENDPOINT_HANDOFF"] = a.endpoint_handoff
    if getattr(a, "finish_checkpoint_backup", False):
        env["OSDI_FINISH_CHECKPOINT_BACKUP"] = "1"
    if getattr(a, "service_codec", None) == "HICHQ4-v1":
        env["OSDI_HQ_SERVICE_MANIFEST"] = a.hq_service_manifest
        env["PYTHONPATH"] += f":/work/analysis/{a.run_id}/launch-sources/bench"
    if getattr(a,"cpu_codec_policy","baseline") == "optimized":
        codec=json.loads(a.cpu_codec_manifest)
        env["REV3_INT4_CODEC_LIB"] = codec["library_target"]
        env["REV3_INT4_ISA"] = "auto"
        env["OSDI_CPU_CODEC_MANIFEST"] = a.cpu_codec_manifest
    if getattr(a,"qa_mode",False):
        env["OSDI_QA_RESET_TRACE"] = out + "/qa-reset-trace.jsonl"
    if getattr(a, 'pool_observer', 'off') == 'on':
        env['PYTHONPATH'] = f"/work/analysis/{a.run_id}/launch-sources/bench/checkpoint_pool:" + env['PYTHONPATH']
        env['OSDI_POOL_OBSERVER_MANIFEST'] = a.pool_observer_manifest
        env['PYTHONPATH'] = f"/work/analysis/{a.run_id}/launch-sources/bench/ready_hold:" + env['PYTHONPATH']
        env['READY_HOLD_MODE'] = a.hold_policy
        env['READY_HOLD_TRACE'] = out + '/ready-hold.jsonl'
        env['OSDI_READY_HOLD_MANIFEST'] = a.hold_manifest
    if getattr(a, 'prefetch_timing', 'legacy') != 'legacy':
        env['PYTHONPATH'] = f"/work/analysis/{a.run_id}/launch-sources/bench/prefetch_timing:" + env['PYTHONPATH']
        env['OSDI_PREFETCH_TIMING'] = a.prefetch_timing
        env['OSDI_PREFETCH_TIMING_TRACE'] = out + '/prefetch-timing.jsonl'
        env['OSDI_PREFETCH_TIMING_MANIFEST'] = a.prefetch_timing_manifest
    if getattr(a, 'gg_pack_scratch', None) is not None:
        env['REV15_GG_PACK_SCRATCH'] = 'baseline' if a.gg_pack_scratch == 'observe' else 'ordered'
        env['OSDI_GG_SCRATCH_MANIFEST'] = a.gg_scratch_manifest
    if getattr(a,'provenance_observer','off')=='on':
        env['PYTHONPATH']=f"/work/analysis/{a.run_id}/launch-sources/bench/provenance:"+env['PYTHONPATH']
        env['OSDI_PROVENANCE_TRACE']=out+'/provenance.jsonl'
        env['OSDI_PROVENANCE_MANIFEST']=a.provenance_manifest
    if a.mode in ("GG", "CG", "CC"):
        env.update(REV9_CODEC=a.mode, REV4_HOST_VARIANT=a.mode,
                   REV9_RANGE_CODEC_LIB="/work/rev9/build/librev9_int4_range.so")
    argv = ["/work/env/sglang/bin/python", "-u", "-m", "sglang.launch_server",
            "--model-path", "/model", "--served-model-name", "Qwen/Qwen3.8-27B",
            "--host", "127.0.0.1", "--port", str(a.port), "--tp-size", "1", "--random-seed", "42",
            "--mem-fraction-static", "0.80", "--context-length", str(a.context_length),
            "--max-total-tokens", str(a.hbm_tokens), "--max-running-requests", str(a.max_running),
            "--chunked-prefill-size", str(chunk), "--page-size", "256",
            "--attention-backend", "triton", "--cuda-graph-max-bs-decode", str(a.max_running),
            "--enable-hierarchical-cache", "--hicache-size", str(a.host_gb),
            "--hicache-io-backend", "direct", "--hicache-mem-layout", "page_first_direct",
            "--hicache-write-policy", "write_through", "--hicache-storage-prefetch-policy", "wait_complete",
            "--hicache-storage-backend", "dynamic", "--hicache-storage-backend-extra-config", json.dumps(backend),
            "--mamba-radix-cache-strategy", "extra_buffer", "--enable-metrics", "--enable-cache-report",
            "--enable-request-time-stats-logging", "--log-requests", "--log-requests-level", "0",
            "--export-metrics-to-file", "--export-metrics-to-file-dir", "/work/results/" + a.run_id + "/metrics"]
    if getattr(a, "service_codec", None) == "HICHQ4-v1":
        # Keep native graph replay for the main chunk and short tails without
        # capturing every intermediate 512-token shape on every arm startup.
        graph_shapes = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
        if a.profile == "M-NATURAL-INTERLEAVED-32K-T2":
            graph_shapes.insert(-1, 24576)
        argv.extend(["--cuda-graph-bs-prefill", *(str(n) for n in graph_shapes if n <= chunk)])
    # None delegates state-pool sizing to SGLang's own memory allocator.
    # Omit the flag entirely; passing 0/"None" or fixing a substitute ratio
    # would not preserve the framework's automatic allocation policy.
    if a.mamba_cache is not None:
        if type(a.mamba_cache) is not int or a.mamba_cache < 1:
            raise ValueError("explicit mamba_cache must be a positive integer")
        argv.extend(["--max-mamba-cache-size", str(a.mamba_cache)])
    return "\n".join(["#!/usr/bin/env bash", "set -Eeuo pipefail",
                      "exec >>" + shlex.quote(out + "/server.log") + " 2>&1",
                      *["export " + k + "=" + shlex.quote(str(v)) for k, v in env.items()],
                      "mkdir -p /ssd/cache " + shlex.quote("/work/results/" + a.run_id + "/metrics"),
                      "exec " + shlex.join(argv), ""])
