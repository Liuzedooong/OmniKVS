#!/usr/bin/env python3
"""Physical Host capacity estimator for the frozen Qwen3.8-27B TP1 layout.

This is geometry, not an experiment qualification.  A server must still emit
rev15_cache_budget_verified and the run must demonstrate eviction and adopted
recovery.  --hicache-size is decimal GB, while all *_mb arguments below are MiB.

Sources in the development tree:
  sglang-v0.5.21/python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py
    _split_hicache_size (splits according to padded device backing bytes)
  sglang-v0.5.21/python/sglang/srt/mem_cache/pool_host/{base,mamba}.py
    Host sizing (floor to entries, then always add one page)
  rev15/backend-a3/experimental/{rev3_host_compressed_pool,rev15_budget}.py
    INT4 frame geometry and physical backing/reservation accounting

The formula exactly reproduces the archived Rev16 and Rev17 pool allocations.
It deliberately does not infer these allocations from the CLI flag alone.
"""
from __future__ import annotations

import math
import re
from typing import Any

MIB = 1024**2
GIB = 1024**3
DECIMAL_GB = 10**9
PAGE_TOKENS = 256
RAW_KV_BYTES_PER_TOKEN = 65536
INT4_KV_BYTES_PER_TOKEN = 16928
RAW_CHECKPOINT_BYTES = 153944064
INT4_CHECKPOINT_BYTES = 22417408
COMPRESSED_MODES = frozenset(("GG", "CG", "CC"))
MODES = COMPRESSED_MODES | {"NATIVE_RAW"}
LAYOUT_ID = "qwen3.8-27b-tp1-bf16-kv-fp32-recurrent-int4-g256-v1"

# Frozen launch: TP1, radix cache, non-lazy extra_buffer, overlap enabled,
# SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=0.  The base 3 is scheduling headroom;
# it is not a claim that every request permanently allocates five state slots.
MAMBA_SCHEDULER_BASE_RATIO = 3
MAMBA_PING_PONG_RATIO = 2
MAMBA_SCHEDULER_RATIO = MAMBA_SCHEDULER_BASE_RATIO + MAMBA_PING_PONG_RATIO


def _positive_integer(name: str, value: int, *, allow_zero: bool = False) -> int:
    if type(value) is not int or value < (0 if allow_zero else 1):
        raise ValueError(f"{name} must be {'nonnegative' if allow_zero else 'positive'} integer")
    return value


def _mode(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"unsupported mode {mode!r}; expected one of {sorted(MODES)}")
    return mode


def scheduler_capacity(hbm_tokens: int, mamba_cache: int | None, max_running: int) -> dict[str, Any]:
    """Predict the frozen SGLang scheduler ceiling, not actual active requests.

    Source: kv_cache_configurator._calculate_mamba_ratio/resolve_max_num_reqs.
    The runtime must independently verify the resolved ceiling after startup.
    HTTP in-flight requests include queued work and are a different quantity.
    """
    for name, value in (("hbm_tokens", hbm_tokens), ("max_running", max_running)):
        _positive_integer(name, value)
    if mamba_cache is not None:
        _positive_integer("mamba_cache", mamba_cache)
    state_cap = None if mamba_cache is None else mamba_cache // MAMBA_SCHEDULER_RATIO
    resolved = None if state_cap is None else min(max_running, hbm_tokens // 2, state_cap)
    if resolved is not None and resolved < 1:
        raise ValueError("device state/token pool cannot back one running request")
    return {
        "status": "PENDING_RUNTIME_ALLOCATION" if mamba_cache is None else "PREDICTED_NOT_RUNTIME_VERIFIED",
        "state_allocation": "sglang_auto" if mamba_cache is None else "explicit",
        "requested_max_running": max_running,
        "predicted_max_running": resolved,
        "device_state_slots": mamba_cache,
        "scheduler_state_slots_per_request": MAMBA_SCHEDULER_RATIO,
        "state_derived_ceiling": state_cap,
        "token_derived_ceiling": hbm_tokens // 2,
        "requested_cap_is_reduced": None if resolved is None else resolved < max_running,
        "frozen_strategy": "TP1; extra_buffer; overlap; non-lazy; skip_decode_lock=0",
        "note": "Scheduler ceiling is not observed running/executing concurrency; the base ratio includes headroom.",
    }


def audit_scheduler_capacity(server_info: dict[str, Any], server_log: str,
                             hbm_tokens: int, mamba_cache: int | None,
                             max_running: int) -> dict[str, Any]:
    """Check resolved scheduler capacity from this run's native startup evidence.

    /get_server_info's top-level max_running_requests echoes the requested flag.
    Only internal_states[].effective_max_running_requests_per_dp is the resolved
    ceiling.  The allocation log independently reports physical state slots.
    Missing or conflicting evidence fails; no inference from the request flag.
    """
    requested = scheduler_capacity(hbm_tokens, mamba_cache, max_running)
    errors = []
    for key, value in (("max_running_requests", max_running),
                       ("max_total_num_tokens", hbm_tokens)):
        if type(server_info.get(key)) is not int or server_info[key] != value:
            errors.append("server_info requested configuration mismatch: " + key)
    if server_info.get("mamba_radix_cache_strategy") != "extra_buffer":
        errors.append("server_info strategy differs from frozen extra_buffer")
    if server_info.get("disable_overlap_schedule") is not False:
        errors.append("server_info overlap scheduling differs from frozen launch")
    if server_info.get("enable_mamba_extra_buffer_lazy", False) is not False:
        errors.append("server_info enables unfrozen lazy extra buffers")
    states = server_info.get("internal_states")
    actual = None
    if isinstance(states, list) and len(states) == 1 and isinstance(states[0], dict):
        actual = states[0].get("effective_max_running_requests_per_dp")
    allocated = sorted({int(x) for x in re.findall(
        r"Mamba Cache is allocated\.\s+max_mamba_cache_size:\s*(\d+)", server_log)})
    resolved_slots = allocated[0] if len(allocated) == 1 and allocated[0] > 0 else None
    if resolved_slots is None or (mamba_cache is not None and allocated != [mamba_cache]):
        errors.append("missing or conflicting physical Mamba pool allocation")
    # Auto allocation can leave the request-facing field null or expose the
    # resolved value. Neither is a substitute for the physical allocation log.
    reported_slots = server_info.get("max_mamba_cache_size")
    if mamba_cache is None:
        if reported_slots is not None and (type(reported_slots) is not int or reported_slots != resolved_slots):
            errors.append("server_info auto state capacity conflicts with physical allocation")
    elif type(reported_slots) is not int or reported_slots != mamba_cache:
        errors.append("server_info requested configuration mismatch: max_mamba_cache_size")
    expected = requested
    if resolved_slots is not None:
        try:
            expected = scheduler_capacity(hbm_tokens, resolved_slots, max_running)
        except ValueError as exc:
            errors.append(str(exc))
    if (type(actual) is not int or actual < 1 or resolved_slots is None
            or actual != expected["predicted_max_running"]):
        errors.append("missing or unexpected effective_max_running_requests_per_dp")
    return {
        "schema": "osdi_scheduler_capacity_audit_v2",
        "status": "FAIL" if errors else "PASS",
        "requested": requested,
        "expected": expected,
        "resolved_device_state_slots": resolved_slots,
        "resolved_device_backing_bytes": None if resolved_slots is None else {
            "kv": (hbm_tokens + PAGE_TOKENS) * RAW_KV_BYTES_PER_TOKEN,
            "mamba": (resolved_slots + 1) * RAW_CHECKPOINT_BYTES,
        },
        "observed_effective_max_running_per_dp": actual,
        "observed_allocated_device_state_slots": allocated,
        "effective_source": "server-info.json:internal_states[0].effective_max_running_requests_per_dp",
        "allocation_source": "server.log:Mamba Cache is allocated",
        "errors": errors,
        "note": "Verified scheduler ceiling; actual active/executing request counts still require runtime observations.",
    }


def estimate(
    hbm_tokens: int,
    mamba_cache: int | None,
    host_gb: float,
    mode: str,
    raw_pool_mb: int = 8192,
    restore_mb: int = 1408,
    metadata_mb: int = 64,
    host_kv_percent: int | None = None,
) -> dict[str, Any]:
    """Return padded logical capacity and physically charged Host bytes.

    Native allocates neither the Rev15 raw capture slab nor its compressed
    restore reservation.  Its own pool backing and the common 64 MiB metadata
    allowance are counted.  Process RSS, model weights and OS page cache are
    outside this *cache* budget, exactly as in rev15_budget.verify_controller.
    """
    _positive_integer("hbm_tokens", hbm_tokens)
    if mamba_cache is not None:
        _positive_integer("mamba_cache", mamba_cache)
    for name, value in (("raw_pool_mb", raw_pool_mb), ("restore_mb", restore_mb),
                        ("metadata_mb", metadata_mb)):
        _positive_integer(name, value, allow_zero=True)
    _mode(mode)
    if host_kv_percent is not None and (type(host_kv_percent) is not int or not 0 < host_kv_percent < 100):
        raise ValueError("Host KV percent must be an integer between 1 and 99")
    if isinstance(host_gb, bool) or not isinstance(host_gb, (int, float)):
        raise ValueError("host_gb must be a positive finite decimal-GB number")
    host_gb = float(host_gb)
    if not math.isfinite(host_gb) or host_gb <= 0:
        raise ValueError("host_gb must be a positive finite decimal-GB number")
    if hbm_tokens % PAGE_TOKENS:
        raise ValueError("hbm_tokens must be a multiple of the 256-token page size")

    compressed = mode in COMPRESSED_MODES
    kv_stride = INT4_KV_BYTES_PER_TOKEN if compressed else RAW_KV_BYTES_PER_TOKEN
    mamba_stride = INT4_CHECKPOINT_BYTES if compressed else RAW_CHECKPOINT_BYTES
    raw_bytes = raw_pool_mb * MIB if compressed else 0
    restore_bytes = restore_mb * MIB if compressed else 0
    metadata_bytes = metadata_mb * MIB
    # Each Host pool rounds up by at most one allocation unit. Thus its sum
    # has a safe bound even before SGLang chooses the GPU state-pool size.
    # No logical Host capacity or effective concurrency is inferred from it.
    if mamba_cache is None:
        retained_bound = math.ceil(host_gb * DECIMAL_GB) + PAGE_TOKENS * kv_stride + mamba_stride
        total_bound = retained_bound + raw_bytes + restore_bytes + metadata_bytes
        return {
            "status": "PENDING_RUNTIME_ALLOCATION",
            "state_allocation": "sglang_auto",
            "layout_id": LAYOUT_ID,
            "mode": mode,
            "host_gb_decimal_flag": host_gb,
            "hbm_tokens": hbm_tokens,
            "mamba_cache": None,
            "device_backing_bytes": {"kv": (hbm_tokens + PAGE_TOKENS) * RAW_KV_BYTES_PER_TOKEN, "mamba": None},
            "host_kv_tokens": None,
            "host_mamba_slots": None,
            "pool_backing_bytes": None,
            "required_total_bytes": None,
            "required_total_gib": None,
            "retained_host_backing_upper_bound_bytes": retained_bound,
            "host_budget_upper_bound_bytes": total_bound,
            "host_budget_upper_bound_gib": total_bound / GIB,
            "raw_host_backing_bytes": raw_bytes,
            "restore_capacity_reserved_bytes": restore_bytes,
            "metadata_allowance_bytes": metadata_bytes,
            "scope": "Conservative cache budget bound only; actual split/capacity requires runtime allocation and budget evidence.",
        }

    # The device KV pool has one extra page; recurrent state has one dummy slot.
    device_kv = (hbm_tokens + PAGE_TOKENS) * RAW_KV_BYTES_PER_TOKEN
    device_mamba = (mamba_cache + 1) * RAW_CHECKPOINT_BYTES
    device_total = device_kv + device_mamba
    if host_kv_percent is None:
        kv_host_gb = host_gb * device_kv / device_total
        mamba_host_gb = host_gb * device_mamba / device_total
    else:
        kv_host_gb = host_gb * host_kv_percent / 100
        mamba_host_gb = host_gb * (100 - host_kv_percent) / 100

    kv_unaligned = int(kv_host_gb * DECIMAL_GB // kv_stride)
    kv_tokens = (kv_unaligned // PAGE_TOKENS + 1) * PAGE_TOKENS
    mamba_slots = int(mamba_host_gb * DECIMAL_GB // mamba_stride) + 1
    kv_bytes, mamba_bytes = kv_tokens * kv_stride, mamba_slots * mamba_stride
    retained = kv_bytes + mamba_bytes
    total = retained + raw_bytes + restore_bytes + metadata_bytes
    return {
        "status": "THEORETICAL_CAPACITY_NOT_RUNTIME_QUALIFIED",
        "layout_id": LAYOUT_ID,
        "mode": mode,
        "host_gb_decimal_flag": host_gb,
        "hbm_tokens": hbm_tokens,
        "mamba_cache": mamba_cache,
        "device_backing_bytes": {"kv": device_kv, "mamba": device_mamba},
        "kv_host_fraction": kv_host_gb / host_gb if host_kv_percent is not None else device_kv / device_total,
        "host_kv_tokens": kv_tokens,
        "host_mamba_slots": mamba_slots,
        "kv_bytes_per_token": kv_stride,
        "checkpoint_bytes_per_slot": mamba_stride,
        "pool_backing_bytes": {"kv": kv_bytes, "mamba": mamba_bytes},
        "retained_host_backing_bytes": retained,
        "raw_host_backing_bytes": raw_bytes,
        "restore_capacity_reserved_bytes": restore_bytes,
        "metadata_allowance_bytes": metadata_bytes,
        "required_total_bytes": total,
        "cache_data_and_reservations_bytes": total,
        "required_total_gib": total / GIB,
        "scope": "cache backing and explicit reservations; excludes model/runtime/OS RSS",
    }


def max_safe_host_gb(
    hbm_tokens: int,
    mamba_cache: int,
    host_total_mb: int,
    mode: str,
    raw_pool_mb: int = 8192,
    restore_mb: int = 1408,
    metadata_mb: int = 64,
    margin_mb: int = 256,
    decimal_places: int = 6,
) -> float:
    """Largest decimal-GB flag at chosen precision under a physical Host cap.

    Search the *rounded pool allocations*, not host_gb * 1e9.  The default
    256 MiB headroom is in addition to metadata and explicit staging/restore
    reservations.  Runtime accounting remains authoritative.  Use frozen
    15/25 flags for compatibility with the historical 24 GiB baseline, rather
    than silently adopting this computed maximum in existing experiments.
    """
    _positive_integer("mamba_cache", mamba_cache)
    _positive_integer("host_total_mb", host_total_mb)
    _positive_integer("margin_mb", margin_mb, allow_zero=True)
    _positive_integer("decimal_places", decimal_places, allow_zero=True)
    if decimal_places > 9:
        raise ValueError("decimal_places must not exceed 9")
    _mode(mode)
    limit = (host_total_mb - margin_mb) * MIB
    if limit <= 0:
        raise ValueError("Host total must exceed the requested safety margin")
    scale = 10**decimal_places
    # Even an infinitesimal flag allocates one KV page and one recurrent slot.
    def charge(units: int) -> int:
        return estimate(hbm_tokens, mamba_cache, units / scale, mode,
                        raw_pool_mb, restore_mb, metadata_mb)["required_total_bytes"]
    if charge(1) > limit:
        raise ValueError("Host budget cannot fit staging, restore and minimum Host pools")
    lo = 1
    hi = max(2, math.ceil(limit * scale / DECIMAL_GB) + 1)
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if charge(mid) <= limit:
            lo = mid
        else:
            hi = mid
    return lo / scale


def with_budget(
    hbm_tokens: int,
    mamba_cache: int | None,
    host_gb: float,
    mode: str,
    host_total_mb: int,
    **kwargs: int,
) -> dict[str, Any]:
    """Attach a theoretical budget check without labelling a run qualified."""
    _positive_integer("host_total_mb", host_total_mb)
    result = estimate(hbm_tokens, mamba_cache, host_gb, mode, **kwargs)
    cap = host_total_mb * MIB
    charge = result["required_total_bytes"]
    if charge is None:
        result.update(host_total_cap_bytes=cap,
                      conservative_budget_bound_pass=result["host_budget_upper_bound_bytes"] <= cap,
                      theoretical_budget_pass=None,
                      headroom_bytes=None,
                      headroom_lower_bound_bytes=cap-result["host_budget_upper_bound_bytes"])
        return result
    result.update(host_total_cap_bytes=cap,
                  theoretical_budget_pass=charge <= cap,
                  headroom_bytes=cap - charge)
    return result
