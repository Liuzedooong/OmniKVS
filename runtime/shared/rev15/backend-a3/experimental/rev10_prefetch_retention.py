"""Rev9 retention ablation, sharing its pin and lifecycle implementation.

Config key ``strategy`` (or ``policy``): value (default, identical to Rev9), fifo, or
fifo_value_gate. The latter isolates replacement ranking by applying the
same positive-value admission test as value while replacing oldest first.
"""
import hashlib
import json
import os
from pathlib import Path

import rev9_prefetch_value as rev9
from rev9_cost import predict


def strategy(cfg):
    if "strategy" in cfg and "policy" in cfg and cfg["strategy"] != cfg["policy"]:
        raise ValueError("conflicting Rev10 strategy and policy")
    result = cfg.get("strategy", cfg.get("policy", "value"))
    if result not in ("value", "fifo", "fifo_value_gate"):
        raise ValueError(f"invalid Rev10 retention strategy: {result!r}")
    mode = cfg.get("codec_mode", "GG")
    if mode not in ("CC", "CG", "GG") or (result != "fifo" and mode != "GG"):
        raise ValueError("value strategies require GG; fifo supports CC, CG, GG")
    return result


def check_frame_sizes(tree, model, mode, counts, rid):
    """Verify charged frame sizes against actual persistent Host pool slots.

    This measures the request's restore frames, not the union of nodes that
    become unevictable through a host lock.
    """
    from sglang.srt.mem_cache.hicache_storage import PoolName

    pools = tree.cache_controller.mem_pool_host.entry_map
    kv = pools[PoolName.KV].host_pool
    mamba = pools[PoolName.MAMBA].host_pool

    def nbytes(slot):
        return int(slot.numel()) * int(slot.element_size())

    actual = {"attention_k": nbytes(kv.k_buffer[0]),
              "attention_v": nbytes(kv.v_buffer[0]),
              "recurrent": nbytes(mamba.temporal_buffer[0]),
              "conv": sum(nbytes(buffer[0]) for buffer in mamba.conv_buffer)}
    expected = {kind: model[f"{mode}/{kind}"]["frame_bytes_per_object"]
                for kind in actual}
    actual_total = sum(actual[kind] * counts[kind] for kind in actual)
    expected_total = sum(expected[kind] * counts[kind] for kind in actual)
    matched = actual == expected
    rev9.trace(event="rev10_retention_frame_check", rid=rid, codec_mode=mode,
               actual_bytes_per_object=actual, expected_bytes_per_object=expected,
               object_counts=counts, actual_recoverable_frame_bytes=actual_total,
               expected_recoverable_frame_bytes=expected_total, matched=matched)
    if not matched:
        raise ValueError(f"Rev10 frame size mismatch: actual={actual} expected={expected}")
    return actual_total


class PrefetchRetention(rev9.PrefetchRetention):
    def __init__(self, tree, cfg):
        self.policy = strategy(cfg)
        self.mode = cfg.get("codec_mode", "GG")
        if self.policy != "fifo":
            super().__init__(tree, cfg)
        else:
            self.tree = tree
            self.model = cfg["micro"]["models"]
            self.cap = int(cfg["capacity_mib"]) * rev9.MIB
            self.max_requests = int(cfg["max_requests"])
            self.horizon = int(cfg["max_admissions"])
            self.holds = {}
            self.admissions = 0

    def consider(self, request, node, loaded_tokens):
        from sglang.srt.mem_cache.hicache_storage import PoolName

        kv, aux = self.tree.tree_core.build_load_back_spec(node)
        mamba = {i for ts in aux.values() for t in ts if t.name == PoolName.MAMBA
                 for i in t.host_indices.tolist()}
        page_size = self.tree.page_size
        pages = len(kv.host_indices) // page_size
        if not (pages and mamba and loaded_tokens):
            rev9.trace(event="rev10_retention_decision", policy=self.policy, rid=request.rid,
                       decision="incomplete")
            return
        counts = {"attention_k": pages, "attention_v": pages,
                  "recurrent": len(mamba), "conv": len(mamba)}
        size = sum(self.model[f"{self.mode}/{kind}"]["frame_bytes_per_object"] * n
                   for kind, n in counts.items())
        check_frame_sizes(self.tree, self.model, self.mode, counts, request.rid)
        if size <= 0:
            raise ValueError("nonpositive checkpoint size")
        if size > self.cap or request in self.holds:
            rev9.trace(event="rev10_retention_decision", policy=self.policy, rid=request.rid,
                       decision="oversize" if size > self.cap else "duplicate", bytes=size)
            return
        compute = cost = None
        value = 0.0
        if self.policy != "fifo":
            compute = self.recompute["per_token_ms"] * min(loaded_tokens, pages * page_size)
            gpu = self.gpu_scale * sum(predict(self.model, "GG", kind, n, stage)
                                       for kind, n in counts.items()
                                       for stage in ("h2d_ms", "decode_ms"))
            crc = sum(predict(self.model, "GG", kind, n, "crc_ms")
                      for kind, n in counts.items())
            cost = gpu + crc + self.occupancy_price_ms_mib * size / rev9.MIB
            value = compute - cost
        if self.policy != "fifo" and value <= 0:
            rev9.trace(event="rev10_retention_decision", policy=self.policy, rid=request.rid,
                       decision="nonpositive", bytes=size, value_ms=value)
            return
        pressure = sum(h.byte_count for h in self.holds.values())
        entries = len(self.holds)
        victims = []
        # Dict insertion order is the acceptance order, including admission ties.
        candidates = (sorted(self.holds.items(), key=lambda entry: entry[1].density)
                      if self.policy == "value" else self.holds.items())
        for candidate, hold in candidates:
            if pressure + size <= self.cap and entries < self.max_requests:
                break
            if self.policy == "value" and value / size <= hold.density:
                rev9.trace(event="rev10_retention_decision", policy=self.policy, rid=request.rid,
                           decision="density", bytes=size, value_ms=value)
                return
            victims.append(candidate)
            pressure -= hold.byte_count
            entries -= 1
        if pressure + size > self.cap or entries >= self.max_requests:
            rev9.trace(event="rev10_retention_decision", policy=self.policy, rid=request.rid,
                       decision="capacity", bytes=size, value_ms=value)
            return
        pin = self.tree.inc_host_lock_ref(node).to_dec_params()
        for victim in victims:
            self.release(victim, "capacity")
        self.holds[request] = rev9.Hold(node, pin, size, value, self.admissions)
        rev9.trace(event="rev9_policy_hold", rid=request.rid, node=node, tokens=loaded_tokens,
                   bytes=size, resident_bytes=pressure + size,
                   predicted_recompute_ms=compute, predicted_marginal_cost_ms=cost)
        rev9.trace(event="rev10_retention_decision", policy=self.policy, rid=request.rid,
                   decision="hold", bytes=size, value_ms=None if self.policy == "fifo" else value,
                   victim_rids=[victim.rid for victim in victims], resident_bytes=pressure + size)


def install(path):
    cfg = json.loads(Path(path).read_text())
    strategy(cfg)
    runtime_mode = os.getenv("REV9_CODEC")
    if runtime_mode and runtime_mode != cfg.get("codec_mode", "GG"):
        raise ValueError("Rev10 codec_mode differs from runtime REV9_CODEC")
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False, allow_nan=False).encode("utf-8")
    # Rev9's install resolves this class when lazily creating per-tree state.
    # Its hook, validation, admission, cancellation, and reset remain identical.
    rev9.PrefetchRetention = PrefetchRetention
    rev9.install(path)
    rev9.trace(event="rev10_retention_installed", policy=strategy(cfg),
               codec_mode=cfg.get("codec_mode", "GG"), runtime_mode=runtime_mode,
               capacity_bytes=int(cfg["capacity_mib"]) * rev9.MIB,
               max_requests=int(cfg["max_requests"]),
               max_admissions=int(cfg["max_admissions"]),
               config_sha256=hashlib.sha256(canonical).hexdigest())
