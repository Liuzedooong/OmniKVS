"""Optional measured-value policy for L3-prefetched checkpoint retention.

Uses the original tree for writeback, allocation, transfer validation and
eviction. A validated KV+Mamba+conv checkpoint can reserve a bounded Host
hold until its requesting prefill is admitted or cancelled.
"""
from dataclasses import dataclass
import json
from pathlib import Path
from threading import local

from rev3_host_compressed_pool import trace
from rev9_cost import predict

MIB = 1024**2


@dataclass
class Hold:
    node: int
    pin: object
    byte_count: int
    value_ms: float
    admission: int

    @property
    def density(self):
        return self.value_ms / self.byte_count


class PrefetchRetention:
    def __init__(self, tree, cfg):
        self.tree = tree
        self.model = cfg["micro"]["models"]
        online = cfg["online"]
        self.recompute = online["recompute"]
        self.gpu_scale = online["restore"]["GG"]["observed_to_micro_median_ratio"]
        self.cap = int(cfg["capacity_mib"]) * MIB
        self.max_requests = int(cfg["max_requests"])
        self.horizon = int(cfg["max_admissions"])
        self.occupancy_price_ms_mib = float(cfg["occupancy_price_ms_mib"])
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
            return
        counts = {"attention_k": pages, "attention_v": pages,
                  "recurrent": len(mamba), "conv": len(mamba)}
        size = sum(self.model[f"GG/{kind}"]["frame_bytes_per_object"] * n
                   for kind, n in counts.items())
        if size > self.cap or request in self.holds:
            return
        compute = self.recompute["per_token_ms"] * min(loaded_tokens, pages * page_size)
        gpu = self.gpu_scale * sum(predict(self.model, "GG", kind, n, stage)
                                   for kind, n in counts.items()
                                   for stage in ("h2d_ms", "decode_ms"))
        crc = sum(predict(self.model, "GG", kind, n, "crc_ms")
                  for kind, n in counts.items())
        cost = gpu + crc + self.occupancy_price_ms_mib * size / MIB
        value = compute - cost
        if value <= 0:
            return
        pressure = sum(h.byte_count for h in self.holds.values())
        entries = len(self.holds)
        victims = []
        for candidate, hold in sorted(self.holds.items(), key=lambda entry: entry[1].density):
            if pressure + size <= self.cap and entries < self.max_requests:
                break
            if value / size <= hold.density:
                return
            victims.append(candidate)
            pressure -= hold.byte_count
            entries -= 1
        if pressure + size > self.cap or entries >= self.max_requests:
            return
        pin = self.tree.inc_host_lock_ref(node).to_dec_params()
        for victim in victims:
            self.release(victim, "capacity")
        self.holds[request] = Hold(node, pin, size, value, self.admissions)
        trace(event="rev9_policy_hold", rid=request.rid, node=node, tokens=loaded_tokens,
              bytes=size, resident_bytes=pressure + size,
              predicted_recompute_ms=compute, predicted_marginal_cost_ms=cost)

    def release(self, request, reason):
        hold = self.holds.pop(request, None)
        if hold is not None:
            self.tree.dec_host_lock_ref(hold.node, hold.pin)
            trace(event="rev9_policy_release", rid=request.rid, reason=reason, bytes=hold.byte_count)

    def admit(self, request, fulfilled_tokens, reason):
        self.admissions += 1
        self.release(request, "admitted" if fulfilled_tokens > 0 else (reason or "shortfall"))
        for key, hold in tuple(self.holds.items()):
            if self.admissions - hold.admission >= self.horizon:
                self.release(key, "admission_horizon")


def install(path):
    from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    cfg = json.loads(Path(path).read_text())
    if not (0 < cfg["capacity_mib"] <= 1024 and 0 < cfg["max_requests"] <= 8
            and 0 < cfg["max_admissions"] <= 32 and cfg["occupancy_price_ms_mib"] >= 0):
        raise ValueError("invalid Rev9 retention bounds")
    local_state = local()
    core_insert = RustUnifiedTreeCore.insert_host
    handle_prefetch = UnifiedRadixCache._handle_prefetch_result
    finish_admission = UnifiedRadixCache.finish_storage_prefetch_admission
    release_abort = UnifiedRadixCache.release_aborted_request
    reset_tree = UnifiedRadixCache.reset

    def policy(tree):
        state = getattr(tree, "rev9_prefetch_policy", None)
        if state is None:
            state = PrefetchRetention(tree, cfg)
            tree.rev9_prefetch_policy = state
        return state

    def insert(core, *args, **kwargs):
        result = core_insert(core, *args, **kwargs)
        if getattr(local_state, "core", None) is core and not result.host_insert_dropped:
            local_state.node = result.inserted_host_node
        return result

    def handle(tree, operation):
        if not isinstance(tree.tree_core, RustUnifiedTreeCore) or tree.buffer_pipeline is not None:
            raise RuntimeError("Rev9 retention requires native Rust cache-mode HiCache")
        local_state.core = tree.tree_core
        local_state.node = None
        try:
            result = handle_prefetch(tree, operation)
            request = operation.handle
            loaded = tree.prefetch_loaded_tokens_by_reqid.get(request, 0)
            node = local_state.node
        finally:
            local_state.core = None
            local_state.node = None
        if loaded > 0 and node is not None:
            policy(tree).consider(request, node, loaded)
        return result

    def finish(tree, request, fulfilled_tokens, reason):
        state = getattr(tree, "rev9_prefetch_policy", None)
        if state:
            state.admit(request, fulfilled_tokens, reason)
        return finish_admission(tree, request, fulfilled_tokens, reason)

    def abort(tree, request):
        state = getattr(tree, "rev9_prefetch_policy", None)
        if state:
            state.release(request, "cancelled")
        return release_abort(tree, request)

    def reset(tree):
        state = getattr(tree, "rev9_prefetch_policy", None)
        if state:
            for request in tuple(state.holds):
                state.release(request, "reset")
        return reset_tree(tree)

    RustUnifiedTreeCore.insert_host = insert
    UnifiedRadixCache._handle_prefetch_result = handle
    UnifiedRadixCache.finish_storage_prefetch_admission = finish
    UnifiedRadixCache.release_aborted_request = abort
    UnifiedRadixCache.reset = reset
