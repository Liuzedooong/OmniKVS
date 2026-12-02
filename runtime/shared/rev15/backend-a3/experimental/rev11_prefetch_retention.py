"""TP1/TPn token-density retention using runtime compressed Host frame sizes.

The 2 GiB maximum is an explicit experiment limit on the sum of per-request
restore-frame charges, not a unique-physical-bytes bound. No calibrated cost
or TP2 frame-size model is used. The hooks and release lifecycle mirror Rev9.
"""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from threading import local

from rev3_host_compressed_pool import trace

MIB = 1024**2


@dataclass
class Hold:
    node: int
    pin: object
    byte_count: int
    priority_tokens: int
    admission: int

    @property
    def density(self):
        return self.priority_tokens / self.byte_count


def validate_config(cfg):
    if cfg.get('strategy') != 'tokens' or cfg.get('codec_mode') not in ('CC', 'CG', 'GG'):
        raise ValueError('Rev11 requires strategy=tokens and codec_mode=CC, CG or GG')
    for name, maximum in (('capacity_mib', 2048), ('max_requests', 4), ('max_admissions', 12)):
        value = cfg.get(name)
        if type(value) is not int or not 0 < value <= maximum:
            raise ValueError(f'invalid Rev11 retention bound: {name}')


def runtime_frames(tree):
    """Return actual persistent-pool bytes per page or Mamba slot."""
    from sglang.srt.mem_cache.hicache_storage import PoolName

    pools = tree.cache_controller.mem_pool_host.entry_map
    kv = pools[PoolName.KV].host_pool
    aux = pools[PoolName.MAMBA].host_pool
    def nbytes(row):
        return int(row.numel()) * int(row.element_size())
    sizes = {'attention_k': nbytes(kv.k_buffer[0]),
             'attention_v': nbytes(kv.v_buffer[0]),
             'recurrent': nbytes(aux.temporal_buffer[0]),
             'conv': sum(nbytes(buf[0]) for buf in aux.conv_buffer)}
    if any(size <= 0 for size in sizes.values()):
        raise ValueError('Rev11 requires nonempty KV, recurrent and conv host frames')
    return sizes


class PrefetchRetention:
    def __init__(self, tree, cfg):
        validate_config(cfg)
        self.tree = tree
        self.mode = cfg['codec_mode']
        self.cap = cfg['capacity_mib'] * MIB
        self.max_requests = cfg['max_requests']
        self.horizon = cfg['max_admissions']
        self.holds = {}
        self.admissions = 0

    def consider(self, request, node, loaded_tokens):
        from sglang.srt.mem_cache.hicache_storage import PoolName

        kv, aux = self.tree.tree_core.build_load_back_spec(node)
        mamba = {i for ts in aux.values() for transfer in ts if transfer.name == PoolName.MAMBA
                 for i in transfer.host_indices.tolist()}
        page_size = self.tree.page_size
        if page_size <= 0 or len(kv.host_indices) % page_size:
            raise ValueError('Rev11 requires page-aligned KV host indices')
        pages = len(kv.host_indices) // page_size
        if not (pages and mamba and loaded_tokens > 0):
            trace(event='rev10_retention_decision', policy='tokens', rid=request.rid,
                  decision='incomplete', priority_tokens=None, value_ms=None)
            return
        counts = {'attention_k': pages, 'attention_v': pages,
                  'recurrent': len(mamba), 'conv': len(mamba)}
        actual = runtime_frames(self.tree)
        size = sum(actual[kind] * count for kind, count in counts.items())
        # Compatibility event: expected values deliberately come from the same
        # live pool as actual values; this is NOT an independent calibration.
        trace(event='rev10_retention_frame_check', rid=request.rid, codec_mode=self.mode,
              actual_bytes_per_object=actual, expected_bytes_per_object=actual.copy(),
              object_counts=counts, actual_recoverable_frame_bytes=size,
              expected_recoverable_frame_bytes=size, matched=True,
              validation_basis='runtime_pool_self_consistency_not_micro_calibration')
        if size > self.cap or request in self.holds:
            trace(event='rev10_retention_decision', policy='tokens', rid=request.rid,
                  decision='oversize' if size > self.cap else 'duplicate', bytes=size,
                  priority_tokens=None, value_ms=None)
            return
        priority = min(loaded_tokens, pages * page_size)
        pressure = sum(h.byte_count for h in self.holds.values())
        entries = len(self.holds)
        victims = []
        for victim, hold in sorted(self.holds.items(), key=lambda e: e[1].density):
            if pressure + size <= self.cap and entries < self.max_requests:
                break
            if priority / size <= hold.density:
                trace(event='rev10_retention_decision', policy='tokens', rid=request.rid,
                      decision='density', bytes=size, priority_tokens=priority, value_ms=None)
                return
            victims.append(victim)
            pressure -= hold.byte_count
            entries -= 1
        if pressure + size > self.cap or entries >= self.max_requests:
            trace(event='rev10_retention_decision', policy='tokens', rid=request.rid,
                  decision='capacity', bytes=size, priority_tokens=priority, value_ms=None)
            return
        pin = self.tree.inc_host_lock_ref(node).to_dec_params()
        for victim in victims:
            self.release(victim, 'capacity')
        self.holds[request] = Hold(node, pin, size, priority, self.admissions)
        trace(event='rev9_policy_hold', rid=request.rid, node=node, tokens=loaded_tokens,
              bytes=size, resident_bytes=pressure + size, priority_tokens=priority,
              predicted_recompute_ms=None, predicted_marginal_cost_ms=None)
        trace(event='rev10_retention_decision', policy='tokens', rid=request.rid,
              decision='hold', bytes=size, priority_tokens=priority, value_ms=None,
              victim_rids=[victim.rid for victim in victims], resident_bytes=pressure + size)

    def release(self, request, reason):
        hold = self.holds.pop(request, None)
        if hold is not None:
            self.tree.dec_host_lock_ref(hold.node, hold.pin)
            trace(event='rev9_policy_release', rid=request.rid, reason=reason, bytes=hold.byte_count)

    def admit(self, request, fulfilled_tokens, reason):
        self.admissions += 1
        self.release(request, 'admitted' if fulfilled_tokens > 0 else (reason or 'shortfall'))
        for key, hold in tuple(self.holds.items()):
            if self.admissions - hold.admission >= self.horizon:
                self.release(key, 'admission_horizon')


def install(path):
    from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    cfg = json.loads(Path(path).read_text())
    validate_config(cfg)
    runtime_mode = os.getenv('REV9_CODEC')
    if runtime_mode and runtime_mode != cfg['codec_mode']:
        raise ValueError('Rev11 codec_mode differs from runtime REV9_CODEC')
    if getattr(UnifiedRadixCache, '_rev11_retention_installed', False):
        raise RuntimeError('Rev11 retention already installed')
    canonical = json.dumps(cfg, sort_keys=True, separators=(',', ':'),
                           ensure_ascii=False, allow_nan=False).encode('utf-8')
    local_state = local()
    core_insert = RustUnifiedTreeCore.insert_host
    handle_prefetch = UnifiedRadixCache._handle_prefetch_result
    finish_admission = UnifiedRadixCache.finish_storage_prefetch_admission
    release_abort = UnifiedRadixCache.release_aborted_request
    reset_tree = UnifiedRadixCache.reset

    def policy(tree):
        state = getattr(tree, 'rev9_prefetch_policy', None)
        if state is None:
            state = PrefetchRetention(tree, cfg)
            tree.rev9_prefetch_policy = state
        elif not isinstance(state, PrefetchRetention):
            raise RuntimeError('another retention policy is already active')
        return state

    def insert(core, *args, **kwargs):
        result = core_insert(core, *args, **kwargs)
        if getattr(local_state, 'core', None) is core and not result.host_insert_dropped:
            local_state.node = result.inserted_host_node
        return result

    def handle(tree, operation):
        if not isinstance(tree.tree_core, RustUnifiedTreeCore) or tree.buffer_pipeline is not None:
            raise RuntimeError('Rev11 retention requires native Rust cache-mode HiCache')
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
        state = getattr(tree, 'rev9_prefetch_policy', None)
        if state:
            state.admit(request, fulfilled_tokens, reason)
        return finish_admission(tree, request, fulfilled_tokens, reason)

    def abort(tree, request):
        state = getattr(tree, 'rev9_prefetch_policy', None)
        if state:
            state.release(request, 'cancelled')
        return release_abort(tree, request)

    def reset(tree):
        state = getattr(tree, 'rev9_prefetch_policy', None)
        if state:
            for request in tuple(state.holds):
                state.release(request, 'reset')
        return reset_tree(tree)

    RustUnifiedTreeCore.insert_host = insert
    UnifiedRadixCache._handle_prefetch_result = handle
    UnifiedRadixCache.finish_storage_prefetch_admission = finish
    UnifiedRadixCache.release_aborted_request = abort
    UnifiedRadixCache.reset = reset
    UnifiedRadixCache._rev11_retention_installed = True
    trace(event='rev10_retention_installed', policy='tokens', codec_mode=cfg['codec_mode'],
          runtime_mode=runtime_mode, capacity_bytes=cfg['capacity_mib'] * MIB,
          max_requests=cfg['max_requests'], max_admissions=cfg['max_admissions'],
          config_sha256=hashlib.sha256(canonical).hexdigest(),
          frame_accounting='runtime_pool_self_consistency_not_micro_calibration')
