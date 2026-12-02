"""TP1 FIFO/value/tokens prefetch retention with explicit admission gates.

No-retention arm omits install(). Frame charges come from the live Rev11 Host
pools. Optional value_model must be explicitly TP1 and calibrated for the
selected codec and live frame geometry; it is not inferred from Rev9 TP2 data.
The 2 GiB cap bounds summed charges, not unique unevictable physical bytes.

Default admission_gate=value_only preserves Rev10's positive-value rule for
value while FIFO and tokens use only completeness and bounds. Set it to
all for a ranking-only ablation, or positive_value for a shared gate; either
choice must be identical across arms for the comparison being claimed.

Value model, milliseconds: per-token TP1 recompute slope * effective tokens
minus (TP1 restore startup + restore slope per packed MiB * charged MiB +
explicit occupancy price per MiB * charged MiB). SSD read has already happened.
Fit restore on at least two distinct load-back sizes with the actual TP1 model,
codec, pool layout and Mamba/conv composition; measure cold recompute marginal
slope separately, reserve held-out requests, and report residuals. The declared
source and TP1 label are provenance assertions, not runtime proof of calibration.
All coefficients and live frame sizes are explicit config, never copied from a
TP2 model implicitly. This simple affine model is an approximation and may
extrapolate badly if runtime batches, contention or auxiliary counts change.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from threading import local

import rev11_prefetch_retention as base
from rev3_host_compressed_pool import trace

MIB = 1024**2
KINDS = ('attention_k', 'attention_v', 'recurrent', 'conv')


def validate_config(cfg):
    strategy = cfg.get('strategy')
    mode = cfg.get('codec_mode')
    gate = cfg.get('admission_gate', 'value_only')
    if strategy not in ('fifo', 'tokens', 'value') or mode not in ('CC', 'CG', 'GG'):
        raise ValueError('Rev12 requires fifo/tokens/value and codec_mode CC/CG/GG')
    if type(cfg.get('tp_size')) is not int or cfg['tp_size'] != 1:
        raise ValueError('Rev12 requires an explicit TP1 configuration')
    if gate not in ('all', 'positive_value', 'value_only'):
        raise ValueError('invalid Rev12 common admission_gate')
    for key, limit in (('capacity_mib', 2048), ('max_requests', 4), ('max_admissions', 12)):
        if type(cfg.get(key)) is not int or not 0 < cfg[key] <= limit:
            raise ValueError(f'invalid Rev12 bound: {key}')
    model = cfg.get('value_model')
    if model is None:
        if strategy == 'value' or gate == 'positive_value':
            raise ValueError('TP1 value_model required for value or common positive gate')
        return
    if not isinstance(model, dict) or type(model.get('tp_size')) is not int or model['tp_size'] != 1:
        raise ValueError('value_model must explicitly identify TP1')
    if model.get('codec_mode') != mode or not isinstance(model.get('source'), str) or not model['source'].strip():
        raise ValueError('value_model requires matching codec mode and calibration source')
    frames = model.get('frame_bytes_per_object')
    if not isinstance(frames, dict) or set(frames) != set(KINDS) or any(
            type(frames[k]) is not int or frames[k] <= 0 for k in KINDS):
        raise ValueError('value_model requires TP1 measured frame sizes for all components')
    for key in ('recompute_per_token_ms', 'restore_startup_ms', 'restore_per_mib_ms',
                'occupancy_price_ms_per_mib'):
        value = model.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f'invalid value_model parameter: {key}')
    if model['recompute_per_token_ms'] <= 0:
        raise ValueError('value_model recompute_per_token_ms must be positive')


@dataclass
class Hold:
    node: int
    pin: object
    byte_count: int
    admission: int
    priority_tokens: int
    value_ms: float | None
    score: float | None

    @property
    def density(self):
        return self.score / self.byte_count


class PrefetchRetention(base.PrefetchRetention):
    def __init__(self, tree, cfg):
        validate_config(cfg)
        self.tree = tree
        self.mode = cfg['codec_mode']
        self.strategy = cfg['strategy']
        self.gate = cfg.get('admission_gate', 'value_only')
        self.value_model = cfg.get('value_model')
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
            raise ValueError('Rev12 requires page-aligned KV host indices')
        pages = len(kv.host_indices) // page_size
        if not (pages and mamba and loaded_tokens > 0):
            trace(event='rev10_retention_decision', policy=self.strategy, rid=request.rid,
                  decision='incomplete', priority_tokens=None, value_ms=None)
            return
        counts = {'attention_k': pages, 'attention_v': pages,
                  'recurrent': len(mamba), 'conv': len(mamba)}
        actual = base.runtime_frames(self.tree)
        size = sum(actual[k] * n for k, n in counts.items())
        model = self.value_model if self.strategy == 'value' or self.gate == 'positive_value' else None
        if model is not None and actual != model['frame_bytes_per_object']:
            raise ValueError(f'Rev12 TP1 calibration frame mismatch: runtime={actual}')
        trace(event='rev10_retention_frame_check', rid=request.rid, codec_mode=self.mode,
              actual_bytes_per_object=actual, expected_bytes_per_object=actual.copy(),
              object_counts=counts, actual_recoverable_frame_bytes=size,
              expected_recoverable_frame_bytes=size, matched=True,
              validation_basis='runtime_pool_self_consistency_not_independent_calibration')
        if size > self.cap or request in self.holds:
            trace(event='rev10_retention_decision', policy=self.strategy, rid=request.rid,
                  decision='oversize' if size > self.cap else 'duplicate', bytes=size,
                  priority_tokens=None, value_ms=None)
            return
        priority = min(loaded_tokens, pages * page_size)
        compute = cost = value = None
        if model is not None:
            compute = model['recompute_per_token_ms'] * priority
            cost = (model['restore_startup_ms'] +
                    (model['restore_per_mib_ms'] + model['occupancy_price_ms_per_mib']) * size / MIB)
            value = compute - cost
            if not all(math.isfinite(x) for x in (compute, cost, value)):
                raise ValueError('Rev12 nonfinite modeled value')
        if (self.gate == 'positive_value' or (self.gate == 'value_only' and self.strategy == 'value')) and value <= 0:
            trace(event='rev10_retention_decision', policy=self.strategy, rid=request.rid,
                  decision='nonpositive', bytes=size, priority_tokens=priority, value_ms=value)
            return
        score = priority if self.strategy == 'tokens' else (value if self.strategy == 'value' else None)
        pressure = sum(h.byte_count for h in self.holds.values())
        entries = len(self.holds)
        victims = []
        candidates = (self.holds.items() if self.strategy == 'fifo' else
                      sorted(self.holds.items(), key=lambda e: e[1].density))
        for victim, hold in candidates:
            if pressure + size <= self.cap and entries < self.max_requests:
                break
            if self.strategy != 'fifo' and score / size <= hold.density:
                trace(event='rev10_retention_decision', policy=self.strategy, rid=request.rid,
                      decision='density', bytes=size, priority_tokens=priority, value_ms=value)
                return
            victims.append(victim)
            pressure -= hold.byte_count
            entries -= 1
        if pressure + size > self.cap or entries >= self.max_requests:
            trace(event='rev10_retention_decision', policy=self.strategy, rid=request.rid,
                  decision='capacity', bytes=size, priority_tokens=priority, value_ms=value)
            return
        pin = self.tree.inc_host_lock_ref(node).to_dec_params()
        for victim in victims:
            self.release(victim, 'capacity')
        self.holds[request] = Hold(node, pin, size, self.admissions, priority, value, score)
        trace(event='rev9_policy_hold', rid=request.rid, node=node, tokens=loaded_tokens,
              bytes=size, resident_bytes=pressure + size, priority_tokens=priority,
              predicted_recompute_ms=compute, predicted_marginal_cost_ms=cost)
        trace(event='rev10_retention_decision', policy=self.strategy, rid=request.rid,
              decision='hold', bytes=size, priority_tokens=priority, value_ms=value,
              victim_rids=[v.rid for v in victims], resident_bytes=pressure + size)


def install(path):
    from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    cfg = json.loads(Path(path).read_text())
    validate_config(cfg)
    runtime_mode = os.getenv('REV9_CODEC')
    if runtime_mode and runtime_mode != cfg['codec_mode']:
        raise ValueError('Rev12 codec_mode differs from runtime REV9_CODEC')
    if any(getattr(UnifiedRadixCache, name, False) for name in
           ('_rev11_retention_installed', '_rev12_retention_installed')):
        raise RuntimeError('a Rev11/Rev12 retention policy is already installed')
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
            raise RuntimeError('Rev12 retention requires native Rust cache-mode HiCache')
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
    UnifiedRadixCache._rev12_retention_installed = True
    trace(event='rev10_retention_installed', policy=cfg['strategy'], codec_mode=cfg['codec_mode'],
          runtime_mode=runtime_mode, capacity_bytes=cfg['capacity_mib'] * MIB,
          max_requests=cfg['max_requests'], max_admissions=cfg['max_admissions'],
          admission_gate=cfg.get('admission_gate', 'value_only'), configured_tp_size=cfg['tp_size'],
          config_sha256=hashlib.sha256(canonical).hexdigest(),
          value_model_source=(cfg['value_model']['source'] if cfg.get('value_model') else None),
          frame_accounting='runtime_pool_self_consistency_not_micro_calibration')
