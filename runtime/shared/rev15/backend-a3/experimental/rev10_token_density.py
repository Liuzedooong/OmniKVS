"""GG prefetch retention ranked by effective loaded tokens per charged byte.

Shares Rev9's install hooks, lock lifetime and limits; does not consult a
cost model. Predicted-value trace fields are null, not token-valued proxies.
"""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import rev9_prefetch_value as rev9
from rev10_prefetch_retention import check_frame_sizes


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


class PrefetchRetention(rev9.PrefetchRetention):
    def __init__(self, tree, cfg):
        if cfg.get('strategy') != 'tokens' or cfg.get('codec_mode', 'GG') != 'GG':
            raise ValueError('token-density retention requires strategy=tokens and GG')
        self.tree = tree
        self.model = cfg['micro']['models']
        self.cap = int(cfg['capacity_mib']) * rev9.MIB
        self.max_requests = int(cfg['max_requests'])
        self.horizon = int(cfg['max_admissions'])
        self.holds = {}
        self.admissions = 0

    def consider(self, request, node, loaded_tokens):
        from sglang.srt.mem_cache.hicache_storage import PoolName

        kv, aux = self.tree.tree_core.build_load_back_spec(node)
        mamba = {i for ts in aux.values() for t in ts if t.name == PoolName.MAMBA
                 for i in t.host_indices.tolist()}
        pages = len(kv.host_indices) // self.tree.page_size
        if not (pages and mamba and loaded_tokens):
            rev9.trace(event='rev10_retention_decision', policy='tokens', rid=request.rid,
                       decision='incomplete', priority_tokens=None, value_ms=None)
            return
        counts = {'attention_k': pages, 'attention_v': pages,
                  'recurrent': len(mamba), 'conv': len(mamba)}
        size = sum(self.model[f'GG/{kind}']['frame_bytes_per_object'] * n
                   for kind, n in counts.items())
        actual_size = check_frame_sizes(self.tree, self.model, 'GG', counts, request.rid)
        if size <= 0 or actual_size != size:
            raise ValueError('invalid token-density checkpoint size')
        if size > self.cap or request in self.holds:
            rev9.trace(event='rev10_retention_decision', policy='tokens', rid=request.rid,
                       decision='oversize' if size > self.cap else 'duplicate',
                       bytes=size, priority_tokens=None, value_ms=None)
            return
        priority_tokens = min(loaded_tokens, pages * self.tree.page_size)
        if priority_tokens <= 0:
            rev9.trace(event='rev10_retention_decision', policy='tokens', rid=request.rid,
                       decision='nonpositive', bytes=size,
                       priority_tokens=priority_tokens, value_ms=None)
            return
        pressure = sum(h.byte_count for h in self.holds.values())
        entries = len(self.holds)
        victims = []
        for candidate, hold in sorted(self.holds.items(), key=lambda entry: entry[1].density):
            if pressure + size <= self.cap and entries < self.max_requests:
                break
            if priority_tokens / size <= hold.density:
                rev9.trace(event='rev10_retention_decision', policy='tokens', rid=request.rid,
                           decision='density', bytes=size,
                           priority_tokens=priority_tokens, value_ms=None)
                return
            victims.append(candidate)
            pressure -= hold.byte_count
            entries -= 1
        if pressure + size > self.cap or entries >= self.max_requests:
            rev9.trace(event='rev10_retention_decision', policy='tokens', rid=request.rid,
                       decision='capacity', bytes=size,
                       priority_tokens=priority_tokens, value_ms=None)
            return
        pin = self.tree.inc_host_lock_ref(node).to_dec_params()
        for victim in victims:
            self.release(victim, 'capacity')
        self.holds[request] = Hold(node, pin, size, priority_tokens, self.admissions)
        rev9.trace(event='rev9_policy_hold', rid=request.rid, node=node, tokens=loaded_tokens,
                   bytes=size, resident_bytes=pressure + size,
                   priority_tokens=priority_tokens,
                   predicted_recompute_ms=None, predicted_marginal_cost_ms=None)
        rev9.trace(event='rev10_retention_decision', policy='tokens', rid=request.rid,
                   decision='hold', bytes=size, priority_tokens=priority_tokens,
                   value_ms=None, victim_rids=[victim.rid for victim in victims],
                   resident_bytes=pressure + size)


def install(path):
    cfg = json.loads(Path(path).read_text())
    if cfg.get('strategy') != 'tokens' or cfg.get('codec_mode', 'GG') != 'GG':
        raise ValueError('token-density retention requires strategy=tokens and GG')
    runtime_mode = os.getenv('REV9_CODEC')
    if runtime_mode and runtime_mode != 'GG':
        raise ValueError('token-density retention requires runtime REV9_CODEC=GG')
    canonical = json.dumps(cfg, sort_keys=True, separators=(',', ':'),
                           ensure_ascii=False, allow_nan=False).encode('utf-8')
    rev9.PrefetchRetention = PrefetchRetention
    rev9.install(path)
    rev9.trace(event='rev10_retention_installed', policy='tokens', codec_mode='GG',
               runtime_mode=runtime_mode, capacity_bytes=int(cfg['capacity_mib']) * rev9.MIB,
               max_requests=int(cfg['max_requests']), max_admissions=int(cfg['max_admissions']),
               config_sha256=hashlib.sha256(canonical).hexdigest())
