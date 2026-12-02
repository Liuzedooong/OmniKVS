"""Strict process-local configuration for the shared Rev15 experiment backend.

Configuration is immutable at installation. Capacity is a physical byte budget,
not a claim that SGLang's logical --hicache-size equals allocated Host memory.
"""
from __future__ import annotations
from dataclasses import dataclass
import os

MIB = 1024 ** 2
MODES = frozenset(('OFF', 'NATIVE_RAW', 'GG', 'CG', 'CC'))


def integer(env, key, default, lo, hi):
    value = env.get(key, str(default))
    if not isinstance(value, str) or not value.isascii() or not value.isdecimal():
        raise ValueError(f'{key} must be a decimal integer')
    result = int(value)
    if not lo <= result <= hi:
        raise ValueError(f'{key} outside [{lo}, {hi}]')
    return result


def cpus(value):
    if not value:
        return ()
    selected = set()
    for term in value.split(','):
        pair = term.split('-')
        if len(pair) not in (1, 2) or any(not p.isascii() or not p.isdecimal() for p in pair):
            raise ValueError('CPU affinity must be a comma-separated integer/range list')
        lo, hi = int(pair[0]), int(pair[-1])
        if hi < lo or hi > 65535:
            raise ValueError('invalid CPU range')
        selected.update(range(lo, hi + 1))
    return tuple(sorted(selected))


@dataclass(frozen=True)
class Configuration:
    mode: str
    raw_pool_bytes: int
    restore_bytes: int
    host_total_cap_bytes: int
    cpu_workers: int
    cpu_total_threads: int
    compute_cpus: tuple
    codec_cpus: tuple
    trace_path: str | None
    quiescence_path: str | None

    @property
    def compressed(self):
        return self.mode in ('GG', 'CG', 'CC')

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        mode = env.get('REV15_MODE')
        if mode not in MODES:
            raise ValueError('REV15_MODE must be OFF, NATIVE_RAW, GG, CG, or CC')
        for key in ('REV8_ASYNC_HOST', 'REV13_CG_PIPELINE', 'REV13_CG_RELEASE'):
            if env.get(key, '0') != '0':
                raise ValueError(f'legacy entry point {key} must be disabled')
        raw = integer(env, 'REV15_RAW_POOL_MB', 8192, 64, 65536) * MIB
        restore = integer(env, 'REV9_RESTORE_MB', 1408, 64, 65536) * MIB
        host_cap = integer(env, 'REV15_HOST_TOTAL_MB', 24576, 256, 131072) * MIB
        workers = integer(env, 'REV15_CPU_WORKERS', 4, 2, 32)
        total = integer(env, 'REV15_CPU_TOTAL_THREADS', 8, 2, 128)
        if total < workers or total % workers:
            raise ValueError('total CPU codec threads must divide across workers')
        if mode in ('GG', 'CG', 'CC') and raw + restore >= host_cap:
            raise ValueError('raw and restore budgets leave no retained Host capacity')
        compute, codec = cpus(env.get('REV15_COMPUTE_CPUS')), cpus(env.get('REV15_CODEC_CPUS'))
        if set(compute) & set(codec):
            raise ValueError('foreground and codec CPU sets must be disjoint')
        if codec and len(codec) < total:
            raise ValueError('codec CPU affinity smaller than native thread budget')
        for key in ('REV15_TRACE', 'REV15_QUIESCENCE_PATH'):
            if env.get(key) and not os.path.isabs(env[key]):
                raise ValueError(f'{key} must be absolute')
        return cls(mode, raw, restore, host_cap, workers, total, compute, codec,
                   env.get('REV15_TRACE'), env.get('REV15_QUIESCENCE_PATH'))


def bind_compute_thread(config):
    """Apply before framework imports; new frontend threads inherit this mask."""
    if not config.compute_cpus:
        return None
    if not hasattr(os, 'sched_setaffinity'):
        raise RuntimeError('requested foreground CPU affinity is unavailable')
    os.sched_setaffinity(0, config.compute_cpus)
    effective = tuple(sorted(os.sched_getaffinity(0)))
    if effective != config.compute_cpus:
        raise RuntimeError('effective foreground affinity differs from request')
    return effective
