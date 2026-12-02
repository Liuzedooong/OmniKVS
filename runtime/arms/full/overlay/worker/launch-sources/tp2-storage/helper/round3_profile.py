"""Bounded per-thread wall and CPU time counters for the capture diagnostics."""
from collections import defaultdict
import os
from threading import current_thread, local
from time import monotonic_ns, thread_time_ns, time
import json

LOCAL = local()
_ENABLED = os.environ.get('OSDI_TP8_REPLAY_PREFILL_ONLY') != '1'


def stamp():
    return (monotonic_ns(), thread_time_ns()) if _ENABLED else None


def record(phase, start):
    if start is None:
        return
    end = stamp()
    counters = getattr(LOCAL, "counters", None)
    if counters is None:
        counters = LOCAL.counters = defaultdict(lambda: [0, 0, 0])
        LOCAL.last = end[0]
    cell = counters[phase]
    cell[0] += 1
    cell[1] += end[0] - start[0]
    cell[2] += end[1] - start[1]
    if end[0] - LOCAL.last >= 1_000_000_000:
        flush()


def flush():
    counters = getattr(LOCAL, "counters", None)
    if not counters:
        return
    path = os.environ.get("REV15_TRACE")
    if not path:
        return
    data = dict(event="tp2_capture_cpu_profile", pid=os.getpid(), time_unix=time(),
                monotonic_ns=monotonic_ns(), thread=current_thread().name,
                totals={key: tuple(value) for key,value in counters.items()})
    raw = (json.dumps(data, separators=(",", ":")) + "\n").encode()
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC, 0o644)
        try:
            os.write(fd, raw)
        finally:
            os.close(fd)
    except OSError:
        return
    LOCAL.last = data["monotonic_ns"]
