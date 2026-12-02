"""Use owned-directory occupancy for the existing NIXL grouped L3 cleaner."""
import functools
import json
import os
import subprocess
import threading
import time

from rev17_metrics import _physical

CACHE_ROOT = "/ssd/cache"
GIB = 1024**3
HIGH = int(os.environ["OSDI_SSD_HIGH_GIB"]) * GIB
LOW = int(os.environ["OSDI_SSD_LOW_GIB"]) * GIB
CEILING = int(os.environ["OSDI_SSD_CAP_GIB"]) * GIB
if not 0 < LOW < HIGH < CEILING:
    raise ValueError("SSD watermarks must satisfy 0 < low < high < cap")
_LOCK = threading.Lock()
_ACTIVE_DELETES = None


def cleaner_active():
    return int(_ACTIVE_DELETES is not None)


def emit(event, **fields):
    row = {"event": event, "time_unix_ns": time.time_ns(), "pid": os.getpid(), **fields}
    payload = (json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode()
    with _LOCK:
        fd = os.open(os.environ["REV18_SSD_TRACE"], os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            # A cleanup batch can exceed one OS write. Hold the lock until the
            # full record is committed so a live guard can ignore a partial tail.
            pos = 0
            while pos < len(payload):
                n = os.write(fd, payload[pos:])
                if n <= 0:
                    raise OSError("SSD telemetry write made no progress")
                pos += n
        finally:
            os.close(fd)


def allocated_bytes(path):
    if os.path.realpath(path) != CACHE_ROOT:
        raise ValueError(f"unexpected SSD cache root: {path}")
    raw = subprocess.check_output(
        ["du", "--summarize", "--one-file-system", "--block-size=1", "--", path],
        stderr=subprocess.STDOUT, timeout=4, text=True)
    fields = raw.split(maxsplit=1)
    if not fields or not fields[0].isdigit():
        raise ValueError("du returned no allocated byte count")
    return int(fields[0])


def install():
    global _ACTIVE_DELETES
    from sglang.srt.mem_cache.storage.nixl import nixl_cleaner as native
    from rev15_config import cpus

    if not os.environ.get("REV18_SSD_TRACE"):
        raise RuntimeError("REV18_SSD_TRACE is required")
    if getattr(native.HiCacheL3Cleaner, "_rev18_installed", False):
        raise RuntimeError("Rev18 SSD policy installed twice")
    cleaner = native.HiCacheL3Cleaner
    old_init, old_loop, old_tick = cleaner.__init__, cleaner._loop, cleaner._tick
    old_unlink = native._safe_unlink

    @functools.wraps(old_init)
    def init(self, *args, **kwargs):
        old_init(self, *args, **kwargs)
        if len(self.storage_dirs) != 1 or os.path.realpath(self.storage_dirs[0]) != CACHE_ROOT:
            raise ValueError(f"Rev18 requires a single owned SSD cache: {self.storage_dirs}")
        self.high_watermark = 100 * HIGH / CEILING
        self.low_watermark = 100 * LOW / CEILING

    def usage(self, path):
        try:
            allocated = allocated_bytes(path)
        except Exception as exc:
            emit("rev18_ssd_measurement_error", path=path, error=repr(exc))
            raise
        fields = {"path": path, "allocated_bytes": allocated, "high_bytes": HIGH,
                  "low_bytes": LOW, "ceiling_bytes": CEILING}
        emit("rev18_ssd_measure", **fields)
        if allocated >= CEILING:
            emit("rev18_ssd_breach", **fields)
        return 100 * allocated / CEILING

    @functools.wraps(old_loop)
    def loop(self):
        try:
            requested = set(cpus(os.environ["REV15_CODEC_CPUS"]))
            os.sched_setaffinity(0, requested)
            if set(os.sched_getaffinity(0)) != requested:
                raise RuntimeError("SSD cleaner affinity mismatch")
            emit("rev18_ssd_cleaner_ready", path=CACHE_ROOT, cpus=sorted(requested),
                 high_bytes=HIGH, low_bytes=LOW, ceiling_bytes=CEILING)
        except Exception as exc:
            emit("rev18_ssd_measurement_error", path=CACHE_ROOT, error=repr(exc))
            return
        return old_loop(self)

    @functools.wraps(old_tick)
    def tick(self):
        global _ACTIVE_DELETES
        deleted = []
        with _LOCK:
            if _ACTIVE_DELETES is not None:
                raise RuntimeError("multiple Rev18 cleaner ticks in one process")
            _ACTIVE_DELETES = deleted
        try:
            return old_tick(self)
        finally:
            with _LOCK:
                _ACTIVE_DELETES = None
            if deleted:
                emit("rev18_ssd_cleaner_deleted", path=CACHE_ROOT, files=deleted)

    @functools.wraps(old_unlink)
    def unlink(path):
        if not os.path.abspath(path).startswith(CACHE_ROOT + os.sep):
            raise ValueError("attempted cleanup outside the owned SSD cache")
        removed, size = old_unlink(path)
        if removed:
            record = {**_physical(os.path.basename(path)), "bytes": size,
                      "time_unix_ns": time.time_ns()}
            with _LOCK:
                if _ACTIVE_DELETES is not None:
                    _ACTIVE_DELETES.append(record)
        return removed, size

    cleaner.__init__ = init
    cleaner._disk_usage_pct = usage
    cleaner._loop = loop
    cleaner._tick = tick
    native._safe_unlink = unlink
    cleaner._rev18_installed = True
