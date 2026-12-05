"""Full-only exact event census; aggregate four successful per-frame records.

Error, restore, credit, Host/SSD and rolling records are never filtered.
Counts describe calls to the two named Host trace writers, not residency logs.
"""
import atexit
from collections import Counter
import json
import os
from pathlib import Path
from threading import Lock
import time
from full_v2_trace_format import EVENT, SCHEMA, PHASES, OWNER_FIELDS
from full_v4_trace_io import append as _append, flush as _flush_io

AGGREGATED = frozenset(("rev15_frame_enqueued", "rev15_frame_captured",
                       "rev15_cpu_job_submitted", "rev15_frame_sealed"))
NUMERIC = ("raw_bytes", "staging_bytes", "raw_freed_bytes", "codec_s", "crc_s", "verify_crc_s")
_LOCK = Lock()
_COUNTS = Counter()
_PHASES = {}
_SOURCES = set()
_LAST = 0
_LAST_EVENT = None
_WRITES = 0
_WRITE_ERRORS = 0
_FRAME_BATCHES = {}
_COMPACT_WRITTEN = 0


def _write_frame_batches_locked(path, sequences=None):
    global _WRITE_ERRORS, _COMPACT_WRITTEN
    selected = tuple(_FRAME_BATCHES) if sequences is None else sequences
    for sequence in selected:
        batch = _FRAME_BATCHES.get(sequence)
        if not batch:
            continue
        row = dict(event=EVENT, schema=SCHEMA, pid=batch["pid"], time_unix=time.time(),
                   sequence=sequence, owners=batch["owners"],
                   phase_records=batch["count"],
                   frames=[[list(key), generation, phases]
                           for (key, generation), phases in batch["frames"].items()])
        data = (json.dumps(row, separators=(",", ":"), allow_nan=False)+"\n").encode()
        try:
            _append(path, data)
        except OSError:
            _WRITE_ERRORS += 1
            continue
        _COMPACT_WRITTEN += batch["count"]
        del _FRAME_BATCHES[sequence]


def append_raw(path, data):
    global _WRITE_ERRORS
    with _LOCK:
        try:
            _append(path, data)
        except OSError:
            _WRITE_ERRORS += 1
            raise


def record(event, fields, source):
    global _LAST_EVENT
    aggregate = event in AGGREGATED
    # A failure must remain a raw record even if a caller mistakenly uses a
    # normally successful phase name. Its occurrence still enters the census.
    if fields.get("error") is not None or fields.get("failed"):
        aggregate = False
    if event in PHASES and not all(name in fields for name in
            (*OWNER_FIELDS, "sequence", "frame_key", "frame_generation")):
        aggregate = False
    now = time.monotonic_ns()
    wall = fields.get("time_unix", time.time())
    with _LOCK:
        _COUNTS[event] += 1
        _SOURCES.add(source)
        _LAST_EVENT = now
        if aggregate:
            key = (event, str(fields.get("component")), str(fields.get("representation")))
            item = _PHASES.setdefault(key, {"count": 0, "first_ns": now, "last_ns": now,
                                           "first_sequence": fields.get("sequence"),
                                           "last_sequence": fields.get("sequence"),
                                           "sums": {}, "numeric_samples": {}})
            item["count"] += 1
            item["last_ns"] = now
            item["last_sequence"] = fields.get("sequence")
            for name in NUMERIC:
                value = fields.get(name)
                if type(value) in (int, float):
                    item["sums"][name] = item["sums"].get(name, 0) + value
                    item["numeric_samples"][name] = item["numeric_samples"].get(name, 0) + 1
            if event in PHASES:
                batch = _FRAME_BATCHES.setdefault(fields["sequence"],
                    {"owners": [], "owner_index": {}, "frames": {}, "count": 0,
                     "pid": fields.get("pid", os.getpid())})
                identity = tuple(fields[name] for name in OWNER_FIELDS)
                if identity not in batch["owner_index"]:
                    batch["owner_index"][identity] = len(batch["owners"])
                    batch["owners"].append(identity)
                key = (tuple(fields["frame_key"]), fields["frame_generation"])
                batch["frames"].setdefault(key, []).append(
                    (PHASES.index(event), batch["owner_index"][identity], wall))
                batch["count"] += 1
        if event == "rev15_ticket_seal_complete":
            _write_frame_batches_locked(os.environ["REV15_TRACE"], (fields["sequence"],))
    return not aggregate


def flush(*, force=False, reason="scheduler_tick", final_exit=False, durable=False):
    global _LAST, _WRITES, _WRITE_ERRORS
    path = os.environ.get("REV15_TRACE")
    if not path:
        return
    now = time.monotonic_ns()
    if not force and now - _LAST < 5_000_000_000:
        return
    with _LOCK:
        if not _COUNTS:
            return
        _write_frame_batches_locked(path)
        try:
            _flush_io(path, durable=durable or final_exit)
        except OSError:
            _WRITE_ERRORS += 1
        row = {"schema": "full_v2_host_trace_census_v1", "pid": os.getpid(),
               "monotonic_ns": now, "last_event_monotonic_ns": _LAST_EVENT,
               "reason": reason, "final_exit": final_exit,
               "scope": sorted(_SOURCES), "event_counts": dict(_COUNTS),
               "aggregated_event_names": sorted(AGGREGATED),
               "aggregated_record_count": sum(item["count"] for item in _PHASES.values()),
               "phases": [{"event": key[0], "component": key[1], "representation": key[2], **value}
                          for key, value in sorted(_PHASES.items())],
               "successful_snapshot_writes_before_this": _WRITES}
        row.update(compact_phase_records_written=_COMPACT_WRITTEN,
                   compact_phase_records_pending=sum(batch["count"] for batch in _FRAME_BATCHES.values()),
                   write_errors=_WRITE_ERRORS,
                   compact_ack_phase_fields_preserved=True)
    target = Path(path).parent / f"full-v2-summary-{os.getpid()}.json"
    temporary = target.with_suffix(".json.tmp")
    try:
        temporary.write_text(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        temporary.replace(target)
    except OSError:
        _WRITE_ERRORS += 1
        return
    _WRITES += 1
    _LAST = now


atexit.register(lambda: flush(force=True, reason="python_exit", final_exit=True))
