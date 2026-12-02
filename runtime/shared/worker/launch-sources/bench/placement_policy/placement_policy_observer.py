"""Bounded read-only endpoint lifecycle observer for GG/CG placement trials.

This module does not build backup/load specs, allocate cache memory, wait on
CUDA, or infer a capture generation from a node handle. Native page hashes are
used when present; unhashed endpoints remain UNKNOWN. Frame generations belong
to the admission/pipeline trace and join through intent, node, and sequence.
"""
import atexit
from collections import OrderedDict
import functools
import hashlib
import itertools
import json
import os
import threading
import time

_INSTALLED = False
_LOCAL = threading.local()
_LOCK = threading.Lock()
_ACTION_IDS = itertools.count(1)
_TRACKED = OrderedDict()
_MAX_TRACKED = 512
_MAX_ACTION_NODES = 32
_HOST_WATCH = 32
_MAX_EVENTS = 30000
_STATS = {"events": 0, "event_errors": 0, "dropped_events": 0,
          "snapshot_errors": 0, "snapshot_ns": 0, "emit_ns": 0}


def _digest(value):
    return hashlib.sha256(str(value).encode("utf8")).hexdigest()


def _emit(event, _force=False, **fields):
    path = os.environ.get("OSDI_PLACEMENT_TRACE")
    if not path:
        return
    start = time.monotonic_ns()
    try:
        with _LOCK:
            if _STATS["events"] >= _MAX_EVENTS and not _force:
                _STATS["dropped_events"] += 1
                return
            data = (json.dumps({"event": event, "pid": os.getpid(),
                               "time_unix_ns": time.time_ns(),
                               "monotonic_ns": time.monotonic_ns(), **fields},
                              sort_keys=True, allow_nan=False) + "\n").encode()
            fd = os.open(path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o644)
            try:
                if os.write(fd, data) != len(data):
                    raise OSError("short observer write")
            finally:
                os.close(fd)
            _STATS["events"] += 1
    except BaseException:
        _STATS["event_errors"] += 1
    finally:
        _STATS["emit_ns"] += time.monotonic_ns() - start


def current_action_context():
    """Optional admission bridge; return values, never mutable observer state."""
    ctx = getattr(_LOCAL, "context", None)
    return dict(ctx) if ctx is not None else None


def _producer_rid():
    try:
        import rev17_metrics
        value = getattr(rev17_metrics._LOCAL, "rid", None)
        return str(value) if value is not None else None
    except BaseException:
        return None


def _node_ids(nodes):
    values = list(nodes or ())
    return [int(n) for n in values[:_MAX_ACTION_NODES]], len(values)


def _remember(tree, node):
    key = (id(tree), int(node))
    _TRACKED[key] = None
    _TRACKED.move_to_end(key)
    while len(_TRACKED) > _MAX_TRACKED:
        _TRACKED.popitem(last=False)


def _host_state(tree, node):
    result = {"node": int(node), "host_snapshot": "UNKNOWN"}
    try:
        values = tree.tree_core._binding.rev15_pending_host_frames(node)
        if not isinstance(values, tuple) or len(values) != 2:
            return result
        # These are native Host index tensors. numel reads shape metadata only.
        result.update(host_snapshot="OBSERVED",
                      full_host_indices=0 if values[0] is None else int(values[0].numel()),
                      mamba_host_indices=0 if values[1] is None else int(values[1].numel()))
    except BaseException as exc:
        result["error"] = type(exc).__name__
    return result


def _snapshot_node(tree, node):
    start = time.monotonic_ns()
    result = {"node": int(node), "identity": "UNKNOWN",
              "capture_generation": None, "generation_source": "PIPELINE_TRACE_REQUIRED"}
    try:
        core = tree.tree_core
        own = core.get_hash_values(node)
        tail = own[-1] if own else None
        if tail is not None:
            result.update(identity="NATIVE_STORAGE_PAGE_DIGEST",
                          endpoint_page_digest=_digest(tail),
                          own_hashed_pages=len(own))
        else:
            result["identity_reason"] = "native_hash_not_available"
        result["backuped_identity_registered"] = bool(core.is_backuped(node))
        result["full_device_evicted"] = bool(core.is_full_device_evicted(node))
        result.update(_host_state(tree, node))
        # A native external node handle is not a frame/capture generation.
        result["node_handle_semantics"] = "MONOTONIC_EXTERNAL_HANDLE"
        _remember(tree, node)
    except BaseException as exc:
        _STATS["snapshot_errors"] += 1
        result["error"] = type(exc).__name__
    finally:
        _STATS["snapshot_ns"] += time.monotonic_ns() - start
    return result


def _snapshots(tree, nodes):
    try:
        ids, count = _node_ids(nodes)
        return {"node_count": count, "nodes_truncated": count > len(ids),
                "nodes": [_snapshot_node(tree, n) for n in ids]}
    except BaseException as exc:
        _STATS["snapshot_errors"] += 1
        return {"node_count": None, "nodes_truncated": True, "nodes": [],
                "observation_error": type(exc).__name__}


def _pending_nodes(tree, ack_id):
    try:
        pending = tree.ongoing_write_through.get(ack_id)
        if pending is None:
            return []
        return list(dict.fromkeys([pending.node_id, *pending.publish_node_ids]))
    except BaseException:
        return []


def _intent_id(tree):
    try:
        admission = tree.cache_controller.l2_transfer_engine.rev9_backup.admission
        active = getattr(admission, "_active", None)
        return active.get("id") if isinstance(active, dict) else None
    except BaseException:
        return None


def _run_action(tree, action, call, proposed):
    prior = getattr(_LOCAL, "context", None)
    try:
        ids, count = _node_ids(action.node_ids)
    except BaseException:
        ids, count = [], None
    ctx = prior if prior is not None else {
        "observer_action_id": next(_ACTION_IDS), "producer_rid": _producer_rid(),
        "requested_nodes": ids, "requested_node_count": count}
    if "action_id" not in ctx:
        ctx = dict(ctx, action_id=ctx["observer_action_id"])
    _LOCAL.context = ctx
    if proposed:
        _emit("osdi_placement_native_action_proposed", **ctx, **_snapshots(tree, ids))
    start = time.monotonic_ns()
    try:
        result = call()
    except BaseException as exc:
        _emit("osdi_placement_native_action_error", **ctx, error=type(exc).__name__)
        raise
    else:
        if not proposed:
            _emit("osdi_placement_native_action_result", **ctx,
                  returned_tokens=result if isinstance(result, (int, float)) else None,
                  native_elapsed_ns=time.monotonic_ns() - start,
                  **_snapshots(tree, ids))
        return result
    finally:
        _LOCAL.context = prior


def _stats_at_exit():
    _emit("osdi_placement_observer_summary", _force=True, stats=dict(_STATS),
          tracked_nodes=len(_TRACKED))


def install():
    global _INSTALLED
    if _INSTALLED:
        raise RuntimeError("placement observer already installed")
    mode = os.environ.get("REV15_MODE")
    if mode not in ("GG", "CG") or not os.environ.get("OSDI_PLACEMENT_TRACE"):
        raise RuntimeError("placement observer requires GG/CG and explicit trace")
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as Tree
    from sglang.srt.mem_cache.unified_cache.cache_action import BackupKV
    names = ("_apply_cache_action", "_execute_and_commit_kv_backup",
             "_track_write_through_node", "_finish_write_through_ack",
             "_replace_pending_write_through_node", "write_backup_storage",
             "_evict_device_leaf", "_demote", "evict_host")
    old = {name: getattr(Tree, name) for name in names}
    if any(not callable(fn) for fn in old.values()):
        raise RuntimeError("native observer hook unavailable")

    @functools.wraps(old["_apply_cache_action"])
    def action(tree, item, *args, **kwargs):
        if not isinstance(item, BackupKV):
            return old["_apply_cache_action"](tree, item, *args, **kwargs)
        return _run_action(tree, item,
            lambda: old["_apply_cache_action"](tree, item, *args, **kwargs), True)

    @functools.wraps(old["_execute_and_commit_kv_backup"])
    def execute(tree, item, *args, **kwargs):
        return _run_action(tree, item,
            lambda: old["_execute_and_commit_kv_backup"](tree, item, *args, **kwargs), False)

    @functools.wraps(old["_track_write_through_node"])
    def track(tree, node_id, lock_params, publish_node_ids):
        result = old["_track_write_through_node"](tree, node_id, lock_params, publish_node_ids)
        _emit("osdi_placement_native_host_pending", **(current_action_context() or {}),
              intent_id=_intent_id(tree), ack_id=int(node_id),
              **_snapshots(tree, _pending_nodes(tree, node_id)))
        return result

    @functools.wraps(old["_finish_write_through_ack"])
    def finish(tree, ack_id):
        nodes = _pending_nodes(tree, ack_id)
        before = _snapshots(tree, nodes)
        result = old["_finish_write_through_ack"](tree, ack_id)
        _emit("osdi_placement_native_host_published", ack_id=int(ack_id),
              before=before, after=_snapshots(tree, nodes),
              publication="NATIVE_ACK_RETURNED")
        return result

    @functools.wraps(old["_replace_pending_write_through_node"])
    def split(tree, ack_id, old_node_id, new_node_ids):
        result = old["_replace_pending_write_through_node"](
            tree, ack_id, old_node_id, new_node_ids)
        ids, count = _node_ids(new_node_ids)
        _emit("osdi_placement_native_split", ack_id=int(ack_id),
              old_node_id=int(old_node_id), new_node_ids=ids,
              new_node_count=count, after=_snapshots(tree, _pending_nodes(tree, ack_id)))
        return result

    @functools.wraps(old["write_backup_storage"])
    def storage(tree, node_id):
        before = _snapshot_node(tree, node_id)
        operations_before = set(tree.ongoing_backup)
        result = old["write_backup_storage"](tree, node_id)
        submitted = [int(op) for op in set(tree.ongoing_backup) - operations_before]
        _emit("osdi_placement_native_storage_attempt", node=int(node_id),
              operation_ids=sorted(submitted), before=before,
              outcome="SUBMITTED" if submitted else "NO_NEW_OPERATION",
              no_submit_reason="UNOBSERVED" if not submitted else None)
        return result

    def victim_wrapper(name):
        @functools.wraps(old[name])
        def victim(tree, node_id, *args, **kwargs):
            before = _snapshot_node(tree, node_id)
            result = old[name](tree, node_id, *args, **kwargs)
            _emit("osdi_placement_native_device_victim", method=name,
                  before=before, after=_snapshot_node(tree, node_id))
            return result
        return victim

    @functools.wraps(old["evict_host"])
    def host_evict(tree, *args, **kwargs):
        ids = [node for (owner, node) in _TRACKED if owner == id(tree)][-_HOST_WATCH:]
        before = {n: _host_state(tree, n) for n in ids}
        result = old["evict_host"](tree, *args, **kwargs)
        after = {n: _host_state(tree, n) for n in ids}
        changed = [{"before": before[n], "after": after[n]} for n in ids if before[n] != after[n]]
        _emit("osdi_placement_native_host_eviction", watched_nodes=len(ids),
              coverage="RECENT_TRACKED_NODES_ONLY", watch_cap=_HOST_WATCH,
              requested_count=args[0] if args and isinstance(args[0], int) else None,
              component=str(args[1]) if len(args) > 1 else str(kwargs.get("component_type", "full")),
              freed_count=result if isinstance(result, int) else None, changed=changed)
        return result

    wrappers = {"_apply_cache_action": action, "_execute_and_commit_kv_backup": execute,
                "_track_write_through_node": track, "_finish_write_through_ack": finish,
                "_replace_pending_write_through_node": split, "write_backup_storage": storage,
                "_evict_device_leaf": victim_wrapper("_evict_device_leaf"),
                "_demote": victim_wrapper("_demote"), "evict_host": host_evict}
    for name, wrapper in wrappers.items():
        setattr(Tree, name, wrapper)
    _INSTALLED = True
    atexit.register(_stats_at_exit)
    _emit("osdi_placement_observer_installed", mode=mode,
          policy=os.environ.get("OSDI_PLACEMENT_POLICY"), hooks=list(wrappers),
          node_cap=_MAX_ACTION_NODES, tracked_cap=_MAX_TRACKED, host_watch_cap=_HOST_WATCH,
          event_cap=_MAX_EVENTS, identity="NATIVE_HASH_OR_UNKNOWN",
          mutation=False, cuda_synchronization=False)
