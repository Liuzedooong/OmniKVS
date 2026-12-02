"""Short correctness fixture for true published-node eviction and page reuse."""
import json
import os
from pathlib import Path

from sglang.srt.mem_cache.unified_cache.components.base import ComponentType

import resident

RUN = Path(os.environ["RESIDENT_RUN"])
BODY = "mirror-request-requiring-native-slots"
PACKED = "mirror-live-packed"
ACTIONS = set()
PARENT = None


def maybe_evict(scheduler, running):
    global PARENT
    path = RUN / "mirror-control"
    if not path.exists():
        return
    action, node = json.loads(path.read_bytes())
    if action in ACTIONS:
        return
    cache = scheduler.tree_cache
    tree = cache.tree_core
    if action == "initial":
        state = tree.validate_buffer_backup(node, 4096)
        assert state is not None
        PARENT = state.parent_node_id
        victim = node
    else:
        assert "initial" in ACTIONS and action == "revoke"
        if running is None or not any(r.rid == PACKED and not r.finished() for r in running.reqs):
            return
        assert tree.is_full_device_evicted(node)
        victim = PARENT
    assert cache.is_backuped(node) and cache.is_backuped(PARENT)
    assert tree.validate_buffer_backup(victim, 4096) is not None
    value = tree.get_component_device_value(victim, ComponentType.FULL)
    ids = resident.page_ids(value[::resident.P] // resident.P)
    alloc = scheduler.token_to_kv_pool_allocator
    old = alloc.available_size()
    tracker = {c.component_type: 0 for c in cache._components_tuple}
    assert cache._evict_device_leaf(victim, tracker) is None
    new = alloc.available_size()
    assert tree.is_full_device_evicted(victim) and new - old == 4096
    resident.write("mirror_qualify_evict", phase=action, node=victim, before=old,
                   after=new, physical_pages=ids, active_packed=bool(resident.ACTIVE))
    ACTIONS.add(action)
    (RUN / f"mirror-{action}-complete").touch()


def record_extent(batch, out):
    start = 0
    for req in batch.reqs:
        end = start + req.extend_range.length
        if req.rid == BODY:
            pages = resident.page_ids(out[start:end] // resident.P)
            resident.write("mirror_qualify_reuser", rid=BODY, physical_pages=pages,
                           tokens=end-start, active_packed=bool(resident.ACTIVE))
        start = end
    assert start == len(out)
