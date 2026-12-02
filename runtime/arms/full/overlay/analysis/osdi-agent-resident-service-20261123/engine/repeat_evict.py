"""Targeted native leaf reclamation for a short mixed Device/Host qualification."""
import hashlib
import json
from pathlib import Path
import os

import torch
from sglang.srt.mem_cache.unified_cache.components.base import ComponentType
import resident

FINISHED = set()
OBSERVED = set()
PARENTS = {}
RUN = Path(os.environ["RESIDENT_RUN"])


def maybe_evict(scheduler, running):
    marker = RUN / "evict-request"
    if not marker.exists():
        return
    action = json.loads(marker.read_text())
    name, node = action["arm"], action["node"]
    if name in FINISHED:
        return
    if running is not None and any(not r.finished() for r in running.reqs):
        return
    cache = scheduler.tree_cache
    tree = cache.tree_core
    assert not cache.is_chunk_cache()
    if name == "packed":
        geometry = tree.validate_buffer_backup(node, 4096)
        assert geometry is not None
        parent = geometry.parent_node_id
        PARENTS[node] = parent
        victim = node
    else:
        assert name == "native" and "packed" in FINISHED
        assert tree.is_full_device_evicted(node)
        parent = PARENTS[node]
        victim = parent
    assert tree.validate_buffer_backup(parent, 4096) is not None
    assert cache.is_backuped(node) and cache.is_backuped(parent)
    assert not tree.is_full_device_evicted(parent)
    torch.cuda.synchronize()
    allocator = scheduler.token_to_kv_pool_allocator
    before = allocator.available_size()
    tracker = {component.component_type: 0 for component in cache._components_tuple}
    assert cache._evict_device_leaf(victim, tracker) is None
    after = allocator.available_size()
    assert after - before == 4096
    assert tree.is_full_device_evicted(node)
    assert tree.is_full_device_evicted(parent) == (name == "native")
    assert tree.component_has_host_value_only(node, ComponentType.MAMBA)
    resident.write("graph_qualification_forced_evict", arm=name, before=before, after=after,
                   returned_full=after - before, retained_device_tokens=4096 if name == "packed" else 0,
                   endpoint=node, parent=parent)
    observe_validated(cache)
    FINISHED.add(name)
    (RUN / f"{name}-evict-complete").touch()


def observe_validated(cache):
    restore = cache.cache_controller.l2_transfer_engine.rev9_restore
    if getattr(restore, "_qual_equal_hq_observer", False):
        return
    original = restore.get

    def get(tree, req, anchor):
        ticket, status = original(tree, req, anchor)
        if (status == 0 and ticket is not None and req.rid in
                {"resident-graph-native", "resident-graph-packed"} and req.rid not in OBSERVED):
            from candidate_source import _sources, _layout
            OBSERVED.add(req.rid)
            transfers = _sources(tree, req, anchor, 8192)
            assert transfers is not None
            data = ticket.future.result()
            layout = _layout(tree, *transfers, data)
            assert layout is not None
            banks, _, states = layout
            fingerprints, payloads, crcs = [], [], []
            framing = resident.framing
            upper = framing.ALIGN + resident.LAYOUT.payload_bytes
            for bank in banks:
                hashes, payload_hash, bank_crcs = hashlib.sha256(), hashlib.sha256(), []
                for frame in bank:
                    encoded = memoryview(frame.numpy())
                    header = encoded[:framing.HEADER.size]
                    hashes.update(encoded)
                    payload_hash.update(header)
                    payload_hash.update(encoded[framing.ALIGN:upper])
                    bank_crcs.append(framing.HEADER.unpack(header)[-1])
                fingerprints.append(hashes.hexdigest())
                payloads.append(payload_hash.hexdigest())
                crcs.append(bank_crcs)
            sources = {source.value.data_ptr(): source for source in data.plan.sources}
            ordered = [sources[frame.data_ptr()] for bank in banks for frame in bank] + states
            identities = [[s.key, s.value.data_ptr(),
                           getattr(s.lease, "ticket_id", None), getattr(s.lease, "generation", None)]
                          for s in ordered]
            resident.write("graph_qualification_hq_source", rid=req.rid, anchor=anchor,
                           source_shape=[len(x) for x in banks], banks_sha256=fingerprints,
                           payload_sha256=payloads, frame_crc32=crcs, source_identity=identities,
                           state_sha256=[resident.sha(x.value) for x in states])
        return ticket, status

    restore.get = get
    restore._qual_equal_hq_observer = True
