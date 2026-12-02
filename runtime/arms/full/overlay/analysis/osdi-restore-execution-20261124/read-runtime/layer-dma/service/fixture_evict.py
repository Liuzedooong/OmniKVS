"""Qualification-only setup on a drained worker with sealed native Host copies."""
import json
import os
from pathlib import Path

import resident
from sglang.srt.mem_cache.unified_cache.components.base import ComponentType


RUN = Path(os.environ['RESIDENT_RUN'])
PAGE = 256
HOST = 29184


def prepare_gap(scheduler, running_batch):
    marker = RUN / 'dma-gap-source.json'
    if not marker.exists() or (RUN / 'dma-gap-evicted.json').exists():
        return
    if running_batch and running_batch.reqs or scheduler.waiting_queue or resident.ACTIVE:
        raise RuntimeError('qualification setup must have no existing live/queued request')
    source = json.loads(marker.read_bytes())
    node, head = source['source_node'], source['head_node']
    cache = scheduler.tree_cache
    tree = cache.tree_core
    visited = []
    span = 0
    while node != head:
        if tree.is_root(node):
            raise RuntimeError('fixture Host suffix is not a descendant of the exact Device head')
        length, = tree._binding.get_node_key_lengths([node])
        backed = tree.validate_buffer_backup(node, length)
        if (length <= 0 or length % PAGE or not backed or not cache.is_backuped(node)
                or tree.is_full_device_evicted(node)):
            raise RuntimeError('expected a live backed native Device edge')
        visited.append((node, length))
        span += length
        if span > HOST:
            raise RuntimeError('fixture native suffix would exceed the frozen depth')
        node = backed.parent_node_id
    if span != HOST:
        raise RuntimeError('native backed edges do not cover the exact suffix')
    start = scheduler.token_to_kv_pool_allocator.available_size()
    edges = []
    for node, length in visited:
        tracker = {x.component_type: 0 for x in cache._components_tuple}
        digest = str(tree.get_last_hash_value(node))
        if (cache._evict_device_leaf(node, tracker) is not None or tracker[ComponentType.FULL] != length
                or not tree.is_full_device_evicted(node) or not cache.is_backuped(node)):
            raise RuntimeError('fixture native Device eviction changed the Host identity or freed wrong pages')
        edges.append(dict(node=node, tokens=length, hash=digest))
    if scheduler.token_to_kv_pool_allocator.available_size() - start != HOST or tree.is_full_device_evicted(head):
        raise RuntimeError('fixture did not retain the exact original native head')
    resident.write('missing_suffix_dma_fixture_gap', retained=head, evicted=edges, freed_tokens=HOST)
    with (RUN / 'dma-gap-evicted.json').open('x') as f:
        json.dump(dict(head_node=head, edges=edges, freed_tokens=HOST), f)

