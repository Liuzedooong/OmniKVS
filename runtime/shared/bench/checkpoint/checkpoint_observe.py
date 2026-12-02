"""Read-only TP1 cache-mode handoff telemetry; install after Rev18/19 hooks.

Node IDs are temporal observations, not stable object identities after eviction
or splitting. No pin, policy or allocation changes. Failed observations report
unknown and never drive behavior. Scope and overhead must be reported.
"""
from __future__ import annotations
import functools
import threading

_LOCAL = threading.local()


def install():
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as Tree
    from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore as Core
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    import rev17_metrics as v17
    if getattr(Tree, '_checkpoint_observe_installed', False): return
    pending = {}  # (rid, attempt) -> inserted node until admission/abort
    fingerprints = {}  # node hash-path snapshots, never a lifecycle guarantee
    old_insert, old_handle = Core.insert_host, Tree._handle_prefetch_result
    old_match, old_load = Tree.match_prefix, Tree.init_load_back
    old_prefetch = Tree.prefetch_from_storage
    old_evict, old_finish = Tree.evict_host, Tree.finish_storage_prefetch_admission
    old_abort, old_reset = Tree.release_aborted_request, Tree.reset

    def identity(handle):
        return (str(handle.rid), getattr(handle, 'attempt_id', None))

    def state(tree, node):
        result = v17._node(tree.tree_core, node)
        for name, component in [('full', ComponentType.FULL), ('mamba', ComponentType.MAMBA)]:
            try: result[name + '_host_only'] = tree.tree_core.component_has_host_value_only(node, component)
            except Exception as e: result[name + '_host_only'] = None; result[name + '_error'] = type(e).__name__
            try:
                device = tree.tree_core.get_component_device_value(node, component)
                result[name + '_device_elements'] = None if device is None else int(device.numel())
            except Exception as e:
                result[name + '_device_elements'] = None; result[name + '_device_error'] = type(e).__name__
        return result

    def fingerprint(snapshot):
        ancestor = snapshot.get('ancestor_hash_digests')
        own = snapshot.get('own_hash_digests')
        if not snapshot.get('known') or ancestor is None or own is None:
            return None
        return (tuple(ancestor), tuple(own))

    def tracked(tree, key):
        snapshot = state(tree, pending[key])
        before = fingerprints.get(key)
        after = fingerprint(snapshot)
        snapshot['identity_observation'] = (
            'fingerprint_matches_not_lifecycle_proof'
            if before is not None and after is not None and before == after else 'UNKNOWN'
        )
        return snapshot

    @functools.wraps(old_insert)
    def insert(core, *a, **k):
        result = old_insert(core, *a, **k)
        if getattr(_LOCAL, 'capture', False): _LOCAL.insert_result = result
        return result

    @functools.wraps(old_prefetch)
    def prefetch(tree, request, *a, **k):
        result = old_prefetch(tree, request, *a, **k)
        key = identity(request)
        if key[0].startswith('rev18-target-') and tree.host_memory_mode == 'cache':
            def record():
                info = tree.ongoing_prefetch.get(request)
                op = None if info is None else info.operation
                return {'rid': key[0], 'attempt_id': key[1],
                        'operation_id': None if op is None else op.id,
                        'storage_start': None if op is None else op.storage_start,
                        'anchor': None if info is None else state(tree, info.anchor_node_id),
                        'decision': None if result is None else bool(result)}
            v17._safe('checkpoint_prefetch_anchor', record)
        return result

    @functools.wraps(old_handle)
    def handle(tree, operation):
        handle = operation.handle; key = identity(handle)
        target = key[0].startswith('rev18-target-') and tree.host_memory_mode == 'cache'
        if target:
            def anchor_before():
                info = tree.ongoing_prefetch.get(handle)
                return {'rid': key[0], 'attempt_id': key[1], 'operation_id': operation.id,
                        'storage_start': operation.storage_start,
                        'anchor': None if info is None else state(tree, info.anchor_node_id)}
            v17._safe('checkpoint_before_insert', anchor_before)
        _LOCAL.capture = target; _LOCAL.insert_result = None
        try:
            result = old_handle(tree, operation)
            inserted = _LOCAL.insert_result
        finally:
            _LOCAL.capture = False; _LOCAL.insert_result = None
        if target:
            def record():
                node = getattr(inserted, 'inserted_host_node', None)
                loaded = tree.prefetch_loaded_tokens_by_reqid.get(handle, 0)
                dropped = getattr(inserted, 'host_insert_dropped', None)
                node_state = state(tree, node) if node is not None else None
                if loaded and node is not None and not dropped:
                    pending[key] = node
                    fingerprints[key] = fingerprint(node_state)
                return {'rid': key[0], 'attempt_id': key[1], 'operation_id': operation.id,
                        'completed_tokens': operation.completed_tokens,
                        'loaded_tokens': loaded, 'storage_start': operation.storage_start,
                        'insert_prefix_tokens': getattr(inserted, 'prefix_len', None),
                        'insert_dropped': dropped, 'node': node_state,
                        'pool_hits': {str(k): v for k,v in operation.pool_storage_result.extra_pool_hit_pages.items()},
                        'endpoint_digest': v17._hash(operation.hash_value[-1]) if operation.hash_value else None}
            v17._safe('checkpoint_read_ready', record)
        return result

    @functools.wraps(old_match)
    def match(tree, params, *a, **k):
        result = old_match(tree, params, *a, **k)
        req = getattr(params, 'req', None); handle = getattr(req, 'cache_request_handle', None)
        if handle is not None and identity(handle) in pending:
            key = identity(handle)
            v17._safe('checkpoint_rematch', lambda: {'rid': key[0], 'attempt_id': key[1],
                'tracked_node': tracked(tree, key), 'best_match': state(tree, result.best_match_node),
                'last_host': state(tree, result.last_host_node), 'last_device': state(tree, result.last_device_node),
                'storage_hit_start': getattr(req, 'storage_hit_start', None), 'device_tokens': len(result.device_indices),
                'host_hit_length': result.host_hit_length, 'mamba_host_hit_length': result.mamba_host_hit_length})
        return result

    @functools.wraps(old_load)
    def load(tree, params, *a, **k):
        req = params.req; handle = getattr(req, 'cache_request_handle', None)
        key = identity(handle) if handle is not None else None
        result = old_load(tree, params, *a, **k)
        if key in pending:
            v17._safe('checkpoint_load_back', lambda: {'rid': key[0], 'attempt_id': key[1],
                'requested_host_tokens': params.host_hit_length, 'best_match': int(params.best_match_node),
                'loaded_tokens': None if result is None else len(result[0]),
                'returned_node': None if result is None else int(result[1]),
                'tracked_node': tracked(tree, key)})
        return result

    @functools.wraps(old_evict)
    def evict(tree, *a, **k):
        # snapshots can reveal a transition; missing/changed node IDs are not
        # proof of causal eviction because tree nodes may also split/merge.
        before = {}
        def before_capture():
            before.update({key: tracked(tree, key) for key in list(pending)})
            return {'tracked': len(before)}
        if pending: v17._safe('checkpoint_evict_begin', before_capture)
        result = old_evict(tree, *a, **k)
        for key, prev in before.items():
            if key in pending:
                v17._safe('checkpoint_evict_observed', lambda key=key,prev=prev: {
                    'rid': key[0], 'attempt_id': key[1], 'requested_tokens': a[0] if a else k.get('num_tokens'),
                    'component': str(a[1] if len(a)>1 else k.get('component_type', 'default')),
                    'freed_tokens': result, 'before': prev, 'after': tracked(tree, key)})
        return result

    @functools.wraps(old_finish)
    def finish(tree, request, fulfilled_tokens, reason):
        key = identity(request)
        if key in pending:
            v17._safe('checkpoint_admission', lambda: {'rid': key[0], 'attempt_id': key[1],
                'fulfilled_tokens': fulfilled_tokens, 'reason': reason, 'tracked_node': tracked(tree, key)})
        try: return old_finish(tree, request, fulfilled_tokens, reason)
        finally: pending.pop(key, None); fingerprints.pop(key, None)

    @functools.wraps(old_abort)
    def abort(tree, request, *a, **k):
        try: return old_abort(tree, request, *a, **k)
        finally: pending.pop(identity(request), None); fingerprints.pop(identity(request), None)

    @functools.wraps(old_reset)
    def reset(tree, *a, **k):
        try: return old_reset(tree, *a, **k)
        finally: pending.clear(); fingerprints.clear()

    Core.insert_host = insert; Tree._handle_prefetch_result = handle
    Tree.prefetch_from_storage = prefetch
    Tree.match_prefix = match; Tree.init_load_back = load; Tree.evict_host = evict
    Tree.finish_storage_prefetch_admission = finish; Tree.release_aborted_request = abort; Tree.reset = reset
    Tree._checkpoint_observe_installed = True
    v17._emit('checkpoint_observe_installed', scope='target cache-mode; observational only')
