"""Reuse Rev17 evidence while avoiding repeated hashing for queued requests."""
import functools

import rev17_metrics as v17

PREFIX = "rev18-target-"


def install():
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as Tree
    from sglang.srt.mem_cache.utils import get_storage_hash_str

    original_match = Tree.match_prefix
    original_insert = Tree.insert
    v17.install()
    if Tree.match_prefix.__wrapped__ is not original_match or Tree.insert.__wrapped__ is not original_insert:
        raise RuntimeError("Rev17 hook layout changed")
    observed = {}

    def hashes(key, page_size):
        return v17._keys(get_storage_hash_str(key.page_aligned(page_size), page_size=page_size))

    @functools.wraps(original_match)
    def match(tree, params, *args, **kwargs):
        result = original_match(tree, params, *args, **kwargs)
        req = params.req
        rid = str(getattr(req, "rid", ""))
        if not rid.startswith(PREFIX):
            return result
        attempt = getattr(getattr(req, "cache_request_handle", None), "attempt_id", None)
        lengths = (len(params.key), len(result.device_indices), result.full_kv_hit_length,
                   result.host_hit_length, result.mamba_host_hit_length)
        nodes = (result.last_device_node, result.last_host_node, result.best_match_node)
        state = (attempt, lengths, nodes)
        if observed.get(rid) == state:
            return result
        observed[rid] = state
        v17._safe("rev17_req_match", lambda: {
            "rid": rid, "attempt_id": attempt, "key_tokens": lengths[0],
            "device_tokens": lengths[1], "full_kv_hit_length": lengths[2],
            "host_hit_length": lengths[3], "mamba_host_hit_length": lengths[4],
            "logical_page_key_digests": hashes(params.key, tree.page_size),
            "last_device": v17._node(tree.tree_core, nodes[0]),
            "last_host": v17._node(tree.tree_core, nodes[1]),
            "best_match": v17._node(tree.tree_core, nodes[2])})
        return result

    @functools.wraps(original_insert)
    def insert(tree, params, *args, **kwargs):
        result = original_insert(tree, params, *args, **kwargs)
        rid = str(getattr(v17._LOCAL, "rid", ""))
        if rid.startswith(PREFIX):
            v17._safe("rev17_req_insert", lambda: {
                "rid": rid, "input_key_tokens": len(params.key),
                "insert_prefix_len": result.prefix_len, "total_len": result.total_len,
                "logical_page_key_digests": hashes(params.key, tree.page_size),
                "last_device": v17._node(tree.tree_core, result.last_device_node),
                "rotation_tail_declined": bool(result.rotation_tail_declined)})
        return result

    Tree.match_prefix = match
    Tree.insert = insert
    v17._emit("rev18_target_scope_installed", rid_prefix=PREFIX)
