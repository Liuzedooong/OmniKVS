"""Try the deepest source-backed native radix boundary whose real pin permits admission."""
from contextvars import ContextVar
from dataclasses import dataclass, replace

from missing_suffix.geometry import PAGE


# Rev15 collects frame identities synchronously on the scheduler thread. Its ordinary
# worker verifies CRCs and obtains generation-scoped source leases for those identities.
_EXTRA = ContextVar("missing_suffix_extra_source", default=None)


@dataclass(frozen=True)
class Boundary:
    node: int
    head: int
    transfers: tuple
    removed_nodes: tuple


def ancestors(tree, req, kv, aux, full):
    """Walk only successive, still-published, backed Device edges on this request."""
    import torch
    core = tree.tree_core
    binding = core._binding
    node, head = req.last_node, len(req.prefix_indices)
    host_parts = [kv.host_indices]
    nodes = list(kv.nodes_to_load)
    removed = []
    while not core.is_root(node):
        length, = binding.get_node_key_lengths([node])
        if not 0 < length < head or length % PAGE or not core.is_backuped(node):
            return
        state = core.validate_buffer_backup(node, length)
        saved = binding.rev15_pending_host_frames(node)
        slots = core.get_component_device_value(node, full)
        if (state is None or saved is None or saved[0] is None or len(saved[0]) != length
                or slots is None or len(slots) != length or not core.get_last_hash_value(node)
                or core.is_root(state.parent_node_id)
                or not torch.equal(slots, req.prefix_indices[head-length:head])):
            return
        host_parts.insert(0, saved[0])
        nodes.insert(0, node)
        removed.append(node)
        head -= length
        node = state.parent_node_id
        widened = replace(kv, host_indices=torch.cat(host_parts), nodes_to_load=list(nodes))
        yield Boundary(node, head, (widened, aux), tuple(removed))


def widened_ticket(restore, kv):
    """Extend the stock, scoped Rev15 ticket; do not create a second source registry."""
    import rev9_async_host as v9

    if not getattr(restore, "_osdi_frontier_collect", False):
        ordinary = restore.collect

        def collect(tree, anchor):
            frames = ordinary(tree, anchor)
            extra = _EXTRA.get()
            if extra is not None and extra[:3] == (restore, tree, anchor):
                transfer = extra[3]
                pool = tree.cache_controller.mem_pool_host.entry_map[transfer.name].host_pool
                for group in v9.rows_for(pool, transfer.host_indices):
                    for slot in group.slots:
                        key = v9.frame_key(group, slot)
                        frames.setdefault(key, (pool, group, slot))
            return frames

        restore.collect = collect
        restore._osdi_frontier_collect = True

    def get(tree, req, anchor):
        cookie = _EXTRA.set((restore, tree, anchor, kv))
        try:
            return restore.get(tree, req, anchor)
        finally:
            _EXTRA.reset(cookie)
    return get


def try_after_denial(adder, req, total_tokens, mamba_reserve, args, verdict, native_pin):
    """Called under the original native head probe, after ordinary and Host-only denial."""
    from sglang.srt.mem_cache.unified_cache.components.base import ComponentType
    import resident
    from missing_suffix import execution, source

    tree = adder.tree_cache
    if (type(adder.memory_budget).__name__ != "PrefillBudget" or resident.ACTIVE or execution.PENDING
            or execution.TARGET and req.rid != execution.TARGET or getattr(req, "session_id", None) is not None):
        return verdict.NO_TOKEN
    host = int(req.host_hit_length)
    charged = total_tokens - host
    remaining = adder.memory_budget.remaining_total
    # Preserve output growth, page alignment and any recurrent-state gap reserve.
    # Releasing a Device edge changes the physical supply, never this demand.
    import full_tp
    if not full_tp.unanimous("frontier_needed", full_tp.request(req), host > 0 and charged >= remaining):
        return verdict.NO_TOKEN
    original = full_tp.packed_sources(req, source.select(tree, req, ComponentType.MAMBA))
    if original is None:
        return verdict.NO_TOKEN
    proposal, kv, _ = original
    _, aux = tree.tree_core.build_load_back_spec(proposal.anchor)
    original_node, original_slots = req.last_node, req.prefix_indices
    free_plus_evictable = adder.token_to_kv_pool_allocator.available_size() + tree.full_evictable_size()
    # The native probe owns this temporary receipt. Close only this receipt, then
    # each ancestor probe obtains its own. The stock commit pins the chosen node.
    native_pin.close()
    boundaries = tuple(ancestors(tree, req, kv, aux, ComponentType.FULL))
    by_prefix = {(b.head, tree.tree_core.get_last_hash_value(b.node)): b for b in boundaries}
    shared_prefixes = full_tp.intersect("frontier_backed_heads", full_tp.request(req), by_prefix)
    for prefix in shared_prefixes:
        boundary = by_prefix[prefix]
        with adder._lock_node(boundary.node):
            available = adder.memory_budget.remaining_total
            new_physical = adder.token_to_kv_pool_allocator.available_size() + tree.full_evictable_size()
            fit = charged < available and new_physical > free_plus_evictable
            if not full_tp.unanimous("frontier_capacity", (full_tp.request(req), prefix), fit):
                continue
            trimmed = len(original_slots) - boundary.head
            req.last_node = boundary.node
            req.prefix_indices = original_slots[:boundary.head]
            req.host_hit_length = host + trimmed
            try:
                choice = full_tp.packed_sources(
                    req, source.select(tree, req, ComponentType.MAMBA, transfers=boundary.transfers))
                if choice is None or choice[0].anchor_hash != proposal.anchor_hash:
                    return verdict.NO_TOKEN
                # Keep the current GG scratch/attention capacity checks and use one
                # CRC-verified ticket covering the extra suffix and the native Host span.
                restore = tree.cache_controller.l2_transfer_engine.rev9_restore
                result = execution.try_admission(
                    adder, req, total_tokens + trimmed, mamba_reserve,
                    dict(args, host_hit_length=req.host_hit_length), verdict, choice=choice,
                    get_ticket=widened_ticket(restore, choice[1]),
                )
                committed = any(r is req for r in adder.can_run_list)
                if committed:
                    resident.write(
                        "missing_suffix_frontier_committed", rid=req.rid, attempt_id=proposal.attempt.attempt_id,
                        anchor=proposal.anchor, anchor_hash=proposal.anchor_hash, deepest_node=original_node,
                        retained_node=boundary.node, retained_tokens=boundary.head, removed_nodes=boundary.removed_nodes,
                        trimmed_device_tokens=trimmed, original_host_tokens=host, full_demand_tokens=total_tokens,
                        charged_tokens=charged, original_remaining_tokens=remaining, ancestor_remaining_tokens=available,
                        real_free_plus_evictable_gain=new_physical-free_plus_evictable,
                    )
                return verdict.NO_TOKEN if result is None else result
            finally:
                if not any(r is req for r in adder.can_run_list):
                    req.last_node, req.prefix_indices, req.host_hit_length = original_node, original_slots, host
    return verdict.NO_TOKEN
