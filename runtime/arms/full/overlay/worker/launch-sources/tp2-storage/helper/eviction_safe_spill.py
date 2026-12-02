"""Protect the sole device source of TP2 write-through publication debt."""
from dataclasses import replace


def retain(tree, group, node, debt, emit):
    """Hold native path/component refs until a completed Host publication."""
    if node in group.pending:
        old = group.pending[node]
        if old.digest != debt.digest:
            raise RuntimeError("protected publication node changed identity")
        old.state |= debt.state
        return
    receipt = tree.inc_lock_ref(node).to_dec_params()
    group.pending[node] = debt
    pins = getattr(tree, "_osdi_spill_pins", None)
    if pins is None:
        pins = tree._osdi_spill_pins = {}
    pins[node] = receipt
    emit("osdi_spill_source_retained", node=node, digest=debt.digest, state=debt.state)


def retire(tree, group, node, emit):
    debt = group.pending[node]
    tree.dec_lock_ref(node, tree._osdi_spill_pins[node])
    del tree._osdi_spill_pins[node]
    del group.pending[node]
    emit("osdi_spill_source_released", node=node, digest=debt.digest)


def enqueue_split_parent(tree, group, parent, child, emit):
    """A native split keeps the child's endpoint and inherits its path ref."""
    digest = tree.get_last_hash_value(parent)
    if not digest or tree.tree_core.is_full_device_evicted(parent):
        raise RuntimeError("protected publication path lacks its split ancestor")
    debt = replace(child, digest=digest, state=False)
    retain(tree, group, parent, debt, emit)
    group.pending.move_to_end(parent, last=False)


def write_keys(values):
    if not isinstance(values, (tuple, list)) or not values:
        return None
    if any(not isinstance(v, str) or len(v) != 64 for v in values):
        return None
    return set(values)


def backup_keys_disjoint(tree, nodes, operation, old_node):
    """Only a tracked immutable SSD key span can relax an ancestry conflict.

    Actual Host frame intervals are separately checked after allocation by
    Rev15 admission. Prefix metadata is a read dependency, never a write set.
    """
    if old_node in nodes:
        return False
    active = write_keys(operation.hash_value)
    if active is None:
        return False
    for transfer in operation.pool_transfers or ():
        keys = write_keys(transfer.keys)
        if keys is None:
            return False
        active.update(keys)
    for node in nodes:
        keys = write_keys(tree.tree_core.get_hash_values(node))
        if keys is None or not keys.isdisjoint(active):
            return False
    return True


def pressure(tree, params):
    """Give the ACK/capture queues a bounded turn before reclaim selects victims."""
    rescue = getattr(tree, "_osdi_frontier_rescue", None)
    if rescue is None or not getattr(tree, "_osdi_spill_pins", None):
        return
    from tp2_storage import unanimous

    # EvictParams describes requested *frees*, not an absolute quota.
    help_needed = (params.num_tokens > tree.full_evictable_size()
                   or params.mamba_num > tree.mamba_evictable_size())
    if unanimous(tree, "spill_can_evict_without_capture", (params.num_tokens, params.mamba_num),
                 not help_needed):
        return
    rescue()
