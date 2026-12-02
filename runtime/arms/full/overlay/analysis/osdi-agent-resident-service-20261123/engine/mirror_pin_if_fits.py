"""Persistent native lock comparison using the same mirror and attention paths."""
from dataclasses import dataclass


@dataclass
class Lease:
    cache: object
    node: int
    params: object
    pages: int
    original_evictable_debit: int

    def release(self):
        return self.cache.dec_lock_ref(self.node, self.params)


def receipt_fields(params):
    return {
        "node": params.node_id,
        "device_lock_uuids": {component.name.lower(): uuid
                              for component, uuid in params.component_lock_uuids.items()},
        "host_lock_uuids": {component.name.lower(): uuid
                            for component, uuid in params.component_host_lock_uuids.items()},
    }


def lock_prefix(manager, view, descriptor, cache, fits, mode):
    descriptor["mirror_pin_limit"] = 0
    if view is None:
        return
    allowed = manager.surviving(view, mode)
    width = 0
    candidates = []
    for edge in view.edges:
        width += len(edge.pages)
        if width > allowed:
            break
        candidates.append((edge.node, width))
    attempts = []
    for node, count in reversed(candidates):
        before = int(cache.evictable_size())
        lock = cache.inc_lock_ref(node)
        receipt = lock.to_dec_params()
        try:
            after = int(cache.evictable_size())
            eligible = fits()
        except BaseException:
            cache.dec_lock_ref(node, receipt)
            raise
        attempts.append(dict(node=node, pages=count, fits=eligible))
        if not eligible:
            cache.dec_lock_ref(node, receipt)
            continue
        debit = before - after
        descriptor["mirror_pin_limit"] = count
        descriptor["mirror_pin_lease"] = Lease(cache, node, receipt, count, debit)
        manager.emit("mirror_pin_held", rid=descriptor["id"], node=node,
                     pages=count, real_evictable_debit=debit, eligible_source_pages=allowed,
                     native_receipt=receipt_fields(receipt), tried=attempts,
                     evictable_before=before, evictable_after=after)
        return
    manager.emit("mirror_pin_unavailable", rid=descriptor["id"], tried=attempts,
                 eligible_source_pages=allowed)


def retire(manager, descriptor):
    lease = descriptor.pop("mirror_pin_lease", None)
    if lease is not None:
        before = int(lease.cache.evictable_size())
        result = lease.release()
        descriptor["mirror_pin_limit"] = 0
        manager.emit("mirror_pin_released_terminal", rid=descriptor["id"], node=lease.node,
                     native_receipt=receipt_fields(lease.params), evictable_before=before,
                     evictable_after=int(lease.cache.evictable_size()), native_delta=result.delta,
                     node_still_device=not lease.cache.tree_core.is_full_device_evicted(lease.node))


def prepare_promotion(manager, descriptor, free, evictable, needed, waiters):
    lease = descriptor.get("mirror_pin_lease")
    if lease is None or waiters:
        return evictable
    enough = free + evictable >= needed
    if not enough and free + evictable + lease.pages * manager.page < needed:
        return evictable
    qualified = (free, evictable, needed)
    if descriptor.get("mirror_last_pin_probe") == qualified:
        return evictable
    descriptor["mirror_last_pin_probe"] = qualified
    # A native promotion may relinquish its own optional lock. Read the
    # resulting actual budget since other users may also pin the same edge.
    result = lease.release()
    realized = int(lease.cache.evictable_size())
    if free + realized < needed:
        lease.params = lease.cache.inc_lock_ref(lease.node).to_dec_params()
        return int(lease.cache.evictable_size())
    descriptor.pop("mirror_pin_lease")
    descriptor["mirror_pin_limit"] = 0
    manager.emit("mirror_pin_released_for_promotion", rid=descriptor["id"], node=lease.node,
                 evictable_before=evictable, evictable_after=realized,
                 native_receipt=receipt_fields(lease.params), native_delta=result.delta)
    return realized
