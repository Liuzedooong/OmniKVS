"""The read mapping already authenticated for this owner's active decode."""
from dataclasses import dataclass


@dataclass(frozen=True, eq=False)
class PrivateSource:
    owner: object
    ticket: object
    pin: object
    prepared: object
    plan: object
    guard: object
    attempt: object
    banks: tuple
    addresses: object
    rid: str
    anchor: int

    @classmethod
    def bind(cls, obj, owner, req, proposal):
        # Called after verified_values, host_alias, begin_dma, and the device
        # address-table copy. This capability authorizes only this reader.
        ticket, prepared = owner.ticket, owner.prepared
        banks, addresses = obj["packed_host_frames"], obj["addresses"]
        pages = proposal.shape.missing_pages
        if (obj["id"] != req.rid or req.cache_request_handle != proposal.attempt
                or len(banks) != 2 or any(len(bank) != pages for bank in banks)
                or tuple(addresses.shape) != (2, pages)):
            return None
        source = cls(owner, ticket, ticket.pin, prepared, prepared.plan, prepared.guard,
                     proposal.attempt, banks, addresses, req.rid, proposal.anchor)
        return source if source.live() else None

    def live(self):
        owner, ticket, plan = self.owner, self.ticket, self.plan
        if (owner.ticket is not ticket or self.pin is None or ticket.pin is not self.pin
                or len(ticket.key) != 4 or (ticket.key[0], ticket.key[1], ticket.key[3]) !=
                   (self.rid, self.anchor, self.attempt) or ticket.anchor != self.anchor):
            return False
        if (owner.prepared is not self.prepared or self.prepared.plan is not plan
                or self.prepared.guard is not self.guard or plan.host_guard is not self.guard
                or not plan.started or plan.done or self.guard.released or self.guard.finalized
                or not ticket.future.done() or ticket.future.cancelled()
                or ticket.future.result() is not self.prepared):
            return False
        return (plan.context.get("rid") == self.rid and plan.context.get("anchor") == self.anchor
                and plan.context.get("attempt_id") == self.attempt.attempt_id)

    def serves(self, req, obj, tree):
        restore = self.owner.restore
        if self.ticket.key in restore.pending or any(
                t.key == self.ticket.key for t in restore.active.values()):
            return False
        if any(t.key == self.ticket.key for _, _, tickets, _ in restore.inflight for t in tickets):
            return False
        return (req.rid == self.rid and obj["id"] == self.rid and obj["anchor"] == self.anchor
                and self.owner.tree is tree and obj["addresses"] is self.addresses
                and obj["packed_host_frames"] is self.banks and obj["release"].__self__ is self.owner
                and obj.get("metadata_binding") == (obj["owner"], self.rid, obj["shape"].endpoint)
                and self.live())

"""Request ordinary FULL capacity for one existing, authenticated P reader."""

from time import monotonic_ns


PAGE = 256


def decline(resident, req, obj, reason, available):
    if obj.get("stock_handoff_declined") != reason:
        obj["stock_handoff_declined"] = reason
        resident.write("native_handoff_declined", rid=req.rid, reason=reason,
                       generated_tokens=len(req.output_ids), free_tokens=available)
    return available


def make_room(resident, scheduler, req, obj, available, needed, reserve):
    import full_tp
    cache, allocator = scheduler.tree_cache, scheduler.token_to_kv_pool_allocator
    core = cache.tree_core
    proof, receipt = obj.get("single_reader_source"), req.lock_receipt
    shape, head = obj["shape"], obj["device_node"]
    root = shape.head == 0
    available = allocator.available_size()
    evictable = cache.full_evictable_size()
    capacity = (available, evictable, needed)
    previous = obj.get("stock_handoff_last_eviction")
    step = obj["decode_steps"]

    def owned_head():
        return (receipt is not None and req.lock_receipt is receipt
                and receipt.node_id == head == req.last_node
                and req.kv.cache_protected_len == shape.head
                and req.kv.req_pool_idx is not None and int(req.kv.req_pool_idx) == obj["owner"]
                and core.is_root(head) == root
                and (not core.get_prefix_hash_values(head) and not core.get_hash_values(head) if root else
                     0 not in receipt.skipped_lock_components and not core.is_full_device_evicted(head)))

    reason = None
    if (scheduler.chunked_req is not None or req.finished()
            or obj.get("status") != "compressed" or len(resident.ACTIVE) != 1
            or resident.ACTIVE.get(obj["owner"]) is not obj
            or not any(r is req for r in scheduler.running_batch.reqs)):
        reason = "scheduler_or_owner_busy"
    elif (type(allocator).__name__ != "PagedTokenToKVPoolAllocator" or allocator.page_size != PAGE
            or allocator.free_group is not None or cache.token_to_kv_pool_allocator is not allocator
            or type(core).__name__ != "RustUnifiedTreeCore"
            or cache.cache_controller.write_policy != "write_through"):
        reason = "unsupported_allocator"
    elif proof is None or not proof.serves(req, obj, cache):
        reason = "inactive_single_reader_source"
    elif not owned_head():
        reason = "no_owned_device_head_lock"
    elif not 0 < needed - available <= evictable:
        reason = "no_reclaimable_shortfall"
    elif previous is not None and previous[0] == capacity and step - previous[1] < 8:
        reason = "unchanged_reclaimable_capacity"
    if not full_tp.unanimous("promote_stock_reclaim_ready", full_tp.request(req), reason is None):
        return decline(resident, req, obj, reason or "peer_not_ready", available)

    # The original source and ownership receipt remain live while the native
    # allocator demotes ordinary unlocked leaves. A root owns no device leaf.
    obj["stock_handoff_last_eviction"] = (capacity, step)
    lease = obj.get("native_reuse")
    start = monotonic_ns()
    captured_pages = capture_eviction(allocator, cache, needed, req, obj)
    stop = monotonic_ns()
    actual = allocator.available_size()
    if not owned_head() or not proof.serves(req, obj, cache):
        raise RuntimeError("ordinary FULL reclaim invalidated the bound reader's source")
    resident.write("native_handoff_stock_full", rid=req.rid, active_slot=obj["owner"],
                   owner_anchor=obj["anchor"], outstanding_upload_credit_bytes=proof.ticket.bytes,
                   protected_device_head=head, head_tokens=shape.head,
                   generated_tokens=len(req.output_ids), private_decode_steps=step,
                   running_rows={r.rid:len(r.output_ids) for r in scheduler.running_batch.reqs if not r.finished()},
                   waiting_requests=len(scheduler.waiting_queue),
                   source_pages=shape.missing_pages, feedback_version_pages=captured_pages, reserve_tokens=reserve,
                   old_lease_pages=lease.pages if lease is not None else 0,
                   wanted_free_tokens=needed, full_shortfall_tokens=needed-available,
                   free_before_tokens=available, free_after_tokens=actual,
                   eviction_begin_monotonic_ns=start, eviction_end_monotonic_ns=stop,
                   result="enough_actual_free" if actual >= needed else "continue_existing_p")
    return actual

"""Give ordinary recovery one peer completion after a live handoff displaced its source."""
from time import monotonic_ns


PAGE = 256
# Bound one deferral below the archived strong GG's independent TTFT P95 (31.97 s).
MAX_HOLD_NS = 30_000_000_000


def backed_versions(registry, pool, logical_pages, host_pages):
    versions = set()
    with registry._lock:
        binding = getattr(registry, "_osdi_native_sealed_pools", {}).get(id(pool))
        if binding is None or binding.pool is not pool:
            return versions
        with binding.lock:
            for logical, page in zip(logical_pages, host_pages, strict=True):
                slot = binding.slots.get(page)
                if slot is None or not slot.live:
                    continue
                frames = {frame.component: (frame.capture, frame.generation)
                          for key, frame in slot.frames.items()
                          if frame.slot is slot and frame.identity == key and key[0] == id(pool)
                          and key not in registry._current and registry._generation.get(key) == frame.generation}
                if "k" in frames and "v" in frames:
                    versions.add((logical, page, frames["k"], frames["v"]))
    return versions


def capture_eviction(allocator, cache, needed, req, obj):
    core = cache.tree_core
    pool = cache.cache_controller.mem_pool_host.anchor_entry.host_pool
    registry = obj["single_reader_source"].owner.restore._rev15_shared.registry
    prev = core.evict_device_leaf
    versions = set()

    def demote(node, is_write_back):
        result = prev(node, is_write_back)
        charged = next((n for component,n in result.tracker.items() if int(component)==0), 0)
        if (not is_write_back and charged > 0 and not result.unbacked_tokens
                and not any(result.host_frees.values())):
            full, _ = core._binding.rev15_pending_host_frames(node)
            if full is not None and full.numel() == charged and not charged % PAGE:
                hashes = core.get_hash_values(node)
                slots = full[::PAGE].tolist()
                if len(hashes) == len(slots) and all(n >= 0 and n % PAGE == 0 for n in slots):
                    versions.update(backed_versions(registry, pool, hashes, [n//PAGE for n in slots]))
        return result

    # This single-threaded scheduler call contains exactly one ordinary eviction.
    # Restore any pre-existing instance hook when it exits, including on failure.
    installed = vars(core).get("evict_device_leaf")
    core.evict_device_leaf = demote
    try:
        allocator.evict_to_free_tokens(cache, needed)
    finally:
        if installed is None:
            del core.evict_device_leaf
        else:
            core.evict_device_leaf = installed
    req._osdi_handoff_victims = (core, versions)
    return len(versions)


def wait_for_ordinary(adder, req, proposal, emit):
    state = getattr(req, "_osdi_handoff_defer", None)
    if state is False or adder.running_batch is None:
        return False
    now = monotonic_ns()
    tree = adder.tree_cache
    running = {r.rid: r for r in adder.running_batch.reqs if r is not req and not r.finished()}

    def stop(reason):
        req._osdi_handoff_defer = False
        emit("handoff_feedback_release", rid=req.rid, reason=reason,
             elapsed_ns=now-state["start"])
        return False

    if state is None:
        if len(running) < 2 or adder.waiting_queue_len > 1:
            return False
    else:
        if now >= state["start"] + MAX_HOLD_NS:
            return stop("deadline")
        if adder.waiting_queue_len > 1:
            return stop("competing_waiter")
        if not state["sponsors"].intersection(running):
            return stop("beneficiary_finished")
        if not state["peers"].intersection(running):
            # Stock rechecks first on every attempt. Keep only the writes already
            # in flight when the last original non-beneficiary peer retires.
            pending = tree.ongoing_write_through
            if state["acks"] is None:
                state["acks"] = frozenset(pending)
                emit("handoff_feedback_ack_window", rid=req.rid, outstanding=len(state["acks"]))
            if state["acks"].isdisjoint(pending):
                return stop("last_peer_released_and_writes_finished")

    sponsors = {}
    for rid, other in running.items():
        record = getattr(other, "_osdi_handoff_victims", None)
        if (record and record[0] is tree.tree_core and record[1] and
                getattr(other, "_osdi_host_resident", None) is None and
                (state is None or rid in state["sponsors"])):
            sponsors[rid] = record[1]
    if sponsors:
        logical = [h for node in proposal.host_nodes for h in tree.tree_core.get_hash_values(node)]
        slots = proposal.host_slots[::PAGE]
        if len(slots) == len(logical) == proposal.shape.missing_pages:
            registry = tree.cache_controller.l2_transfer_engine.rev9_restore._rev15_shared.registry
            pool = tree.cache_controller.mem_pool_host.anchor_entry.host_pool
            source = backed_versions(registry, pool, logical, [n//PAGE for n in slots])
            overlap = {rid: len(src & source) for rid,src in sponsors.items()}
            paid = frozenset(k for k,n in overlap.items() if 2*n > len(slots))
            if paid:
                if state is None:
                    peers = frozenset(running) - paid
                    if not peers:
                        return False
                    req._osdi_handoff_defer = dict(start=now,sponsors=paid,peers=peers,acks=None)
                    emit("handoff_feedback_wait", rid=req.rid, deadline_monotonic_ns=now+MAX_HOLD_NS,
                         source_pages=len(slots), live_version_pages=len(source), overlaps=overlap,
                         running=list(running), decision_monotonic_ns=now)
                return True
    return stop("source_changed") if state is not None else False
