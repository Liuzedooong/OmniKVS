"""Fixed physical Mamba read slots that return after their consumer's H2D ACK."""

from dataclasses import dataclass
from functools import wraps
from threading import RLock, local
import time
import tp2_storage as tp


@dataclass
class _Loan:
    handle: object
    operation_id: int
    depth: int
    digest: str
    owner: object = None
    # Pin the index tensor Rust installed at this owner to exclude index ABA.
    host_tensor: object = None
    receipt: object = None
    acknowledged: bool = False


def _same_index_tensor(a, b):
    return (a is not None and b is not None and a.numel() == b.numel() == 1
            and a.device == b.device and a.data_ptr() == b.data_ptr())


class _Ring:
    def __init__(self, bank, tree, mamba):
        self.bank = bank
        self.tree = tree
        self.mamba = mamba
        self.held = bank.held
        self.credits = bank.credits
        self.pool = bank.pool
        self.emit = bank.emit
        self.lock = RLock()
        self.fixed = {int(x[0]): x for x in self.held}
        self.loans = {}
        self.pool._osdi_ring_allocator = self

    def replenish(self, reason):
        # The base allocator hook polls for rearm. Only these exact physical
        # slots constitute the ring, even when the general pool has free slots.
        if reason == "rearm":
            return
        if reason != "reset":
            raise ValueError(reason)
        with self.lock:
            self.loans.clear()
            self.bank.replenish(reason)
            self.fixed = {int(x[0]): x for x in self.held}

    def free(self, indices, native_free):
        if indices.numel() == 0:
            return native_free(self.pool, indices)
        slots = indices.tolist()
        with self.lock:
            captured = [slot for slot in slots if slot in self.fixed]
            if not captured:
                return native_free(self.pool, indices)
            if len(set(captured)) != len(captured) or any(slot not in self.loans for slot in captured):
                raise RuntimeError("duplicate native release of a fixed restore slot")
            other = [i for i, slot in enumerate(slots) if slot not in self.fixed]
            if other:
                native_free(self.pool, indices[other])
            for slot in captured:
                loan = self.loans.pop(slot)
                self.held.append(self.fixed[slot])
                self.emit("osdi_state_ring_return", rid=loan.handle.rid,
                          attempt_id=loan.handle.attempt_id, operation_id=loan.operation_id,
                          slot=slot, owner=loan.owner, acknowledged=loan.acknowledged,
                          held=len(self.held))
        return len(slots)

    def lend(self, op, tokens, endpoint):
        with self.lock:
            identity = (op.handle.rid, op.handle.attempt_id, op.storage_start, tokens, endpoint)
            if tp.active(self.tree) and not tp.unanimous(self.tree, "ring_held", identity, bool(self.held)):
                if not tp.unanimous(self.tree, "ring_no_held", identity, not self.held):
                    return None
            if not self.held:
                candidates = [(slot, loan) for slot, loan in self.loans.items() if loan.acknowledged]
                if tp.active(self.tree):
                    candidates.sort(key=lambda pair: tp.ring_identity(pair[1]))
                    tp.uniform(self.tree, "ring_retry_inventory",
                               [tp.ring_identity(loan) for _, loan in candidates], True)
                for slot, loan in candidates:
                    if self._recycle(slot, loan):
                        break
            indices = self.bank.lend(op, tokens, endpoint)
            if indices is not None:
                slot = int(indices[0])
                self.loans[slot] = _Loan(op.handle, op.id, op.storage_start + tokens, endpoint)
            return indices

    def committed(self, node, req, transfers):
        with self.lock:
            eligible = tp.ring_binding(self, node, req, transfers, _same_index_tensor)
            identity = tp.request_identity(req)
            if not tp.unanimous(self.tree, "ring_attach", identity, eligible is not None):
                return
            loan, source = eligible
            loan.owner = node
            loan.host_tensor = source
            self.emit("osdi_state_ring_attached", rid=loan.handle.rid,
                      attempt_id=loan.handle.attempt_id, operation_id=loan.operation_id,
                      owner=node, slot=int(source[0]), depth=loan.depth, digest=loan.digest,
                      private_and_cache_destinations=True, **tp.rank(self.tree.cache_controller))

    def finished(self, node, receipt):
        # Native loading_check called Event.synchronize(), dropped both locks
        # and finished the native pending-load marker before invoking us.
        with self.lock:
            eligible = [(slot, loan) for slot, loan in self.loans.items()
                        if loan.owner == node and loan.receipt is receipt and receipt is not None
                        and not loan.acknowledged]
            if tp.active(self.tree):
                tp.uniform(self.tree, "ring_load_acked",
                           [tp.ring_identity(loan) for _, loan in eligible], True)
            for slot, loan in eligible:
                loan.acknowledged = True
                self._recycle(slot, loan)

    def _recycle(self, slot, loan):
        binding = self.tree.tree_core._binding
        start = time.perf_counter_ns()
        # Restored borrowers normally enter the Device MRU. The full fallback
        # is restricted to an ACK or a real staging stall, never a scheduler tick.
        guard = None
        for limit in (8, 2**31 - 1):
            rows = binding.mamba_mirror_candidates(limit)
            guard = next((g for owner, g, _ in rows if owner == loan.owner and g.host_index == slot), None)
            if guard is not None:
                break
        frames = None if guard is None else binding.rev15_pending_host_frames(loan.owner)
        ready = (frames is not None and _same_index_tensor(loan.host_tensor, frames[1])
                 and not self.tree.tree_core.is_full_device_evicted(loan.owner))
        identity = tp.ring_identity(loan)
        if not tp.unanimous(self.tree, "ring_mirror_ready", identity, ready):
            self.emit("osdi_state_ring_deferred", rid=loan.handle.rid,
                      attempt_id=loan.handle.attempt_id, operation_id=loan.operation_id,
                      owner=loan.owner, slot=slot, reason="no_common_eligible_mirror",
                      elapsed_ns=time.perf_counter_ns() - start)
            return False
        result = binding.reclaim_mamba_host_mirror(loan.owner, guard)
        if not tp.uniform(self.tree, "ring_mirror_reclaimed", identity,
                          result.tracker.get(int(self.mamba), 0) == 1):
            return False
        frees = result.new_host_frees
        if (result.tracker != {int(self.mamba): 1} or result.new_device_frees
                or set(frees) != {int(self.mamba)} or len(frees[int(self.mamba)]) != 1
                or not _same_index_tensor(frees[int(self.mamba)][0], loan.host_tensor)):
            raise RuntimeError("fixed-slot reclaim returned an unexpected native allocation")
        self.tree._free_values(result.new_device_frees, frees)
        if slot in self.loans:
            raise RuntimeError("native Host release bypassed the fixed restore ring")
        self.emit("osdi_state_ring_recycled", rid=loan.handle.rid,
                  attempt_id=loan.handle.attempt_id, operation_id=loan.operation_id,
                  owner=loan.owner, slot=slot, held=len(self.held),
                  full_scan=limit != 8,
                  elapsed_ns=time.perf_counter_ns() - start)
        return True


def _wrap_native_free(pool_cls):
    # Install at the concrete free-list boundary before pool creation. Higher
    # level codec invalidation, recording and per-pool free guards still run.
    original = pool_cls.free
    if getattr(original, "_osdi_ring_hook", False):
        return

    @wraps(original)
    def free(pool, indices):
        ring = getattr(pool, "_osdi_ring_allocator", None)
        return original(pool, indices) if ring is None else ring.free(indices, original)

    free._osdi_ring_hook = True
    pool_cls.free = free


def _bind(tree, mamba):
    core = tree.tree_core
    binding = core._binding
    if not all(callable(getattr(binding, name, None)) for name in
               ("mamba_mirror_candidates", "reclaim_mamba_host_mirror", "rev15_pending_host_frames")):
        raise RuntimeError("fixed-slot recycling requires the guarded private native ABI")
    if (tree.host_memory_mode != "cache" or tree.buffer_pipeline is not None
            or tree.linker is not None or tree.pp_size != 1
            or (tree.tp_world_size != 1 and not tp.active(tree))):
        raise RuntimeError("fixed-slot recycling requires qualified TP1/TP2 cache mode")
    if tp.active(tree):
        tp.verify_group(tree)
    bank = tree._osdi_state_credit_bank
    if tree.host_pool_group.entry_map["mamba"].host_pool is not bank.pool:
        raise RuntimeError("native Host Mamba frees do not reach the reserved pool")
    ring = _Ring(bank, tree, mamba)
    tree._osdi_state_credit_bank = ring
    context = local()
    native_transfer = tree._load_back_transfers
    native_commit = core.commit_load_back
    native_finish = core.finish_load_back
    native_loading_check = tree.loading_check

    @wraps(native_transfer)
    def transfer(**args):
        previous = getattr(context, "request", None)
        node, req = args["node_id"], args["req"]
        context.request = None if node in tree.ongoing_load_back else (node, req)
        try:
            result = native_transfer(**args)
            if result and req is not None and ring.loans and context.request is not None:
                with ring.lock:
                    for loan in ring.loans.values():
                        if loan.owner == node and loan.handle == req.cache_request_handle and loan.receipt is None:
                            loan.receipt = tree.ongoing_load_back.get(node)
            return result
        finally:
            context.request = previous

    @wraps(native_commit)
    def commit(node_id, device_indices, kv_xfer, comp_xfers):
        result = native_commit(node_id, device_indices, kv_xfer, comp_xfers)
        caller = getattr(context, "request", None)
        if caller is not None and caller[0] == node_id:
            ring.committed(node_id, caller[1], comp_xfers.get(mamba, ()))
        return result

    @wraps(native_finish)
    def finish(node_id):
        result = native_finish(node_id)
        receipts = getattr(context, "draining", None)
        if receipts is not None and node_id not in tree.ongoing_load_back:
            ring.finished(node_id, receipts.get(node_id))
        return result

    @wraps(native_loading_check)
    def loading_check(*args, **kwargs):
        if not ring.loans and not tp.active(tree):
            return native_loading_check(*args, **kwargs)
        previous = getattr(context, "draining", None)
        with ring.lock:
            context.draining = {
                loan.owner: loan.receipt for loan in ring.loans.values()
                if loan.receipt is not None and tree.ongoing_load_back.get(loan.owner) is loan.receipt
            }
        try:
            return native_loading_check(*args, **kwargs)
        finally:
            context.draining = previous

    tree._load_back_transfers = transfer
    core.commit_load_back = commit
    core.finish_load_back = finish
    tree.loading_check = loading_check
    ring.emit("osdi_state_ring_ready", slots=sorted(ring.fixed), credits=ring.credits,
              capacity=bank.pool.size, available=bank.pool.available_size())


def install(credits, emit):
    if type(credits) is not int or credits not in (1, 2):
        raise ValueError("fixed restore ring requires one or two physical slots")
    import checkpoint_select
    from restore_state_credit import _patch
    from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
    from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    _wrap_native_free(MambaPoolHost)
    _patch(UnifiedRadixCache, MambaComponent, checkpoint_select, credits, emit)
    native = UnifiedRadixCache.init_hicache

    @wraps(native)
    def init(tree, *args, **kwargs):
        result = native(tree, *args, **kwargs)
        _bind(tree, MambaComponent.component_type)
        return result

    UnifiedRadixCache.init_hicache = init

