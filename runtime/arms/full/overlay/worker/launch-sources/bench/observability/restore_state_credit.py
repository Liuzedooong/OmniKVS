"""Reserve native Host Mamba indices for exact SSD prefetch under staging pressure."""

from functools import wraps
from threading import local
import tp2_storage as tp


class _Reserve:
    def __init__(self, pool, credits, emit):
        self.pool = pool
        self.credits = credits
        self.emit = emit
        self.held = []

    def replenish(self, reason):
        missing = self.credits - len(self.held)
        if not missing:
            return
        free = self.pool.available_size()
        count = min(missing, free)
        if reason != "rearm" and count != missing:
            raise RuntimeError("Host Mamba pool cannot establish the requested startup reserve")
        if not count:
            return
        indices = self.pool.alloc(count)
        if indices is None:
            if reason != "rearm":
                raise RuntimeError("native Host Mamba startup allocation failed")
            return
        # Each slice is itself a legal, single-slot native allocation result.
        self.held.extend(indices[i:i + 1] for i in range(count))
        event = "osdi_state_credit_rearmed" if reason == "rearm" else "osdi_state_credit_ready"
        self.emit(event, reason=reason, credits=self.credits, held=len(self.held),
                  logical_capacity=self.pool.size, slots=[int(a[0]) for a in self.held],
                  free_before=free, free_after=self.pool.available_size())

    def lend(self, operation, tokens, endpoint):
        if not self.held:
            return None
        index = self.held[-1]
        self.emit("osdi_state_credit_loan", rid=operation.handle.rid,
                  attempt_id=operation.handle.attempt_id, operation_id=operation.id,
                  storage_start=operation.storage_start, selected_tokens=tokens,
                  endpoint_depth=operation.storage_start + tokens, endpoint_hash=endpoint,
                  slot=int(index[0]), credits=self.credits, held_after=len(self.held) - 1,
                  native_staging_exhausted=True)
        # Ownership transfers to the unmodified aux staging / rollback / H2D path.
        return self.held.pop()


def _patch(tree_cls, component_cls, selector, credits, emit, reclaim=None, prefer_mirror=False):
    if getattr(tree_cls, "_osdi_state_credit_installed", False):
        raise RuntimeError("restore state credit was already installed")
    active = local()
    original_init = tree_cls.init_hicache
    original_reset = tree_cls._reset_full
    original_check = tree_cls.check_hicache_events
    original_select = selector.select_checkpoint
    original_aux = tree_cls._alloc_prefetch_aux_staging
    original_alloc = component_cls.alloc_prefetch_staging
    if prefer_mirror:
        original_evict = tree_cls.evict_host

    @wraps(original_init)
    def init(tree, *args, **kwargs):
        result = original_init(tree, *args, **kwargs)
        if tree.host_memory_mode != "cache":
            raise RuntimeError("restore state credit requires the cache-mode Host Mamba pool")
        pool = tree.components[component_cls.component_type]._mamba_pool_host
        if reclaim is None:
            bank = _Reserve(pool, credits, emit)
            bank.replenish("startup")
            tree._osdi_state_credit_bank = bank
        else:
            binding = tree.tree_core._binding
            if not all(callable(getattr(binding, name, None)) for name in
                       ('mamba_mirror_candidates', 'reclaim_mamba_host_mirror')):
                raise RuntimeError("guarded mirror reclaim ABI is absent")
            emit("osdi_mamba_mirror_ready", logical_capacity=pool.size,
                 available=pool.available_size(),
                 policy="verified_disk_mirror_before_native" if prefer_mirror else "verified_disk_mirror")
        return result

    @wraps(original_reset)
    def reset(tree, *args, **kwargs):
        result = original_reset(tree, *args, **kwargs)
        bank = getattr(tree, "_osdi_state_credit_bank", None)
        if bank is not None:
            # The native full reset clears the allocator, including held indices.
            bank.held.clear()
            bank.replenish("reset")
        return result

    @wraps(original_check)
    def check(tree, *args, **kwargs):
        result = original_check(tree, *args, **kwargs)
        bank = getattr(tree, "_osdi_state_credit_bank", None)
        if bank is not None and len(bank.held) < credits:
            bank.replenish("rearm")
        return result

    @wraps(original_select)
    def select(tree, operation, info, alloc_tokens):
        operation._osdi_state_credit_proof = None
        tokens = original_select(tree, operation, info, alloc_tokens)
        if tokens > 0:
            endpoint = operation.hash_value[tokens // tree.page_size - 1]
            operation._osdi_state_credit_proof = (tokens, endpoint)
        return tokens

    @wraps(original_aux)
    def aux(tree, info, hit_tokens):
        op = info.operation
        proof = getattr(op, "_osdi_state_credit_proof", None)
        op._osdi_state_credit_proof = None
        previous = getattr(active, "request", None)
        active.request = None
        try:
            if (proof is not None and proof[0] == hit_tokens
                    and tree.ongoing_prefetch.get(op.handle) is info
                    and op.hash_value[hit_tokens // tree.page_size - 1] == proof[1]):
                active.request = (tree, op, hit_tokens, proof[1])
            return original_aux(tree, info, hit_tokens)
        finally:
            active.request = previous

    @wraps(original_alloc)
    def alloc(component, num_tokens):
        context = getattr(active, "request", None)
        if context is not None and num_tokens == 1 and not prefer_mirror and tp.active(context[0]):
            tree, op, tokens, endpoint = context
            identity = (op.handle.rid, op.handle.attempt_id, op.storage_start, tokens, endpoint)
            pool = component._mamba_pool_host
            if not tp.matching_pressure(tree, "ring_native_free", identity, pool.available_size(), num_tokens):
                return None
            indices = original_alloc(component, num_tokens)
            if tp.unanimous(tree, "ring_native_reserved", identity, indices is not None):
                return indices
            if indices is not None:
                pool.free(indices)
                indices = None
        else:
            indices = original_alloc(component, num_tokens)
        if indices is not None or prefer_mirror or num_tokens != 1 or context is None:
            return indices
        tree, op, tokens, endpoint = context
        if tree.components[component_cls.component_type] is not component:
            return None
        active.request = None
        if reclaim is None:
            return tree._osdi_state_credit_bank.lend(op, tokens, endpoint)
        if reclaim(tree, op, op.storage_start + tokens, emit):
            return original_alloc(component, num_tokens)
        return None

    if prefer_mirror:
        @wraps(original_evict)
        def evict(tree, num_tokens, component_type=None):
            context = getattr(active, "request", None)
            if (component_type == component_cls.component_type and num_tokens == 1
                    and context is not None and context[0] is tree):
                _, op, tokens, _ = context
                if reclaim(tree, op, op.storage_start + tokens, emit):
                    return 1
            if component_type is None:
                return original_evict(tree, num_tokens)
            return original_evict(tree, num_tokens, component_type)

        tree_cls.evict_host = evict

    tree_cls.init_hicache = init
    tree_cls._reset_full = reset
    tree_cls.check_hicache_events = check
    selector.select_checkpoint = select
    tree_cls._alloc_prefetch_aux_staging = aux
    component_cls.alloc_prefetch_staging = alloc
    tree_cls._osdi_state_credit_installed = True


def install(credits, emit, mirror_reclaim=False, prefer_mirror=False):
    if type(credits) is not int or credits not in (0, 1, 2):
        raise ValueError("restore state credits must be 0, 1, or 2")
    if credits and mirror_reclaim:
        raise ValueError("restore credit and mirror reclaim are separate comparison arms")
    if prefer_mirror and not mirror_reclaim:
        raise ValueError("mirror-first restore requires guarded mirror reclamation")
    if not credits and not mirror_reclaim:
        return
    import checkpoint_select
    from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    reclaim = None
    if mirror_reclaim:
        from restore_mirror_reclaim import reclaim_one
        reclaim = reclaim_one
    _patch(UnifiedRadixCache, MambaComponent, checkpoint_select, credits, emit,
           reclaim=reclaim, prefer_mirror=prefer_mirror)
