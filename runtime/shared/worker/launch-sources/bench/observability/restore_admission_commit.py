"""Hold a complete SSD read in its existing staging allocation until prefill can run."""

from dataclasses import dataclass
from functools import wraps
import time


@dataclass(frozen=True)
class _Staged:
    operation: object
    stage_ns: int
    expires_ns: int


def _complete(operation, page_size):
    if not operation.hash_value or operation.completed_tokens != len(operation.hash_value) * page_size:
        return False
    if not operation.pool_transfers_done:
        return False
    transfers = [t for t in operation.pool_transfers or () if t.indices_from_pool is None]
    if len(transfers) != 1 or transfers[0].name != "mamba":
        return False
    transfer = transfers[0]
    return (
        operation.host_indices.numel() == operation.completed_tokens
        and transfer.keys == [operation.hash_value[-1]]
        and transfer.host_indices is not None
        and int(transfer.host_indices.numel()) == 1
        and operation.pool_storage_result.extra_pool_hit_pages.get(transfer.name) == 1
    )


def _install(cache_cls, mamba, emit, clock=time.monotonic_ns):
    native_drain = cache_cls._drain_storage_control_queues_impl
    native_result = cache_cls._handle_prefetch_result
    native_progress = cache_cls.check_prefetch_progress
    native_abort = cache_cls.release_aborted_request
    native_reset = cache_cls._reset_full
    native_init = cache_cls.init_hicache

    def record(event, op, **fields):
        emit(event, rid=op.handle.rid, attempt_id=op.handle.attempt_id,
             operation_id=op.id,
             depth=op.storage_start + op.completed_tokens,
             digest=op.hash_value[-1], **fields)

    def commit(tree, staged, reason):
        op = staged.operation
        current = tree.ongoing_prefetch.get(op.handle)
        if current is None or current.operation is not op:
            raise RuntimeError("staged restore lost native ownership before commit")
        native_result(tree, op)
        tree._osdi_restore_staged = None
        record("osdi_restore_staged_commit", op, reason=reason,
               stage_wait_ns=clock() - staged.stage_ns)

    @wraps(native_init)
    def init(tree, *args, **kwargs):
        result = native_init(tree, *args, **kwargs)
        if (tree.host_memory_mode != "cache" or tree.buffer_pipeline is not None
                or tree.tp_world_size != 1 or tree.pp_size != 1
                or mamba not in tree.components or tree.prefetch_stop_policy != "wait_complete"):
            raise RuntimeError("admission commit requires single-rank Mamba cache-mode wait_complete")
        tree._osdi_restore_staged = None
        tree._osdi_restore_ack_drain = False
        emit("osdi_restore_admission_commit_ready", pending_limit=1)
        return result

    @wraps(native_result)
    def result(tree, operation):
        if (tree._osdi_restore_ack_drain and tree._osdi_restore_staged is None
                and _complete(operation, tree.page_size)
                and tree.components[mamba]._mamba_pool_host.available_size() == 0):
            # All bytes are already owned by ongoing_prefetch, exactly as during I/O.
            # Keep its native anchor and free-list ownership. The ordinary ACK tail
            # releases an empty FULL remainder when this operation is complete.
            now = clock()
            hold_ns = int(tree.prefetch_timeout_base * 1e9 +
                          len(operation.hash_value) * tree.prefetch_timeout_per_page * 1e9)
            tree._osdi_restore_staged = _Staged(operation, now, now + hold_ns)
            record("osdi_restore_staged_ready", operation, hold_ns=hold_ns,
                   staged_full_tokens=operation.completed_tokens, staged_mamba_slots=1)
            return None
        return native_result(tree, operation)

    @wraps(native_progress)
    def progress(tree, request):
        if has_private_restore(tree, request):
            # Let the request enter the adder without publishing the staging.
            return True
        return native_progress(tree, request)

    def has_private_restore(tree, request):
        staged = tree._osdi_restore_staged
        return staged is not None and staged.operation.handle == request

    def commit_private_restore(tree, req, existing_prefix):
        request = req.cache_request_handle
        if not has_private_restore(tree, request):
            return False
        staged = tree._osdi_restore_staged
        op = staged.operation
        if existing_prefix >= op.storage_start + op.completed_tokens:
            # The current joint match already covers this staged recovery.
            abort(tree, request)
            return False

        commit(tree, staged, "prefill_budget_passed")
        tokens, start, generation = tree.pop_prefetch_loaded_span_with_generation(request)
        if tokens:
            req.storage_hit_length = tokens
            req.storage_hit_start = start
            req.host_hit_is_storage = False
            req._ready_hold_generation = generation
        # Replace deferred COW metadata from the shallower match before native
        # load-back (or a new device-mamba match) installs the correct source.
        req.kv.mamba_cow_src_index = None
        req.kv.mamba_needs_clear = False
        req.init_next_round_input(tree)
        return True

    @wraps(native_drain)
    def drain(tree, *args, **kwargs):
        staged = tree._osdi_restore_staged
        if staged is not None and clock() >= staged.expires_ns:
            commit(tree, staged, "wait_budget")
        tree._osdi_restore_ack_drain = True
        try:
            return native_drain(tree, *args, **kwargs)
        finally:
            tree._osdi_restore_ack_drain = False

    @wraps(native_abort)
    def abort(tree, request):
        staged = tree._osdi_restore_staged
        result = native_abort(tree, request)
        if staged is not None and staged.operation.handle == request:
            tree._osdi_restore_staged = None
            record("osdi_restore_staged_cancel", staged.operation)
        return result

    @wraps(native_reset)
    def reset(tree):
        tree._osdi_restore_staged = None
        return native_reset(tree)

    cache_cls.init_hicache = init
    cache_cls._handle_prefetch_result = result
    cache_cls.check_prefetch_progress = progress
    cache_cls.has_private_restore = has_private_restore
    cache_cls.commit_private_restore = commit_private_restore
    cache_cls._drain_storage_control_queues_impl = drain
    cache_cls.release_aborted_request = abort
    cache_cls._reset_full = reset


def install(emit):
    from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    _install(UnifiedRadixCache, MambaComponent.component_type, emit)
