"""Do not launch a native continuation until both TP2 ranks own enough pages."""
import time

import tp2_storage as tp


def prepare_extend(tree, estimated, prefix_lens_cpu, seq_lens_cpu):
    """Keep the native headroom eviction on a phase both scheduler ranks enter."""
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
    from sglang.srt.mem_cache.common import evict_from_tree_cache
    from sglang.srt.utils import get_num_new_pages

    allocator = tree.token_to_kv_pool_allocator
    if not tp.active(tree) or type(allocator) is not PagedTokenToKVPoolAllocator:
        evict_from_tree_cache(tree, estimated)
        return {}

    pages = get_num_new_pages(seq_lens=seq_lens_cpu, prefix_lens=prefix_lens_cpu,
                              page_size=allocator.page_size)
    identity = (estimated, pages, len(seq_lens_cpu))
    need = pages * allocator.page_size
    least, greatest = tp._votes(tree, "extend_preevict_capacity", identity, allocator.available_size())
    if least == greatest and least < estimated:
        evict_from_tree_cache(tree, estimated)
        ready = tp.unanimous(tree, "extend_capacity_after_evict", identity, allocator.available_size() >= need)
    else:
        # An unequal extra guard-page shortfall can only skip eviction when
        # the actual batch allocation already fits on both ranks.
        ready = least >= need
    if not ready:
        raise RuntimeError("TP2 native prefill does not own its exact destination pages")
    return {"num_new_pages": pages}


def admit(adder, req, extend):
    tree = adder.tree_cache
    if not tp.active(tree):
        return extend
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
    from sglang.srt.mem_cache.allocation import evict_from_tree_cache
    from sglang.srt.mem_cache.prefill_budget import PrefillBudget

    allocator = tree.token_to_kv_pool_allocator
    if type(allocator) is not PagedTokenToKVPoolAllocator or type(adder.memory_budget) is not PrefillBudget:
        return extend
    start = len(req.prefix_indices)
    page = allocator.page_size
    padded_start = -(-start // page)
    free = allocator.available_size()
    proposal = (tp.request_identity(req), start, len(req.full_untruncated_fill_ids), page)
    needed = (-(-(start + extend) // page) - padded_start) * page
    # Local budget snapshots may propose different extents. The low bit carries
    # exact readiness, so the usual equal proposal needs only this one vote.
    first, last = tp._votes(tree, "chunk_extent_and_capacity", proposal, 2 * extend + int(free >= needed))
    extend = first // 2
    if extend == last // 2 and first % 2:
        return extend
    needed = (-(-(start + extend) // page) - padded_start) * page
    identity = (proposal, extend, needed)
    if extend != last // 2 and tp.unanimous(tree, "chunk_common_extent_fits", identity, free >= needed):
        return extend
    # Call the existing native eviction on equal physical pressure only.
    # Borrowed or unpublished pages never count as available through this guard.
    if (tp.matching_pressure(tree, "chunk_matching_pressure", identity, free, needed)
            and tp.unanimous(tree, "chunk_can_reclaim", identity, free + tree.full_evictable_size() >= needed)):
        evict_from_tree_cache(tree, needed)
    if tp.unanimous(tree, "chunk_pages_committable", identity, allocator.available_size() >= needed):
        return extend
    return None


def outstanding_cache_work(tree):
    cc = tree.cache_controller
    # SSD write ACKs own Host references only. Wait for work that can release
    # Device ownership, rather than waiting for unrelated persistence.
    return any((tree.ongoing_write_through, tree.ongoing_load_back,
                cc.write_queue, cc.ack_write_queue, cc.load_queue, cc.ack_load_queue))


def emit_once(scheduler, req, action, **detail):
    from rev15_observability import trace

    mark = (tp.request_identity(req), len(req.prefix_indices), action)
    if getattr(scheduler, "_osdi_chunk_pressure_mark", None) != mark:
        scheduler._osdi_chunk_pressure_mark = mark
        trace("tp2_chunk_backpressure", rid=mark[0][0], attempt_id=mark[0][1], prefix_tokens=mark[1],
              action=action, **detail)


def wait_or_retract(scheduler, running_batch):
    """Park in place while any owner may release pages; reuse native retraction otherwise."""
    tree = scheduler.tree_cache
    req = scheduler.chunked_req
    start = len(req.prefix_indices)
    identity = (tp.request_identity(req), start)
    cache_pending = outstanding_cache_work(tree)
    safe = (running_batch.is_empty() and scheduler.last_batch is None
            and not getattr(scheduler, "result_queue", ()) and req.inflight_middle_chunks == 0)
    if not tp.unanimous(tree, "chunk_no_transient_owner", identity, safe and not cache_pending):
        emit_once(scheduler, req, "park", cache_pending=cache_pending,
                  decoder_ready=not running_batch.is_empty())
        # Leave outstanding model results to the stock footer instead of
        # waiting on a fence whose release could depend on that footer.
        if safe:
            time.sleep(.001)
        return

    if any(queued is req for queued in scheduler.waiting_queue):
        raise RuntimeError("chunk continuation already appears in the native queue")
    allocator = tree.token_to_kv_pool_allocator
    prior = getattr(req, "_osdi_chunk_backpressure_retract_depth", None)
    limit = scheduler.max_queued_requests
    cannot_resume = (len(req.full_untruncated_fill_ids) > allocator.size
                     or (prior is not None and start <= prior)
                     or (limit is not None and len(scheduler.waiting_queue) >= limit))
    if not tp.uniform(tree, "chunk_permanent_disposition", identity, cannot_resume):
        from sglang.srt.mem_cache.common import release_kv_cache

        emit_once(scheduler, req, "retract")
        # The native retraction owns this release/reset pair. Its optional
        # post-release decoder eviction has rank-local shortfalls and can
        # enter a collective on only one rank, so leave eviction to the next
        # consensus-checked scheduler pass.
        if scheduler.hisparse_coordinator is not None and not req.finished():
            scheduler.hisparse_coordinator.retract_req(req)
        release_kv_cache(req, tree, is_insert=False)
        req.reset_for_retract()
        scheduler.chunked_req = None
        req._osdi_chunk_backpressure_retract_depth = start
        scheduler._add_request_to_queue(req, is_retracted=True)
        if (not scheduler.waiting_queue or scheduler.waiting_queue[-1] is not req
                or sum(x is req for x in scheduler.waiting_queue) != 1):
            raise RuntimeError("native pressure retraction did not enqueue the request exactly once")
    else:
        # Let the scheduler's established chunk-abort owner retire resources
        # and notify this one client. No duplicate release in this helper.
        emit_once(scheduler, req, "capacity_abort", prior_retract_depth=prior,
                  prompt_tokens=len(req.full_untruncated_fill_ids), pool_tokens=allocator.size)
        scheduler._pending_chunked_abort_req = req
