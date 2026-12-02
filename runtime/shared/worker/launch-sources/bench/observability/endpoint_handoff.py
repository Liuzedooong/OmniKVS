"""Request-local scheduling hints for an already offered, exact hybrid prefix.

No cache object or token is transferred by these hooks. The consumer always
re-enters the regular FCFS late-read, lookup and admission path.
"""
from functools import wraps
from threading import local
from time import monotonic_ns

MIN_GAIN = 1024
STALLED_NS = 2_000_000_000
LIMIT_NS = 8_000_000_000


def eligible(req):
    return (not req.finished() and not req.output_ids and not req.return_logprob
            and req.session is None and req.input_embeds is None
            and req.positional_embed_overrides is None and req.beam_group is None
            and req.multimodal_inputs is None)


def shared_end(owner, consumer, page):
    """Longest exact, page-aligned prefix within the consumer's legal limit."""
    if (owner is consumer or owner.extra_key != consumer.extra_key
            or owner.cache_salt != consumer.cache_salt):
        return 0
    choices = getattr(owner, '_osdi_shared_ends', None)
    if choices is None:
        choices = owner._osdi_shared_ends = {}
    key = consumer.cache_request_handle
    if key in choices:
        return choices[key]
    left, right = owner.origin_input_ids, consumer.origin_input_ids
    limit = consumer._compute_max_prefix_len(len(right))
    pages = min(len(left), len(right), limit) // page
    low, high = 0, pages
    if pages and left[:page] == right[:page]:
        low = 1
        while low < high:
            mid = (low + high + 1) // 2
            if left[low * page:mid * page] == right[low * page:mid * page]:
                low = mid
            else:
                high = mid - 1
    choices[key] = low * page
    return choices[key]


def nominate(owner, waiting, excluded, page, grid, state_chunk):
    """Use the existing single snapshot slot; leave native branch choices first."""
    if not eligible(owner) or owner.mamba_branching_seqlen is not None:
        return None
    start = len(owner.prefix_indices)
    default = start + (owner.extend_range.length // grid) * grid
    if default <= start + MIN_GAIN or default % page:
        return None
    best = None
    for consumer in waiting:
        if id(consumer) in excluded or not eligible(consumer):
            continue
        fork = shared_end(owner, consumer, page)
        matched = len(consumer.prefix_indices) + consumer.host_hit_length
        if (fork - max(start, matched) >= MIN_GAIN and fork < default
                and (fork - start) % state_chunk == 0):
            # A deeper usable point saves more work for this consumer. FCFS
            # iteration provides deterministic tie-breaking.
            if best is None or fork - max(start, matched) > best[0]:
                best = (fork - max(start, matched), fork, consumer, default)
    return best


def transferable(owner, consumer, depth, page):
    if not eligible(owner) or depth <= 0 or depth % page:
        return False
    known = len(consumer.prefix_indices) + consumer.host_hit_length
    return depth - known >= MIN_GAIN and shared_end(owner, consumer, page) >= depth


def lease(req, candidate, now):
    """One bounded wait per enqueue epoch with absolute and no-progress limits."""
    epoch = req._osdi_timing_epoch
    state = getattr(req, '_osdi_endpoint_lease', None)
    if state is None or state['epoch'] != epoch:
        state = req._osdi_endpoint_lease = dict(epoch=epoch, active=False, spent=False)
    if state['spent']:
        return False, None
    if state['active']:
        current = (candidate is not None and candidate[:3] == state['key'])
        if current and candidate[3] > state['progress']:
            state.update(progress=candidate[3], advanced=now)
        expired = now - state['began'] >= LIMIT_NS or now - state['advanced'] >= STALLED_NS
        if not current or expired:
            state.update(active=False, spent=True)
            return False, ('release', state['key'], now - state['began'],
                           'timeout' if expired else 'producer_no_longer_pending')
        return True, None
    if candidate is not None:
        state.update(active=True, key=candidate[:3], progress=candidate[3], began=now, advanced=now)
        return True, ('wait', state['key'], 0, 'pending_endpoint')
    return False, None


def install(mode, emit):
    from prefetch_timing import Timing
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.schedule_policy import SchedulePolicy
    from sglang.srt.runtime_context import mamba_cache_chunk_size, mamba_checkpoint_grid
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    if mode not in ('observe', 'handoff', 'nominate'):
        raise ValueError(mode)
    state = local()
    priority = SchedulePolicy.calc_priority
    prepare = ScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend
    candidate = Timing.candidate
    publish = UnifiedRadixCache.cache_unfinished_req

    @wraps(priority)
    def snapshot(policy, waiting_queue, *args, **kwargs):
        result = priority(policy, waiting_queue, *args, **kwargs)
        state.waiting = waiting_queue
        return result

    @wraps(prepare)
    def track(batch, req):
        waiting = getattr(state, 'waiting', ())
        page = batch.tree_cache.page_size
        choice = nominate(req, waiting, {id(x) for x in batch.reqs}, page,
                          mamba_checkpoint_grid(page), mamba_cache_chunk_size())
        if choice is None:
            return prepare(batch, req)
        _, fork, consumer, default = choice
        native_branch = req.mamba_branching_seqlen
        if mode == 'nominate':
            req.mamba_branching_seqlen = fork
        try:
            result = prepare(batch, req)
        finally:
            req.mamba_branching_seqlen = native_branch
        actual = req.kv.mamba_last_track_seqlen
        emit('osdi_endpoint_track', mode=mode, rid=req.rid, consumer=consumer.rid,
             fork=fork, default=default, actual=actual, track_arg=int(result.track_seqlen),
             start=len(req.prefix_indices), extend=req.extend_range.length,
             batch_size=len(batch.reqs), enabled=bool(result.track_mask))
        req._osdi_endpoint_track = (consumer.rid, fork, actual)
        return result

    @wraps(publish)
    def record_publish(tree, req, *args, **kwargs):
        result = publish(tree, req, *args, **kwargs)
        track_info = getattr(req, '_osdi_endpoint_track', None)
        if track_info is not None:
            consumer, fork, tracked = track_info
            req._osdi_endpoint_track = None
            emit('osdi_endpoint_post_insert', mode=mode, rid=req.rid, consumer=consumer,
                 fork=fork, tracked=tracked, protected=req.kv.cache_protected_len,
                 node=int(req.last_node) if req.last_node is not None else None)
        return result

    def pending(timing, scheduler, req, adder):
        page = scheduler.page_size
        grid = mamba_checkpoint_grid(page)
        for owner in adder.can_run_list:
            if not eligible(owner):
                continue
            start = len(owner.prefix_indices)
            depth = start + owner.extend_range.length // grid * grid
            branch = owner.mamba_branching_seqlen
            if branch is not None and start < branch < depth:
                depth = branch
            if mode == 'nominate':
                choice = nominate(owner, getattr(state, 'waiting', ()),
                                  {id(item) for item in adder.can_run_list},
                                  page, grid, mamba_cache_chunk_size())
                if choice is not None:
                    depth = choice[1]
            if depth > start and transferable(owner, req, depth, page):
                return owner.rid, 'prefill', depth, 0
        previous = scheduler.last_batch
        if scheduler.enable_overlap and previous is not None and previous.forward_mode.is_extend():
            for owner in previous.reqs:
                depth = owner.kv.mamba_last_track_seqlen or 0
                if depth > owner.kv.cache_protected_len and transferable(owner, req, depth, page):
                    return owner.rid, 'prefill', depth, 1
        for owner in scheduler.waiting_queue[:2]:
            if owner is req or not eligible(owner):
                continue
            info = scheduler.tree_cache.ongoing_prefetch.get(owner.cache_request_handle)
            if info is None:
                continue
            op = info.operation
            # Only join a confirmed storage hit, checked against the exact
            # logical endpoint. A query with no identified endpoint is insufficient.
            if op.storage_hit_count <= 0:
                continue
            depth = op.storage_start + op.storage_hit_count
            if transferable(owner, req, depth, page):
                return owner.rid, 'storage', depth, op.completed_tokens
        return None

    @wraps(candidate)
    def gate(timing, scheduler, req, position, adder, running_bs, chunked_active, allocatable_reqs=None):
        if (timing.mode == 'late' and position < 2 and eligible(req)
                and adder.budget_state() == scheduler._osdi_continue_result
                and req.cache_request_handle not in scheduler.tree_cache.ongoing_prefetch
                and not scheduler.tree_cache.prefetch_loaded_tokens_by_reqid.get(req.cache_request_handle, 0)):
            producer = pending(timing, scheduler, req, adder)
            hold, event = lease(req, producer, monotonic_ns())
            if event is not None:
                action, (rid, source, depth), waited, reason = event
                emit('osdi_endpoint_' + action, rid=req.rid, mode=mode, producer=rid,
                     source=source, depth=depth, wait_ns=waited, reason=reason,
                     applied=mode != 'observe', position=position,
                     previous_match=len(req.prefix_indices) + req.host_hit_length)
            if hold and mode != 'observe':
                return False
        return candidate(timing, scheduler, req, position, adder, running_bs,
                         chunked_active, allocatable_reqs)

    SchedulePolicy.calc_priority = snapshot
    ScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend = track
    Timing.candidate = gate
    UnifiedRadixCache.cache_unfinished_req = record_publish
    emit('osdi_endpoint_handoff_installed', mode=mode, min_gain=MIN_GAIN,
         deadline_ns=LIMIT_NS, stall_ns=STALLED_NS)
