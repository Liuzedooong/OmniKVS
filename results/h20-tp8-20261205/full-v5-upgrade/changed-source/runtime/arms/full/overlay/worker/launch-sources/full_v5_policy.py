"""Full-only persistent checkpoint selection and L3 reservation policy.

Neither policy owns device/Host allocations. Native insertion, copy, commit,
ACK, retry and release paths retain that ownership.
"""
from dataclasses import dataclass, field
from functools import wraps
import os
from weakref import WeakKeyDictionary


@dataclass
class BoundaryState:
    allowed: set = field(default_factory=set)
    spec_calls: int = 0
    state_specs_kept: int = 0
    state_specs_pruned: int = 0


class BoundaryStates:
    """Content identities outlive node splits/reuse, and never own state slots."""
    def __init__(self, tp, hashes, mamba, emit):
        self.tp, self.hashes, self.mamba, self.emit = tp, hashes, mamba, emit
        self.cores = WeakKeyDictionary()

    def register(self, tree, params):
        key = params.key
        if (key is None or not len(key) or key.is_bigram
                or not getattr(params, '_full_v5_boundaries_known', False)):
            return None
        page = tree.page_size
        hashes = self.hashes(key, page_size=page)
        if not isinstance(hashes, list) or len(hashes) * page != len(key):
            raise RuntimeError('Full-v5 boundary key is not page aligned')
        prompt_end = int(params._full_v5_prompt_end)
        # Chunked inserts are intermediate work, not a request endpoint. A
        # prompt boundary that actually exists in this key is still retained.
        depths = {prompt_end}
        if not params.chunked:
            depths.add(len(key))
        depths = sorted(d for d in depths if 0 < d <= len(key) and d % page == 0)
        identities = tuple((d, hashes[d // page - 1]) for d in depths)
        state = self.cores.get(tree.tree_core)
        # Include previous boundaries: a later insert may revisit a historical
        # endpoint whose first publication is still waiting for Host capacity.
        allowed = set() if state is None else set(state.allowed)
        allowed.update(h for _, h in identities)
        self.tp.uniform(tree, 'full_v5_mamba_boundaries',
                        (len(key), prompt_end, bool(params.chunked), identities,
                         sorted(allowed)), True)
        if state is None:
            state = self.cores[tree.tree_core] = BoundaryState()
        state.allowed = allowed
        return dict(key_tokens=len(key), prompt_end=prompt_end,
                    chunked=bool(params.chunked), boundary_depths=depths,
                    boundary_hashes=[h for _, h in identities],
                    before=(state.spec_calls, state.state_specs_kept,
                            state.state_specs_pruned))

    def finish(self, tree, receipt):
        if receipt is None:
            return
        state = self.cores[tree.tree_core]
        before = receipt.pop('before')
        counts = (state.spec_calls, state.state_specs_kept, state.state_specs_pruned)
        self.emit('full_v5_boundary_insert', **receipt,
                  known_boundary_count=len(state.allowed),
                  spec_calls=counts[0] - before[0],
                  state_specs_kept=counts[1] - before[1],
                  state_specs_pruned=counts[2] - before[2],
                  cumulative_spec_calls=counts[0],
                  cumulative_state_specs_kept=counts[1],
                  cumulative_state_specs_pruned=counts[2],
                  counts_are_planner_probes_not_physical_writes=True)

    def wrap_spec(self, original):
        @wraps(original)
        def build(core, node):
            device, transfers = original(core, node)
            state = self.cores.get(core)
            if state is None:
                return device, transfers
            state.spec_calls += 1
            if transfers.get(self.mamba):
                if core.get_last_hash_value(node) in state.allowed:
                    state.state_specs_kept += 1
                else:
                    state.state_specs_pruned += 1
                    # Return a new map. Keep both the exact native source and
                    # its transfer objects untouched; no dangling slot/pointer.
                    transfers = {k: v for k, v in transfers.items() if k != self.mamba}
            return device, transfers
        return build

    def reset(self, core):
        self.cores.pop(core, None)


def handle_identity(handle):
    return None if handle is None else (handle.rid, handle.attempt_id)


def prefetch_reservation(tree, request, requested_tokens):
    """Bound requested-span reservations; never gate prefix matching or backup.

    Cache-mode native occupancy is measured in the anchor Host pool's token
    slots, including enqueued queries. The prospective span is counted before
    admission. Like H200 full_r2, an otherwise empty reservation permits one
    larger request to make progress, still subject to native physical allocation.
    """
    cc = tree.cache_controller
    scheduler = tree._full_v4_scheduler
    head = next((r.cache_request_handle for r in scheduler.waiting_queue
                 if not r.finished()), None)
    # Early enqueue calls prefetch before appending the new request.
    is_head = head is None or head == request
    percent = int(os.environ.get('OSDI_FULL_V5_PREFETCH_HEAD_PERCENT' if is_head
                                 else 'OSDI_FULL_V5_PREFETCH_PERCENT',
                                 '65' if is_head else '39'))
    if not 0 < percent < 100 or requested_tokens < 0:
        raise ValueError('invalid Full-v5 prefetch reservation')
    capacity = int(cc.mem_pool_host.size)
    occupied = int(cc.prefetch_tokens_occupied)
    page = int(tree.page_size)
    limit = capacity * percent // 100 // page * page
    holders = getattr(tree, '_ready_holds', None)
    holds = {} if holders is None else holders.holds
    held_tokens = sum(h.loaded_tokens for h in holds.values())
    inflight = len(tree.ongoing_prefetch)
    empty_progress = held_tokens == 0 and occupied == 0
    token_ok = held_tokens + occupied + requested_tokens <= limit or empty_progress
    window_limit = 4 if is_head else 3
    allowed = token_ok and len(holds) + inflight < window_limit
    detail = dict(queue_head=handle_identity(head), is_head=is_head,
                  percent=percent, host_token_capacity=capacity,
                  occupied_tokens=occupied, requested_tokens=requested_tokens,
                  held_tokens=held_tokens, held_requests=len(holds), inflight_requests=inflight,
                  window_limit=window_limit, empty_progress_exception=empty_progress and requested_tokens > limit,
                  limit_tokens=limit, prospective_tokens=held_tokens + occupied + requested_tokens,
                  local_allowed=allowed)
    # Occupancy can differ while native ACKs are in flight; readiness is MIN
    # reduced by the existing native_prefetch_capacity vote. Identity fields
    # (head/config/span) must agree before any rank submits an operation.
    scope = (handle_identity(head), is_head, percent, capacity, requested_tokens)
    return allowed, detail, scope


def observe_prefetch(tree, request, allowed, detail):
    from prefetch_timing import _trace
    _trace('full_v5_prefetch_reservation', rid=request.rid,
           attempt_id=request.attempt_id, allowed=bool(allowed), **detail)


def record_prefetch_decision(tree, request, allowed, storage_hit_end, priority):
    pending = getattr(tree, '_osdi_deferred_hits', None)
    if pending is None:
        pending = tree._osdi_deferred_hits = {}
    if allowed:
        pending.pop(request.rid, None)
        return storage_hit_end
    old = pending.get(request.rid)
    if storage_hit_end is None and old is not None:
        storage_hit_end = old[0]
    pending[request.rid] = (storage_hit_end, getattr(tree, '_osdi_host_release_epoch', 0), bool(priority))
    return storage_hit_end


def releaser_state(scheduler, req, admitted=()):
    tree = scheduler.tree_cache
    queue = list(scheduler.waiting_queue)
    pos = next((i for i, r in enumerate(queue) if r is req), len(queue))
    ahead = {r.cache_request_handle for r in queue[:pos] if not r.finished()}
    holders = getattr(tree, '_ready_holds', None)
    held_ahead = bool(holders and any(h in ahead for h in holders.holds))
    batch = getattr(scheduler, 'running_batch', None)
    running = bool(batch and any(not r.finished() for r in batch.reqs))
    chunked = getattr(scheduler, 'chunked_req', None)
    running = running or (chunked is not None and not chunked.finished())
    ready = bool(tree.ongoing_prefetch or getattr(tree, 'ongoing_write_through', None)
                 or running or admitted or held_ahead)
    return ready, pos == 0, tuple(sorted(handle_identity(h) for h in ahead))


def deferred_retry_ready(scheduler, req, storage_hit_end):
    import tp2_storage as tp
    tree = scheduler.tree_cache
    record = getattr(tree, '_osdi_deferred_hits', {}).get(req.rid)
    tp.uniform(tree, 'full_v5_deferred_retry_present', handle_identity(req.cache_request_handle), record is not None)
    if record is None:
        return True, storage_hit_end
    end, epoch, priority = record
    if storage_hit_end is None:
        storage_hit_end = end
    releaser, head, ahead = releaser_state(scheduler, req)
    changed = getattr(tree, '_osdi_host_release_epoch', 0) != epoch
    ready = changed or (head and not priority) or not releaser
    scope = (handle_identity(req.cache_request_handle), end, priority, head, ahead)
    ready = tp.unanimous(tree, 'full_v5_deferred_retry_ready', scope, ready)
    if not ready:
        tree.storage_prefetch_retries.poll_miss(req.rid, storage_hit_end)
    return ready, storage_hit_end


def deferred_admission_wait(scheduler, req, admitted=()):
    """Keep known delayed hits while a real predecessor can free capacity.

    Native poll_miss deliberately drops speculative head retries. Under early
    timing, this admission hook therefore rechecks the deferred head explicitly
    using the same epoch/priority guard instead of adding a late-timing policy.
    """
    import tp2_storage as tp
    from prefetch_timing import _trace
    tree = scheduler.tree_cache
    deferred = getattr(tree, '_osdi_deferred_hits', {})
    record = deferred.get(req.rid)
    retries = tree.storage_prefetch_retries
    pending = record is not None or (retries is not None and req.rid in retries._pending)
    identity = handle_identity(req.cache_request_handle)
    tp.uniform(tree, 'full_v5_deferred_admission_present', identity, pending)
    if not pending:
        return False
    tp.uniform(tree, 'full_v5_deferred_admission_record', identity, record is not None)
    if record is not None:
        scheduler._retry_storage_prefetch(req, record[0])
        active = req.cache_request_handle in tree.ongoing_prefetch
        tp.uniform(tree, 'full_v5_deferred_admission_operation', identity, active)
        if active:
            return True
    releaser, head, ahead = releaser_state(scheduler, req, admitted)
    # One rank still owning a true releaser keeps every rank in the wait path.
    wait = not tp.unanimous(tree, 'full_v5_deferred_admission_releaser',
                            (identity, head, ahead), not releaser)
    if wait:
        return True
    # H200's no-forward-releaser escape owns no prefetch operation or Host
    # frame. Disclose the unissued endpoint instead of claiming a cache hit.
    deferred.pop(req.rid, None)
    if retries is not None:
        retries.cancel(req.rid)
    req.storage_prefetch_last_match_len = len(req.prefix_indices) + req.host_hit_length
    _trace('full_v5_deferred_native_progress', rid=req.rid,
           attempt_id=req.cache_request_handle.attempt_id,
           storage_hit_end=None if record is None else record[0],
           release_epoch=getattr(tree, '_osdi_host_release_epoch', 0),
           reason='no_forward_releaser_no_operation', owned_prefetch_frames_dropped=0,
           unissued_known_endpoint_abandoned=record is not None and record[0] is not None)
    return False
