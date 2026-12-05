"""FCFS cache prefetch-timing experiment; scheduler-thread only.

The configured near-head window delays the complete native query, without retaining any
additional host receipt. The request object owns attempt-local bookkeeping.
"""
import atexit
from collections import Counter
import json
import logging
import os
import time
import tp2_storage as tp_storage
from full_v4_trace_io import append as _append, flush as _flush_io

LOG = logging.getLogger(__name__)
_TICK_EVENTS = frozenset(('timing_adder_break', 'timing_head_bypass_opportunity'))
_TICK_STATES = {}
_TICK_HEAD = None
_TICK_SEEN = Counter()
_TICK_RAW = Counter()
_TICK_SUPPRESSED = Counter()
_TICK_REPORTED = Counter()
_TICK_WRITE_ERRORS = 0
_TICK_LAST_FLUSH_NS = 0
_TRACE_SEQUENCE = 0
_TRACE_LAST_EVENT_NS = None
_TICK_COMPLETE = False


def _write_trace(event, **fields):
    global _TICK_WRITE_ERRORS
    try:
        path = os.environ.get('OSDI_PREFETCH_TIMING_TRACE')
        if not path:
            return False
        row = {'event': event, 'wall_ns': time.time_ns(),
               'trace_sequence': _TRACE_SEQUENCE,
               'monotonic_ns': time.monotonic_ns(), 'pid': os.getpid(), **fields}
        payload = (json.dumps(row, allow_nan=False, sort_keys=True) + '\n').encode()
        _append(path, payload)
        return True
    except BaseException:
        _TICK_WRITE_ERRORS += 1
        try:
            LOG.exception('prefetch timing observation failed')
        except BaseException:
            pass
        return False


def _flush_tick(state):
    count = state['pending']
    if count and _write_trace('timing_tick_repeats',
            source_event=state['event'], repeated_state=state['fields'],
            suppressed_count=count, first_monotonic_ns=state['first_ns'],
            last_monotonic_ns=state['last_ns'],
            first_scan=state['first_scan'], last_scan=state['last_scan']):
        _TICK_REPORTED[state['event']] += count
        state['pending'] = 0


def flush_tick_trace(*, final=False, reason='periodic'):
    global _TICK_LAST_FLUSH_NS, _TICK_COMPLETE, _TICK_WRITE_ERRORS
    path = os.environ.get('OSDI_PREFETCH_TIMING_TRACE')
    if not path:
        return
    for state in _TICK_STATES.values():
        _flush_tick(state)
    _TICK_LAST_FLUSH_NS = time.monotonic_ns()
    pending = sum(s['pending'] for s in _TICK_STATES.values())
    complete = bool(final and not pending and not _TICK_WRITE_ERRORS)
    written = _write_trace('timing_tick_census', covered_events=sorted(_TICK_EVENTS),
                 observed_counts=dict(_TICK_SEEN), raw_written_counts=dict(_TICK_RAW),
                 suppressed_counts=dict(_TICK_SUPPRESSED),
                 reported_suppressed_counts=dict(_TICK_REPORTED),
                 pending_suppressed=pending, trace_sequence=_TRACE_SEQUENCE,
                 last_event_monotonic_ns=_TRACE_LAST_EVENT_NS,
                 write_errors=_TICK_WRITE_ERRORS, complete=complete, reason=reason,
                 buffer_commit='flush+fsync+close' if final else 'flush',
                 coverage_through_monotonic_ns=_TICK_LAST_FLUSH_NS)
    try:
        _flush_io(path, durable=final, close=final)
        _TICK_COMPLETE = written and complete
    except OSError:
        _TICK_WRITE_ERRORS += 1
        _TICK_COMPLETE = False
        LOG.exception('prefetch timing flush failed')


def tick_trace_heartbeat():
    if time.monotonic_ns() - _TICK_LAST_FLUSH_NS >= 5_000_000_000 and not _TICK_COMPLETE:
        flush_tick_trace()


def _trace(event, **fields):
    global _TICK_HEAD, _TRACE_SEQUENCE, _TRACE_LAST_EVENT_NS
    if not os.environ.get('OSDI_PREFETCH_TIMING_TRACE'):
        return
    # A previously final journal is explicitly reopened before any later
    # event, even if that event is coalesced. Old complete rows are not final.
    if _TICK_COMPLETE:
        flush_tick_trace(final=False, reason='activity_resumed')
    _TRACE_SEQUENCE += 1
    _TRACE_LAST_EVENT_NS = time.monotonic_ns()
    # Only these two tick diagnostics are coalesced. Real lifecycle records,
    # admission/drain and every error remain individual rows and end a run.
    error = any(value for key, value in fields.items()
                if 'error' in key or 'exception' in key or 'failure' in key)
    if event not in _TICK_EVENTS or error:
        for state in _TICK_STATES.values():
            _flush_tick(state)
        _TICK_STATES.clear()
        if event in _TICK_EVENTS:
            _TICK_SEEN[event] += 1
        written = _write_trace(event, **fields)
        if event in _TICK_EVENTS and written:
            _TICK_RAW[event] += 1
        tick_trace_heartbeat()
        return
    now = time.monotonic_ns()
    head = fields.get('queue_head')
    if head != _TICK_HEAD:
        for state in _TICK_STATES.values():
            _flush_tick(state)
        _TICK_STATES.clear()
        _TICK_HEAD = head
    key = (event, fields.get('rid'), fields.get('attempt_id'), fields.get('enqueue_epoch'))
    # scan is only a tick sequence number. Keep all capacity, verdict,
    # follower, position and request identity changes without approximation.
    detail = {name: value for name, value in fields.items() if name != 'scan'}
    prior = _TICK_STATES.get(key)
    _TICK_SEEN[event] += 1
    if prior is not None and prior['fields'] == detail:
        if not prior['pending']:
            prior['first_ns'] = now
            prior['first_scan'] = fields.get('scan')
        prior['pending'] += 1
        prior['last_ns'] = now
        prior['last_scan'] = fields.get('scan')
        _TICK_SUPPRESSED[event] += 1
    else:
        if prior is not None:
            _flush_tick(prior)
        _TICK_STATES[key] = dict(event=event, fields=detail, pending=0,
                                 first_ns=now, last_ns=now,
                                 first_scan=fields.get('scan'), last_scan=fields.get('scan'))
        if _write_trace(event, **fields):
            _TICK_RAW[event] += 1
    if now - _TICK_LAST_FLUSH_NS >= 5_000_000_000:
        flush_tick_trace()


atexit.register(flush_tick_trace, final=True, reason='process_exit')


def gpu_fit(req, adder):
    """O(1) native footprint gate; no query, match, issued or Host mutation."""
    prompt = adder.ceil_paged_tokens(len(req.origin_input_ids))
    output = (adder._deterministic_output_tokens(req)
              if getattr(req.sampling_params, 'ignore_eos', False) else adder._swa_new_tokens(req))
    need = prompt + output + adder.per_req_token_overhead
    return need <= adder.rem_total_tokens, dict(gpu_need_tokens=need, gpu_room_tokens=adder.rem_total_tokens)


class Timing:
    def __init__(self, mode, *, policy, priority, tp, pp, disagg, storage,
                 buffer_pipeline, hold_mode, pool_mode):
        if mode not in ('early', 'late', 'late_lookahead'):
            raise ValueError('unknown prefetch timing policy')
        self.tp2 = tp > 1 and tp_storage.active()
        if self.tp2 and mode not in ('early', 'late'):
            raise RuntimeError('unsupported TP2 prefetch timing policy')
        if (policy != 'fcfs' or priority or not (tp == 1 or self.tp2) or pp != 1 or
                disagg != 'null' or not storage or buffer_pipeline is not None or
                hold_mode != 'off' or pool_mode != 'on'):
            raise RuntimeError('unsupported prefetch timing experiment configuration')
        self.mode = mode
        self.window = int(os.environ.get('OSDI_PREFETCH_WINDOW', '4'))
        if self.window < 1:
            raise ValueError('prefetch window must be positive')
        self._outside = {}
        _trace('timing_startup', policy=mode, window=self.window, outside_limit=2, scheduler_pid=os.getpid(),
               coalesced_tick_events=sorted(_TICK_EVENTS), ignored_tick_fields=['scan'],
               repeat_heartbeat_s=5.0, buffered_append_bytes=128*1024,
               tick_count_semantics='raw rows plus reported suppressed_count; '
               'missing final census or write errors leave the unseen tail unknown')

    @staticmethod
    def state(req):
        handle = req.cache_request_handle
        state = getattr(req, '_osdi_timing_state', None)
        if state is None or state['handle'] != handle:
            state = {'handle': handle, 'epoch': getattr(req, '_osdi_timing_epoch', 0), 'issued': False, 'gate': False,
                     'window_skip': False, 'noop_epochs': None, 'pending': False, 'ready': False, 'lookahead_tried': False, 'lookahead_armed': False, 'lookahead_next_gate': False}
            req._osdi_timing_state = state
        return state

    @staticmethod
    def emit(req, event, **fields):
        try:
            handle = req.cache_request_handle
            _trace(event, rid=handle.rid, attempt_id=handle.attempt_id,
                   enqueue_epoch=getattr(req, '_osdi_timing_epoch', 0), **fields)
        except BaseException:
            pass

    @staticmethod
    def op(tree, req):
        try:
            return tree.ongoing_prefetch[req.cache_request_handle].operation.id
        except (KeyError, AttributeError, TypeError):
            return None
        except BaseException:
            return None

    def enqueue(self, scheduler, req, is_retracted=False):
        # A normal retract reuses the handle: enqueue itself defines the epoch.
        # An already-live native operation or retry remains native-owned and
        # must not be delayed merely because this is a fresh enqueue epoch.
        prior = getattr(req, '_osdi_timing_state', None)
        inherited = False
        if self.mode in ('late', 'late_lookahead') and prior and prior['handle'] == req.cache_request_handle and prior['issued']:
            tree = scheduler.tree_cache
            retries = tree.storage_prefetch_retries
            inherited = (req.cache_request_handle in tree.ongoing_prefetch or
                         (retries is not None and req.rid in retries._pending))
        req._osdi_timing_epoch = getattr(req, '_osdi_timing_epoch', 0) + 1
        req._osdi_timing_state = None
        state = self.state(req)
        if self.tp2 and self.mode == 'late' and is_retracted:
            identity = (tp_storage.request_identity(req), state['epoch'])
            tp_storage.uniform(scheduler.tree_cache, 'prefetch_timing_inherited', identity, inherited)
        state['issued'] = inherited
        try:
            queue_len_before = len(scheduler.waiting_queue)
        except BaseException:
            queue_len_before = None
        self.emit(req, 'timing_enqueue', policy=self.mode, inherited_native=inherited,
                  queue_len_before=queue_len_before, is_retracted=bool(is_retracted))
        if inherited:
            self.emit(req, 'timing_inherited_native', operation_id=self.op(scheduler.tree_cache, req))
        if self.mode == 'early':
            self.issue(scheduler, req, 'enqueue', repeat_allowed=True)

    def issue(self, scheduler, req, where, *, repeat_allowed=False):
        state = self.state(req)
        if state['issued'] and not repeat_allowed:
            raise RuntimeError('attempt issued twice by timing policy')
        repeat = state['issued']
        native_call_start_ns = time.monotonic_ns()
        scheduler._prefetch_kvcache(req)
        native_call_end_ns = time.monotonic_ns()
        state['issued'] = True
        self.emit(req, 'timing_issue', where=where, repeat_enqueue=repeat,
                  native_call_start_ns=native_call_start_ns,
                  native_call_end_ns=native_call_end_ns,
                  native_call_wall_s=(native_call_end_ns-native_call_start_ns)/1e9,
                  operation_id=self.op(scheduler.tree_cache, req))

    def candidate_waits(self, req):
        return self.state(req).get('candidate_skip') == 'budget_skip'

    def outside_room(self, tree, req):
        # At most two tracked owners: cleanup is bounded independently of queue depth.
        retries = tree.storage_prefetch_retries
        for handle, owner in tuple(self._outside.items()):
            live = (owner.cache_request_handle == handle and
                    (handle in tree.ongoing_prefetch or
                     (retries is not None and owner.rid in retries._pending) or
                     tree.prefetch_loaded_tokens_by_reqid.get(handle, 0) > 0))
            if not live:
                self._outside.pop(handle)
        return req.cache_request_handle in self._outside or len(self._outside) < 2

    def candidate(self, scheduler, req, position, adder, running_bs, chunked_active, allocatable_reqs=None, *, backfill=False):
        state = self.state(req)
        state['candidate_skip'] = None
        tree = scheduler.tree_cache
        outside = self.mode in ('late', 'late_lookahead') and position >= self.window
        if outside:
            if not backfill or chunked_active or adder.new_chunked_req is not None:
                state['candidate_skip'] = 'window_skip'
                if not state['window_skip']:
                    state['window_skip'] = True
                    self.emit(req, 'timing_window_skip', position=position, window=self.window,
                              reason='window_skip', backfill=bool(backfill), issued=state['issued'])
                return False
            fits, bill = gpu_fit(req, adder)
            if self.tp2:
                fits = tp_storage.unanimous(tree, 'prefetch_outside_gpu_fit',
                    (tp_storage.request_identity(req), state['epoch'], position), fits)
            self.emit(req, 'timing_outside_gpu_fit', position=position, window=self.window,
                      allowed=fits, backfill=bool(backfill), chunked_active=False, **bill)
            if not fits:
                state['candidate_skip'] = 'gpu_fit_skip'
                self.emit(req, 'timing_candidate_skip', position=position, reason='gpu_fit_skip', soft_wait=False)
                return False
            room = self.outside_room(tree, req)
            if self.tp2:
                room = tp_storage.unanimous(tree, 'prefetch_outside_limit',
                    (tp_storage.request_identity(req), state['epoch'], position), room)
            if not room:
                state['candidate_skip'] = 'outside_limit_skip'
                self.emit(req, 'timing_candidate_skip', position=position, reason='outside_limit_skip',
                          outside_owned=len(self._outside), soft_wait=False)
                return False
        if not state['gate']:
            state['gate'] = True
            # All diagnostic reads are separately fail-safe; they never gate admission.
            try:
                self.emit(req, 'timing_first_gate', policy=self.mode, position=position,
                          running_bs=running_bs, allocatable_reqs=allocatable_reqs,
                          already_admitted=len(adder.can_run_list),
                          chunked_active=chunked_active,
                          remaining_input_tokens=adder.rem_input_tokens,
                          remaining_chunk_tokens=adder.rem_chunk_tokens,
                          remaining_mamba_slots=adder.rem_mamba_slots,
                          operation_id=self.op(scheduler.tree_cache, req))
            except BaseException:
                pass
        if (self.mode == 'late_lookahead' and state['lookahead_armed']
                and not state['lookahead_next_gate'] and position < self.window):
            # Diagnostic only: an observational failure must not affect gate.
            try:
                if adder.budget_state() == scheduler._osdi_continue_result:
                    state['lookahead_next_gate'] = True
                    self.emit(req, 'timing_lookahead_next_gate', position=position,
                              operation_id=self.op(scheduler.tree_cache, req))
            except BaseException:
                pass
        tree = scheduler.tree_cache
        if (self.mode in ('late', 'late_lookahead') and state['issued']
                and state['noop_epochs'] is not None and position < self.window):
            current_epochs = (getattr(tree, '_osdi_tp_storage_write_epoch', 0),
                              getattr(tree, '_osdi_host_release_epoch', 0))
            rearm = current_epochs != state['noop_epochs']
            if self.tp2:
                identity = (tp_storage.request_identity(req), state['epoch'], position)
                rearm = tp_storage.unanimous(tree, 'prefetch_timing_rearm', identity, rearm)
            if rearm:
                prior_epochs = state['noop_epochs']
                state['issued'] = False
                state['noop_epochs'] = None
                self.emit(req, 'timing_noop_rearmed', position=position,
                          previous_epochs=prior_epochs, current_epochs=current_epochs)
        if self.mode in ('late', 'late_lookahead') and not state['issued']:
            # This is the native adder's current shared budget state, not a
            # request-specific prediction or reservation of future admission.
            ready = adder.budget_state() == scheduler._osdi_continue_result
            if self.tp2:
                identity = (tp_storage.request_identity(req), state['epoch'], position, running_bs, chunked_active)
                ready = tp_storage.unanimous(scheduler.tree_cache, 'prefetch_timing_budget', identity, ready)
            if not ready:
                state['candidate_skip'] = 'budget_skip'
                if not state.get('budget_skip'):
                    state['budget_skip'] = True
                    self.emit(req, 'timing_budget_skip', position=position)
                return False
            self.issue(scheduler, req, 'candidate')
            retries = tree.storage_prefetch_retries
            armed = (req.cache_request_handle in tree.ongoing_prefetch or
                     (retries is not None and req.rid in retries._pending) or
                     tree.prefetch_loaded_tokens_by_reqid.get(req.cache_request_handle, 0) > 0)
            # A common no-op decision keeps all TP ranks on the same future
            # rearm collective, even while native completion visibility differs.
            noop = not armed
            if self.tp2:
                identity = (tp_storage.request_identity(req), state['epoch'], position)
                noop = tp_storage.unanimous(tree, 'prefetch_timing_noop', identity, noop)
            state['noop_epochs'] = (getattr(tree, '_osdi_tp_storage_write_epoch', 0),
                                    getattr(tree, '_osdi_host_release_epoch', 0)) if noop else None
            if outside and not noop:
                self._outside[req.cache_request_handle] = req
            self.emit(req, 'timing_candidate_outcome', position=position, outside=outside,
                      outside_owned=len(self._outside), backfill=bool(backfill), chunked_active=bool(chunked_active),
                      gpu_need_tokens=bill['gpu_need_tokens'] if outside else None,
                      gpu_room_tokens=bill['gpu_room_tokens'] if outside else None,
                      noop=noop, noop_epochs=state['noop_epochs'],
                      operation_id=self.op(tree, req))
        return True

    def lookahead(self, scheduler, batch, free_slots):
        """After an executable batch is prepared, issue at most one near-head request.

        No extra receipt or byte reservation. Previously armed requests anywhere
        in the queue count against our conservative two-request issue limit.
        The normal late candidate path is otherwise unchanged.
        """
        if self.mode != 'late_lookahead':
            return
        queue = scheduler.waiting_queue
        if not queue or free_slots <= 0:
            return
        armed = 0
        for item in queue:
            state = getattr(item, '_osdi_timing_state', None)
            if state and state['handle'] == item.cache_request_handle and state['issued']:
                armed += 1
        if armed >= 2:
            return
        for position, req in enumerate(queue[:2]):
            state = self.state(req)
            if not state['issued']:
                # Preserve FIFO: do not bypass a no-op head in this batch.
                if state['lookahead_tried']:
                    return
                if req.beam_group is not None:
                    return
                self.emit(req, 'timing_lookahead_trigger', position=position,
                          armed_before=armed, batch_size=len(batch.reqs),
                          batch_forward_iter=batch.forward_iter,
                          batch_mode=str(batch.forward_mode), free_slots=free_slots,
                          batch_extend_tokens=batch.extend_num_tokens)
                state['lookahead_tried'] = True
                self.issue(scheduler, req, 'lookahead')
                # A speculative no-op does not consume the original late
                # opportunity: the prefix/storage state may change by gate.
                retries = scheduler.tree_cache.storage_prefetch_retries
                ongoing = req.cache_request_handle in scheduler.tree_cache.ongoing_prefetch
                retry = retries is not None and req.rid in retries._pending
                loaded_span = scheduler.tree_cache.prefetch_loaded_tokens_by_reqid.get(req.cache_request_handle, 0) > 0
                armed = ongoing or retry or loaded_span
                state['lookahead_armed'] = armed
                if not armed:
                    state['issued'] = False
                self.emit(req, 'timing_lookahead_outcome', ongoing=ongoing,
                          retry_pending=retry, loaded_span_present=loaded_span,
                          deferred_to_gate=not armed)
                return

    def progress(self, scheduler, req, done, op_before=None):
        state = self.state(req)
        field = 'ready' if done else 'pending'
        if not state[field]:
            state[field] = True
            self.emit(req, 'timing_first_progress_clear' if done else 'timing_first_pending',
                      operation_id_before=op_before,
                      operation_id_after=self.op(scheduler.tree_cache, req))
