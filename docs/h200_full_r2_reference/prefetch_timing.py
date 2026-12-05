"""FCFS cache prefetch-timing experiment; scheduler-thread only.

The two-entry window delays the complete native query, without retaining any
additional host receipt. The request object owns attempt-local bookkeeping.
"""
import json
import logging
import os
import time
import tp2_storage as tp_storage

LOG = logging.getLogger(__name__)


def _trace(event, **fields):
    try:
        path = os.environ.get('OSDI_PREFETCH_TIMING_TRACE')
        if not path:
            return
        row = {'event': event, 'wall_ns': time.time_ns(),
               'monotonic_ns': time.monotonic_ns(), 'pid': os.getpid(), **fields}
        payload = (json.dumps(row, allow_nan=False, sort_keys=True) + '\n').encode()
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            if os.write(fd, payload) != len(payload):
                raise OSError('short timing trace write')
        finally:
            os.close(fd)
    except BaseException:
        try:
            LOG.exception('prefetch timing observation failed')
        except BaseException:
            pass


class Timing:
    def __init__(self, mode, *, policy, priority, tp, pp, disagg, storage,
                 buffer_pipeline, hold_mode, pool_mode):
        if mode not in ('early', 'late', 'late_lookahead'):
            raise ValueError('unknown prefetch timing policy')
        self.tp2 = tp == 2 and tp_storage.active()
        if self.tp2 and mode not in ('early', 'late'):
            raise RuntimeError('unsupported TP2 prefetch timing policy')
        if (policy != 'fcfs' or priority or not (tp == 1 or self.tp2) or pp != 1 or
                disagg != 'null' or not storage or buffer_pipeline is not None or
                (hold_mode != 'off' and not (self.tp2 and mode in ('early', 'late') and hold_mode == 'on')) or pool_mode != 'on'):
            raise RuntimeError('unsupported prefetch timing experiment configuration')
        self.mode = mode
        _trace('timing_startup', policy=mode, window=2, scheduler_pid=os.getpid())

    @staticmethod
    def state(req):
        handle = req.cache_request_handle
        state = getattr(req, '_osdi_timing_state', None)
        if state is None or state['handle'] != handle:
            state = {'handle': handle, 'epoch': getattr(req, '_osdi_timing_epoch', 0), 'issued': False, 'gate': False,
                     'window_skip': False, 'pending': False, 'ready': False, 'lookahead_tried': False, 'lookahead_armed': False, 'lookahead_next_gate': False}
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

    def candidate(self, scheduler, req, position, adder, running_bs, chunked_active, allocatable_reqs=None, *, backfill=False):
        state = self.state(req)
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
                and not state['lookahead_next_gate'] and position < 2):
            # Diagnostic only: an observational failure must not affect gate.
            try:
                if adder.budget_state() == scheduler._osdi_continue_result:
                    state['lookahead_next_gate'] = True
                    self.emit(req, 'timing_lookahead_next_gate', position=position,
                              operation_id=self.op(scheduler.tree_cache, req))
            except BaseException:
                pass
        if self.mode in ('late', 'late_lookahead') and state['issued'] and state.get('noop_epochs') is not None and position < 2:
            _tree = scheduler.tree_cache
            _cur_ep = (getattr(_tree, '_osdi_tp_storage_write_epoch', 0), getattr(_tree, '_osdi_host_release_epoch', 0))
            _rearm = (_cur_ep != state['noop_epochs'])
            if self.tp2:
                _rearm = tp_storage.unanimous(_tree, 'prefetch_timing_rearm', (tp_storage.request_identity(req), state['epoch'], position), _rearm)
            if _rearm:
                state['issued'] = False
                state['noop_epochs'] = None
        if self.mode in ('late', 'late_lookahead') and not state['issued']:
            if position >= 2:
                if not state['window_skip']:
                    state['window_skip'] = True
                    self.emit(req, 'timing_window_skip', position=position, reason='not_issued')
                return False
            # This is the native adder's current shared budget state, not a
            # request-specific prediction or reservation of future admission.
            ready = adder.budget_state() == scheduler._osdi_continue_result
            if self.tp2:
                identity = (tp_storage.request_identity(req), state['epoch'], position, running_bs, chunked_active)
                ready = tp_storage.unanimous(scheduler.tree_cache, 'prefetch_timing_budget', identity, ready)
            if not ready:
                if not state.get('budget_skip'):
                    state['budget_skip'] = True
                    self.emit(req, 'timing_budget_skip', position=position)
                return False
            self.issue(scheduler, req, 'candidate')
            _tree = scheduler.tree_cache
            _retries = _tree.storage_prefetch_retries
            _armed = (req.cache_request_handle in _tree.ongoing_prefetch or (_retries is not None and req.rid in _retries._pending) or _tree.prefetch_loaded_tokens_by_reqid.get(req.cache_request_handle, 0) > 0)
            state['noop_epochs'] = None if _armed else (getattr(_tree, '_osdi_tp_storage_write_epoch', 0), getattr(_tree, '_osdi_host_release_epoch', 0))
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
