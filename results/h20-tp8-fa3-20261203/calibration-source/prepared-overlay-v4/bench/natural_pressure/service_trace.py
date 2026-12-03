"""Read-only timing of natural allocation, real codec work and prefill."""
from collections import deque
from functools import wraps
from itertools import count
from os import environ
from threading import Lock, local
import time

import torch

from rev15_observability import trace as _trace


def trace(event, **fields):
    from full_tp import trace_fields
    fields.update(trace_fields())
    return _trace(event, **fields)

_TP8_REPLAY = environ.get('OSDI_TP8_REPLAY_PREFILL_ONLY') == '1'
_TP8_NUMERICS = environ.get('OSDI_TP8_SHARED_NUMERICS') == '1'
_anchor = None
_anchor_ns = None
_pending = deque()
_lock = Lock()
_last_poll_ns = 0
_call_ids = count()
_context = local()


def prepare(device):
    global _anchor, _anchor_ns
    if _anchor is not None:
        raise RuntimeError("duplicate natural pressure CUDA clock")
    # Calibrate on an empty stream once at server startup. Runtime observation
    # uses query and does not wait on foreground or background work.
    stream = torch.cuda.Stream(device=device)
    warmup = torch.cuda.Event(enable_timing=True)
    warmup.record(stream)
    warmup.synchronize()
    samples = []
    for _ in range(8):
        event = torch.cuda.Event(enable_timing=True)
        start = time.monotonic_ns()
        event.record(stream)
        event.synchronize()
        done = time.monotonic_ns()
        samples.append((done - start, (done + start) // 2, event))
    bracket, _anchor_ns, _anchor = min(samples, key=lambda x: x[0])
    trace("hq_cuda_clock", anchor_ns=_anchor_ns, calibration_bracket_ns=bracket,
          scope="startup event; absolute host alignment is approximate")


def begin(stream=None):
    # Explicit streams belong to sampled codec diagnostics. The prefill
    # receipt records on the worker's current stream.
    if _TP8_REPLAY and stream is not None:
        return None
    event = torch.cuda.Event(enable_timing=True)
    event.record(stream)
    return event


def end(start, kind, *, stream=None, **fields):
    if start is None:
        return
    done = begin(stream)
    with _lock:
        _pending.append((start, done, kind, fields))


def reap():
    global _last_poll_ns
    now = time.monotonic_ns()
    if _anchor is None or now - _last_poll_ns < 10_000_000:
        return
    _last_poll_ns = now
    reaping=stamp()
    with _lock:
        batch = [_pending.popleft() for _ in range(min(len(_pending), 64))]
    waiting = []
    for start, end, kind, fields in batch:
        if not end.query():
            waiting.append((start, end, kind, fields))
            continue
        start_ms = _anchor.elapsed_time(start)
        end_ms = _anchor.elapsed_time(end)
        trace("hq_cuda_interval", operation=kind, start_ms=start_ms, end_ms=end_ms,
              start_ns=_anchor_ns + round(start_ms * 1e6),
              end_ns=_anchor_ns + round(end_ms * 1e6), **fields)
    if waiting:
        with _lock:
            _pending.extendleft(reversed(waiting))
    if batch: record('scheduler_service_trace_reap',reaping)


def install(*, native_clock=False):
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.mem_cache import allocation
    from sglang.srt.mem_cache import unified_radix_cache as cache

    if native_clock:
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import HybridCacheController

        initialize = HybridCacheController.__init__

        @wraps(initialize)
        def init(controller, *args, **kwargs):
            initialize(controller, *args, **kwargs)
            with torch.cuda.device(controller.device):
                prepare(controller.device)

        HybridCacheController.__init__ = init

    old_forward = TpModelWorker.forward_batch_generation
    old_next = Scheduler.get_next_batch_to_run
    old_enqueue = Scheduler._add_request_to_queue
    old_action = cache.UnifiedRadixCache._apply_cache_action
    old_evict = cache.UnifiedRadixCache.evict_for_alloc
    tree_cls = cache.UnifiedRadixCache
    old_victim = tree_cls._evict_device_next_node
    old_leaf = tree_cls._evict_device_leaf
    old_demote = tree_cls._demote
    old_alloc = allocation.alloc_paged_token_slots_extend

    strict_decode_observed = set()

    def strict_native_types(runner, backend):
        dense = type(backend.full_attn_backend).__name__
        linear = type(backend.linear_attn_backend).__name__
        if (dense != "TritonAttnBackend" or linear != "GDNAttnBackend"
                or runner.prefill_attention_backend_str != "triton"
                or runner.decode_attention_backend_str != "triton"):
            raise RuntimeError("strict Triton worker selected an unqualified live attention backend")
        return dict(dense=dense, linear=linear)

    @wraps(old_forward)
    def forward(worker, batch, *args, **kwargs):
        count = getattr(batch, "extend_num_tokens", 0)
        extend = bool(count and batch.forward_mode.is_extend())
        if _TP8_REPLAY and (_anchor is None or not extend):
            return old_forward(worker, batch, *args, **kwargs)
        rids = tuple(req.rid for req in batch.reqs)
        decode = _anchor is not None and batch.forward_mode.is_decode() and bool(rids)
        runner = worker.model_runner
        live = (strict_native_types(runner, runner.attn_backend)
                if _anchor is not None and (extend or decode) and rids else {})
        probe = False
        if _TP8_NUMERICS and decode and len(rids) >= 2:
            from osdi_tp8_live import wants_shared_witness, mark_peer_frame
            probe = wants_shared_witness()
            if probe:
                mark_peer_frame(batch.forward_iter, rids)
        mixed_sample = decode and rids not in strict_decode_observed
        if mixed_sample:
            strict_decode_observed.add(rids)
        if _anchor is None or not (extend or mixed_sample or probe):
            return old_forward(worker, batch, *args, **kwargs)
        issued = time.monotonic_ns()
        event = begin()
        if mixed_sample:
            from native_decode_page import graph_replayed, observe_rebuilds
            import resident
            active = {owner["id"] for owner in resident.ACTIVE.values()}
            with observe_rebuilds(not active.intersection(rids)) as page_rebuilds:
                result = old_forward(worker, batch, *args, **kwargs)
        else:
            result = old_forward(worker, batch, *args, **kwargs)
        if extend:
            end(event, "prefill", launch_ns=issued, forward_iter=batch.forward_iter,
                extend_tokens=count, rids=list(rids), extend_lens=list(batch.extend_lens or ()),
                decoding_rids=[req.rid for req in batch.decoding_reqs or ()],
                used_graph=result.can_run_cuda_graph, **live)
        else:
            if not mixed_sample:
                from osdi_tp8_live import is_shared_witness
                if not is_shared_witness(batch.forward_iter):
                    return result
            graph = runner.decode_cuda_graph_runner
            key = getattr(graph, "_replay_graph_key", None)
            if result.can_run_cuda_graph and key is not None:
                strict_native_types(runner, graph._replay_attn_backend())
            if mixed_sample:
                graph_replayed(page_rebuilds, rids=rids, forward_iter=batch.forward_iter,
                               used_graph=result.can_run_cuda_graph, graph_bs=key.size if key is not None else None,
                               graph_engine=type(graph.backend).__name__ if key is not None else None, launch_ns=issued)
            end(event, "strict_triton_decode", launch_ns=issued, forward_iter=batch.forward_iter, rids=list(rids),
                used_graph=result.can_run_cuda_graph, graph_bs=key.size if key is not None else None,
                graph_engine=type(graph.backend).__name__ if key is not None else None,
                output_done=[len(req.output_ids) for req in batch.reqs], **live)
        return result

    @wraps(old_next)
    def next_batch(scheduler, *args, **kwargs):
        reap()
        return old_next(scheduler, *args, **kwargs)

    @wraps(old_enqueue)
    def enqueue(scheduler, req, *args, **kwargs):
        prior = req.time_stats.wait_queue_entry_time
        result = old_enqueue(scheduler, req, *args, **kwargs)
        entry = req.time_stats.wait_queue_entry_time
        if entry > prior:
            trace("hq_enqueue", rid=req.rid, monotonic_ns=round(entry * 1e9),
                  queue_depth=len(scheduler.waiting_queue))
        return result

    @wraps(old_action)
    def action(tree, item, *args, **kwargs):
        if not isinstance(item, cache.FreeComponentDeviceSlot):
            return old_action(tree, item, *args, **kwargs)
        ct = item.component_type
        before = tree._component_available_size(ct)
        start = time.monotonic_ns()
        result = old_action(tree, item, *args, **kwargs)
        end_ns = time.monotonic_ns()
        after = tree._component_available_size(ct)
        fields = dict(component=ct.name.lower(), before=before, after=after,
                      returned=max(0, after - before), start_ns=start, end_ns=end_ns,
                      eviction_call=getattr(_context, "eviction", None),
                      allocation_call=getattr(_context, "allocation", None))
        victim_frees = getattr(_context, "victim_frees", None)
        if victim_frees is None:
            trace("hq_allocator_free", **fields)
        else:
            victim_frees.append(fields)
        return result

    @wraps(old_victim)
    def victim(tree, component, tracker, *args, **kwargs):
        prior = getattr(_context, "victim_frees", None)
        own = []
        _context.victim_frees = own
        node = None
        try:
            result = old_victim(tree, component, tracker, *args, **kwargs)
            node = result[0]
            return result
        finally:
            _context.victim_frees = prior
            for fields in own:
                trace("hq_allocator_free", victim_node=int(node) if node is not None else None,
                      victim_component=component.name.lower(), **fields)

    def leaf_operation(method):
        @wraps(method)
        def run(tree, node_id, *args, **kwargs):
            node = int(node_id)
            pending = any(node in (int(item.node_id), *map(int, item.publish_node_ids))
                          for item in tree.ongoing_write_through.values())
            registered = tree.tree_core.is_backuped(node_id)
            prior = getattr(_context, "victim_frees", None)
            own = []
            _context.victim_frees = own
            try:
                return method(tree, node_id, *args, **kwargs)
            finally:
                _context.victim_frees = prior
                for fields in own:
                    trace("hq_allocator_free", victim_node=node,
                          victim_method=method.__name__, pending_before=pending,
                          host_registered_before=registered, **fields)
        return run

    @wraps(old_evict)
    def evict(tree, params, *args, **kwargs):
        allocator = tree.token_to_kv_pool_allocator
        before = allocator.available_size()
        start = time.monotonic_ns()
        call = next(_call_ids)
        prior = getattr(_context, "eviction", None)
        _context.eviction = call
        try:
            result = old_evict(tree, params, *args, **kwargs)
        finally:
            _context.eviction = prior
        done = time.monotonic_ns()
        trace("hq_native_evict_for_alloc", kv_shortfall=params.num_tokens,
              mamba_shortfall=params.mamba_num, kv_avail_before=before,
              kv_avail_after=allocator.available_size(), kv_evicted=result.num_tokens_evicted,
              mamba_evicted=result.mamba_num_evicted, start_ns=start, end_ns=done,
              eviction_call=call, allocation_call=getattr(_context, "allocation", None))
        return result

    @wraps(old_alloc)
    def alloc(tree_cache, prefix_lens, prefix_lens_cpu, seq_lens, seq_lens_cpu,
              last_loc, extend_num_tokens, req_pool_indices=None, batch=None):
        allocator = tree_cache.token_to_kv_pool_allocator
        before = allocator.available_size()
        start = time.monotonic_ns()
        call = next(_call_ids)
        prior = getattr(_context, "allocation", None)
        _context.allocation = call
        try:
            result = old_alloc(tree_cache, prefix_lens, prefix_lens_cpu, seq_lens, seq_lens_cpu,
                               last_loc, extend_num_tokens, req_pool_indices, batch)
        finally:
            _context.allocation = prior
        done = time.monotonic_ns()
        trace("hq_native_extend_alloc", extend_tokens=extend_num_tokens,
              kv_avail_before=before, kv_avail_after=allocator.available_size(),
              start_ns=start, end_ns=done, allocation_call=call,
              rids=[r.rid for r in batch.reqs] if batch else [])
        return result

    TpModelWorker.forward_batch_generation = forward
    Scheduler.get_next_batch_to_run = next_batch
    import tp8_price_probe
    tp8_price_probe.install(TpModelWorker, Scheduler)
    if _TP8_REPLAY:
        return
    Scheduler._add_request_to_queue = enqueue
    cache.UnifiedRadixCache._apply_cache_action = action
    cache.UnifiedRadixCache.evict_for_alloc = evict
    tree_cls._evict_device_next_node = victim
    tree_cls._evict_device_leaf = leaf_operation(old_leaf)
    tree_cls._demote = leaf_operation(old_demote)
    allocation.alloc_paged_token_slots_extend = alloc

from round3_profile import stamp, record
