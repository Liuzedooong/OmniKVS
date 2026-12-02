"""Narrow fixture-only dispatch gate for one already prepared native batch."""
from dataclasses import dataclass
import json
import os
import time

from rev15_observability import trace

LONG = "rev18-target-2394297b9c53af749e727fb6fdf65f8d"
SHORT_PREFIX = "rev18-target-9e9fd7fd"
MODE = os.environ["OSDI_ASYNC_ADMISSION"]
_TP2 = False
# Frozen from the prior same-endpoint service pair, before running either arm.
PRIOR_PREFILL_MS = 1330
PRIOR_DECODE_INTERVAL_MS = 16.3


def require(condition, message):
    if not condition:
        raise RuntimeError("async admission fixture: " + message)


def start(scheduler_file, tp, pp, mixed):

    import sys
    sys.path.insert(0, '/work/analysis/osdi-hq-crc-20261123/runtime')
    import osdi_hq_crc
    osdi_hq_crc.install()
    from rev15_observability import trace as trace_crc_ready
    trace_crc_ready("osdi_hq_crc_worker_ready", source_sha256={'osdi_hq_crc.py': '698e5a6590f4de7aa06954179edc059c1d01986f230b57c5440b0718e627323e', 'libhq_restore_crc.so': '410ff1035e6a3fa401ee527c3897f37be00d6bfe7002169dd656ea39075fd0f2', 'crc-libraries.json': '0f319afab153147628e472673c675083483dcd4ace237040dee6f8ad94928679', 'libdeflate.so.0': 'dce39e00c986632f7d83199f2e5f2b89d7e11c8f311c6e9f204595f899785fa6'})
    require(MODE in ("eager", "yield_one"), "unknown policy")
    global _TP2
    _TP2 = tp > 1
    require(pp == 1 and tp in (1, 2, 8) and not mixed, "requires supported tensor topology and unmixed batches")
    if _TP2:
        declared = json.loads(os.environ["OSDI_WEKA_RIDS"])
        require(isinstance(declared, list) and MODE == "eager" and LONG not in declared,
                "single-rank timing fixture cannot enter the TP2 service")
    trace("osdi_async_admission_start", policy=MODE, scheduler_file=scheduler_file,
          tp=tp, pp=pp, mixed=mixed, gpu_timing=os.environ.get("GPU_TIMING"), prefill_plan=os.environ["OSDI_PREFILL_PLAN"])


@dataclass
class Pending:
    batch: object
    short_rid: str
    staged_ns: int
    ready: bool = False
    decode_due: bool = False
    chunked_req: object = None


def pending(scheduler):
    return getattr(scheduler, "_osdi_async_admission_pending", None)


def emit(scheduler, state, action, **fields):
    trace("osdi_async_admission", action=action, policy=MODE,
          rid=LONG, short_rid=state.short_rid, monotonic_ns=time.monotonic_ns(),
          forward_ct=scheduler.forward_ct, consumer_index=state.batch.hicache_consumer_index,
          **fields)


def gate(scheduler, new_batch, running_batch):
    if _TP2:
        require(new_batch is None or all(r.rid != LONG for r in new_batch.reqs),
                "single-rank timing fixture cannot run on TP2")
        return new_batch
    state = pending(scheduler)
    if state is None:
        if getattr(scheduler, "_osdi_first_restored_batch_dispatched", False) or new_batch is None or not any(r.rid == LONG for r in new_batch.reqs):
            return new_batch
        require(len(new_batch.reqs) == 1 and new_batch.hicache_consumer_index >= 0
                and new_batch.extend_num_tokens in (768, 1536, 1792) and not new_batch.decoding_reqs
                and (scheduler.chunked_req is None) == (new_batch.extend_num_tokens != 768),
                "lost native restore or continuation shape")
        require(len(running_batch.reqs) == 1 and not scheduler.waiting_queue,
                "expected exactly one foreground decoder and no competing prefill")
        short = running_batch.reqs[0]
        require(short.rid.startswith(SHORT_PREFIX) and not short.finished(),
                "foreground request unavailable")
        state = Pending(new_batch, short.rid, time.monotonic_ns(), chunked_req=scheduler.chunked_req)
        # The native scheduler may only stash a chunk after the chunk was dispatched.
        scheduler.chunked_req = None
        scheduler._osdi_async_admission_pending = state
        emit(scheduler, state, "staged", extend_tokens=new_batch.extend_num_tokens,
             prefill_budgets=new_batch._osdi_async_prefill_budgets)
    else:
        require(new_batch is None and not scheduler.waiting_queue, "unexpected new waiting work")
    require(time.monotonic_ns() - state.staged_ns < 5_000_000_000, "native readiness deadline")

    short = next((r for r in running_batch.reqs if r.rid == state.short_rid
                  and not r.finished()), None)
    if not state.ready:
        if not scheduler.tree_cache.is_load_back_event_done(state.batch.hicache_consumer_index):
            require(short is not None, "no decoder while restore is in flight")
            return None
        state.ready = True
        can_yield = short is not None and PRIOR_PREFILL_MS > PRIOR_DECODE_INTERVAL_MS
        emit(scheduler, state, "ready", short_output_tokens=len(short.output_ids) if short else None,
             estimated_prefill_ms=PRIOR_PREFILL_MS, estimated_decode_ms=PRIOR_DECODE_INTERVAL_MS,
             can_yield=can_yield)
        if MODE == "yield_one" and can_yield:
            state.decode_due = True
            emit(scheduler, state, "yield_decode")
            return None
    require(not state.decode_due, "deferred batch did not allow native decode")
    emit(scheduler, state, "dispatch")
    require(scheduler.chunked_req is None, "unrelated chunk created while restore was pending")
    scheduler.chunked_req = state.chunked_req
    scheduler._osdi_async_admission_pending = None
    scheduler._osdi_first_restored_batch_dispatched = True
    return state.batch


def observe_batch(scheduler, batch):
    state = pending(scheduler)
    if state is None or not state.decode_due:
        return
    require(batch.forward_mode.is_decode()
            and [r.rid for r in batch.reqs] == [state.short_rid], "yield did not dispatch the short decode")
    state.decode_due = False
    emit(scheduler, state, "decode_dispatched", decode_forward_iter=batch.forward_iter)
