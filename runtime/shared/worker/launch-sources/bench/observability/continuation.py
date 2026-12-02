"""Native continuation controls for the fixed deep-Host service fixture."""
from functools import wraps
import os

from async_admission import LONG, SHORT_PREFIX, require
from rev15_observability import trace

MODE = os.environ["OSDI_PREFILL_PLAN"]
PREFIX = 123648
FULL_PREFILL = 1536
GPU_MS = 1328
WINDOW_MS = 680
DECODE_TURNS = 2
COMMON_PREFIX = 123392


def install_lookup(req_type):
    original = req_type._compute_max_prefix_len
    require(not getattr(original, "_osdi_common_endpoint", False), "lookup cap already installed")

    @wraps(original)
    def cap(req, input_len):
        limit = original(req, input_len)
        if req.rid == LONG and not req.output_ids:
            return min(limit, COMMON_PREFIX)
        return limit

    cap._osdi_common_endpoint = True
    req_type._compute_max_prefix_len = cap


def cap_first(scheduler, req, adder, running):
    if req.rid != LONG:
        return
    prefix = len(req.prefix_indices) + req.host_hit_length
    remaining = len(req.full_untruncated_fill_ids) - prefix
    foreground = [r for r in running.reqs if not r.finished()]
    want_split = MODE in ("budget", "fixed") and (
        MODE == "fixed" or any(r.rid.startswith(SHORT_PREFIX) for r in foreground)
    )
    if not want_split or req.host_hit_length <= 0:
        return
    require(prefix == PREFIX and remaining == FULL_PREFILL, "Host endpoint geometry changed")
    require(len(scheduler.waiting_queue) == 1 and not adder.can_run_list,
            "experiment cap would affect another prefill")
    if MODE == "fixed":
        cap = 768
    else:
        cap = int(WINDOW_MS * FULL_PREFILL / GPU_MS) // scheduler.page_size * scheduler.page_size
    require(cap == 768 and adder.rem_chunk_tokens >= FULL_PREFILL, "invalid native prefill cap")
    req._osdi_continuation_capped = adder.rem_chunk_tokens
    adder.rem_chunk_tokens = cap


def arm_decode_turns(scheduler, batch, running):
    if batch is None or scheduler.chunked_req is None or len(batch.reqs) != 1:
        return
    req = scheduler.chunked_req
    if req.rid != LONG or batch.reqs[0] is not req:
        return
    require(batch.forward_mode.is_extend() and batch.extend_num_tokens == 768,
            "continuation limiter did not produce a native 768-token segment")
    require(not scheduler._prefill_decode_interval_remaining, "native cadence already armed")
    steps = DECODE_TURNS if any(r.rid.startswith(SHORT_PREFIX) and not r.finished()
                               for r in running.reqs) else 0
    scheduler._prefill_decode_interval_remaining = steps
    trace("osdi_continuation_interval", rid=req.rid, forward_next=scheduler.forward_ct + 1,
          decode_turns=steps, selected_first_chunk=batch.extend_num_tokens,
          original_chunk_budget=req._osdi_continuation_capped,
          predicted_prefill_ms=GPU_MS, window_ms=WINDOW_MS, policy=MODE)
