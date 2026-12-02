"""Read-only admission and phase observations for the single-owner Triton worker."""
from collections import Counter
import time


SCHEMA = 1
SOURCE_REFRESH_NS = 250_000_000


def native_pages(adder, full, charged):
    return dict(full_demand_tokens=full, packed_demand_tokens=charged,
                total_budget_tokens=adder.memory_budget.remaining_total,
                current_budget_tokens=adder.memory_budget.remaining_current,
                free_native_tokens=int(adder.token_to_kv_pool_allocator.available_size()),
                evictable_native_tokens=int(adder.tree_cache.full_evictable_size()))


def slab_fit(free, requested, normal, capacity):
    """Mirror SharedSlabLease's aligned best-fit rule without changing the pool."""
    fitting = [(length, offset) for offset, length in enumerate(free) if length >= requested]
    largest = max(free, default=0)
    after = 0
    if fitting:
        _, index = min(fitting)
        after = max((length - (requested if i == index else 0)
                     for i, length in enumerate(free)), default=0)
    total = sum(free)
    if requested + normal > capacity:
        reason = "static_capacity"
    elif requested + normal > total:
        reason = "free_bytes"
    elif largest < requested:
        reason = "primary_contiguity"
    elif after < normal:
        reason = "reserved_frame_contiguity"
    else:
        reason = "fit"
    return dict(reason=reason, capacity_bytes=capacity, requested_bytes=requested,
                normal_frame_bytes=normal, free_bytes=total, largest_free_bytes=largest,
                largest_after_primary_bytes=after)


def slab_snapshot(backup, requested, normal):
    pool = backup.gpu_temp
    with pool._lock:
        free = [end - start for start, end in pool._free]
    return slab_fit(free, requested, normal, pool.capacity)


class WaitingQueue:
    """Read the post-batch scheduler queue while real work is running."""

    def __init__(self):
        self.sample_ns = 0
        self.previous = (), ()

    def sample(self, write, queue, active):
        now = time.monotonic_ns()
        if now - self.sample_ns < SOURCE_REFRESH_NS:
            return
        self.sample_ns = now
        entries = tuple((req.rid, getattr(req.cache_request_handle, "attempt_id", None)) for req in queue)
        current = entries, tuple(active)
        if current != self.previous:
            write("missing_suffix_waiting_queue", schema=SCHEMA, monotonic_ns=now,
                  requests=[dict(rid=rid, attempt_id=attempt) for rid, attempt in entries],
                  active_private_rids=list(active),
                  scope="post-batch queue order; no prefix match or admission was performed")
            self.previous = current


class OwnerWindow:
    """One live P primary. Accumulate per-request and per-reason samples on CPU."""

    def __init__(self):
        self.waiters = {}
        self.promotion = {}
        self.source_cache = {}
        self.batches = Counter()
        self.max_waiting = 0

    def decode_batch(self, waiting):
        self.batches["observed_decode"] += 1
        if waiting:
            self.batches["with_waiting_requests"] += 1
            self.max_waiting = max(self.max_waiting, waiting)

    def busy(self, adder, req, total, args, verdict, choose, sizing):
        now = time.monotonic_ns()
        handle = req.cache_request_handle
        key = (req.rid, handle.attempt_id if handle is not None else None)
        row = self.waiters.setdefault(key, dict(rid=key[0], attempt_id=key[1],
                                                first_ns=now, last_ns=now, reasons={}))
        row["last_ns"] = now
        head, missing = len(req.prefix_indices), int(req.host_hit_length)
        full = len(req.full_untruncated_fill_ids)
        reason, fields = "no_private_source", {}
        if head and missing:
            signature = (req.last_node, req.best_match_node, head, missing, full)
            seen = self.source_cache.get(key)
            if seen is None or signature != seen[0] or now - seen[1] >= SOURCE_REFRESH_NS:
                chosen = choose(adder.tree_cache, req)
                source = None if chosen is None else (chosen[0].shape, sizing(adder.tree_cache, chosen))
                seen = self.source_cache[key] = (signature, now, source)
            source = seen[2]
            if source is not None:
                shape, estimate = source
                charged = shape.packed_budget(total)
                result = adder._select_prefill_admission(req, total_tokens=charged, **args)
                fields = dict(head_tokens=shape.head, missing_tokens=shape.missing,
                              tail_tokens=shape.tail, full_demand_tokens=total,
                              packed_demand_tokens=charged, source_sample_ns=seen[1])
                if isinstance(result, verdict):
                    reason = "packed_native_" + result.name.lower()
                else:
                    reason = "owner_busy_supported_shape_and_budget"
                prior = row["reasons"].get(reason)
                if prior is None or now - prior["sample_ns"] >= SOURCE_REFRESH_NS:
                    fields["native"] = native_pages(adder, total, charged)
                    if estimate is not None:
                        fields["slab"] = estimate()
        self._count(row["reasons"], reason, now, fields)

    @staticmethod
    def _count(reasons, reason, now, fields):
        previous = reasons.get(reason)
        if previous is None:
            reasons[reason] = dict(count=1, first_ns=now, last_ns=now, sample_ns=now,
                                   first=fields, latest=fields)
        else:
            previous["count"] += 1
            previous["last_ns"] = now
            if fields and now - previous["sample_ns"] >= SOURCE_REFRESH_NS:
                previous["sample_ns"] = now
                previous["latest"] = fields

    def conversion(self, req, reason, **fields):
        # len(output_ids) and max_new_tokens are scheduler-side metadata.
        generated = len(req.output_ids)
        self._count(self.promotion, reason, time.monotonic_ns(),
                    dict(generated_tokens=generated,
                         remaining_output_budget=max(0, req.sampling_params.max_new_tokens - generated),
                         **fields))

    def close(self, write, rid, lease_id, begin_ns):
        now = time.monotonic_ns()
        totals = Counter()
        for row in self.waiters.values():
            totals.update({reason: sample["count"] for reason, sample in row["reasons"].items()})
        write("missing_suffix_concurrency_window", schema=SCHEMA, rid=rid, lease_id=lease_id,
              owner_begin_ns=begin_ns, owner_end_ns=now,
              competing_attempts=list(self.waiters.values()), busy_probe_counts=dict(totals),
              decode_batch_counts=dict(self.batches), peak_waiting_requests=self.max_waiting,
              promotion_checks=self.promotion,
              shadow_scope="fixed device head; no restore ticket, delayer, frontier pin change or allocation")


def packed_probe(write, req, reason, **fields):
    """Bound output from failed first-owner probes while retaining retry totals."""
    handle = req.cache_request_handle
    key = (handle.attempt_id if handle is not None else None, reason)
    previous, started, count = getattr(req, "_osdi_triton_packed_probe", (None, 0, 0))
    now = time.monotonic_ns()
    if key != previous:
        started, count = now, 0
    count += 1
    req._osdi_triton_packed_probe = (key, started, count)
    if count == 1 or (count & (count - 1)) == 0:
        write("missing_suffix_packed_probe", schema=SCHEMA, rid=req.rid, attempt_id=key[0],
              reason=reason, count=count, first_ns=started, monotonic_ns=now, **fields)
