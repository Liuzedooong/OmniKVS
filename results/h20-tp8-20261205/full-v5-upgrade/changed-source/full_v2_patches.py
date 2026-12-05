"""Full-only materialization edits after the frozen FA3/reference transforms."""
import ast


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Full-v2 source anchor mismatch: " + repr(old[:100]))
    return source.replace(old, new)


def function(source, name, replacement):
    matches = [node for node in ast.parse(source).body
               if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(matches) != 1:
        raise ValueError("Full-v2 function anchor mismatch: " + name)
    node = matches[0]
    lines = source.splitlines(keepends=True)
    lines[node.lineno-1:node.end_lineno] = [replacement.rstrip() + "\n"]
    return "".join(lines)


def patch_ceiling(source):
    source = function(source, "slab_rolling_max_tokens", '''def slab_rolling_max_tokens():
    """Physical Q4 frame bound; the actual allocator still proves scratch fit."""
    from missing_suffix.geometry import FRAME_BYTES, GG_SLAB_BYTES, PAGE
    from full_v2_runtime import physical_slab_cap
    return physical_slab_cap(GG_SLAB_BYTES, FRAME_BYTES, PAGE)
''')
    source = function(source, "allow_rolling_shape", '''def allow_rolling_shape(adder, req, shape, emit):
    """Use only the online output allowance and the actually loaded prices."""
    import full_tp
    from full_v2_runtime import rolling_fit
    cap = slab_rolling_max_tokens()
    running_bs = sum(not r.finished() for r in adder.running_batch.reqs)
    full_tp.agreed("full_v4_rolling_running_bs", full_tp.request(req), running_bs)
    allowed, detail = rolling_fit(req, shape, cap, WAIT_PRICES, running_bs=running_bs)
    if full_tp.unanimous("ceiling_slab_rolling_fit", full_tp.request(req), allowed):
        stamp = (req.cache_request_handle, shape.head, shape.missing,
                 detail["remaining_output_tokens"], running_bs)
        if getattr(req, "_full_v2_rolling_fit_receipt", None) != stamp:
            req._full_v2_rolling_fit_receipt = stamp
            emit("full_v2_rolling_shape_eligible", rid=req.rid,
                 head_tokens=shape.head, missing_tokens=shape.missing,
                 cap_tokens=cap, **detail)
        return True
    reason = detail.pop("reason")
    reject_once(req, "full_v2_" + reason, emit, head_tokens=shape.head,
                missing_tokens=shape.missing, cap_tokens=cap, **detail)
    return False
''')
    # The old measured-cadence extension could extend HOLD to 90 s. The new
    # user-requested 12 s bound applies to that same live forecast as well.
    return replace(source, "    maximum_ns = opened + 90_000_000_000\n",
                   "    maximum_ns = deadline_ns\n")


def patch_price_receipt(source):
    return function(source, "live_receipt", '''def live_receipt():
    import ceiling_guard
    import rolling_capacity_cost as cost
    from missing_suffix.geometry import FRAME_BYTES, GG_SLAB_BYTES, PAGE
    prices = cost._prices
    path = Path(cost._path) if cost._path else None
    raw = path.read_bytes() if path is not None else None
    if raw is not None and json.loads(raw) != prices:
        raise ValueError("loaded wait price object differs from its current file")
    cap = ceiling_guard.slab_rolling_max_tokens()
    return dict(source_path=str(path) if path else None,
                sha256=sha256(raw).hexdigest() if raw is not None else None,
                loaded=prices is not None, coefficients=prices,
                rolling_policy="full_v4_graph_aware_online_remaining_cost",
                rolling_cap_tokens=cap, hard_cap_tokens=None,
                extra_step_ratio_limit=None, extra_step_ratio_at_cap=None,
                slab_bytes=GG_SLAB_BYTES, resident_fraction_numerator=7,
                resident_fraction_denominator=10, q4_frame_bytes=FRAME_BYTES,
                page_tokens=PAGE,
                max_remaining_output_tokens=int(os.environ["OSDI_ROLLING_MAX_OUTPUT_TOKENS"]),
                max_extra_s=float(os.environ["OSDI_ROLLING_MAX_EXTRA_S"]),
                graph_batches=[int(x) for x in os.environ.get("OSDI_NATIVE_DECODE_PAGE_BATCHES", "1,2").split(",") if x.strip()],
                eager_fixed_s=float(os.environ["OSDI_ROLLING_EAGER_FIXED_S"]),
                max_eager_wall_s=float(os.environ["OSDI_ROLLING_MAX_EAGER_WALL_S"]),
                max_batch_extra_s=float(os.environ["OSDI_ROLLING_MAX_BATCH_EXTRA_S"]),
                hot_cache_tokens=int(os.environ["OSDI_HEAD_HOT_CACHE_TOKENS"]),
                bypass_max_uncached_tokens=int(os.environ["OSDI_BYPASS_MAX_UNCACHED_TOKENS"]),
                bypass_max_input_tokens=int(os.environ["OSDI_BYPASS_MAX_INPUT_TOKENS"]),
                bypass_max_output_tokens=int(os.environ["OSDI_BYPASS_MAX_OUTPUT_TOKENS"]),
                backfill_ns=ceiling_guard.BACKFILL_NS,
                head_max_wait_s=float(os.environ["OSDI_HEAD_MAX_WAIT_S"]),
                head_max_admitted_bypasses=int(os.environ["OSDI_HEAD_MAX_BYPASSES"]),
                hold_s=ceiling_guard.HOLD_S, max_hold_s=cost.MAX_HOLD_S)
''')


def patch_scheduler(source):
    source = patch_full_v5_scheduler(source)
    source = replace(source,
        "        if self.enable_hicache_storage or self.enable_lmcache:\n            req.init_next_round_input(self.tree_cache, cow_mamba=False)\n",
        "        if self.enable_hicache_storage or self.enable_lmcache:\n            self.tree_cache._full_v4_scheduler = self\n            req.init_next_round_input(self.tree_cache, cow_mamba=False)\n")
    source = replace(source, "            self.tree_cache.check_hicache_events()\n",
        '''            from full_v2_runtime import sync_waiters
            sync_waiters(self)
            self.tree_cache.check_hicache_events()
            from full_v2_trace import flush as flush_full_v2_trace
            flush_full_v2_trace()
            from prefetch_timing import tick_trace_heartbeat
            tick_trace_heartbeat()
''')
    source = replace(source,
        '''        tp2_head_before_deadline = True
        tp2_shadow_steps = 0
''',
        '''        from full_v2_runtime import head_state, head_allows_backfill, record_head_drain, record_backfill
        state = head_state(self, tp2_head, now)
        if enable_tp2_bypass and tp2_head is not None:
            fair = tp2_unanimous(self.tree_cache, "full_v2_head_scan_budget",
                (tp2_head.rid, tp2_head_handle.attempt_id, state["bypasses"]),
                head_allows_backfill(self, tp2_head, now))
            if not fair:
                timing = self._osdi_prefetch_timing
                record_head_drain(self, tp2_head, timing.emit if timing is not None else None, now)
        tp2_head_before_deadline = True
        tp2_shadow_steps = 0
''')
    source = replace(source,
        '''        for timing_position, req in enumerate(self.waiting_queue):
            if enable_tp2_bypass and timing_position == 1 and tp2_head not in adder.can_run_list:
''',
        '''        for timing_position, req in enumerate(self.waiting_queue):
            if enable_tp2_bypass and timing_position >= 1 and tp2_head not in adder.can_run_list:
                state = head_state(self, tp2_head, now)
                fair = tp2_unanimous(self.tree_cache, "full_v2_head_backfill_budget",
                    (tp2_head.rid, tp2_head_handle.attempt_id, state["bypasses"]),
                    head_allows_backfill(self, tp2_head, time.monotonic_ns()))
                if not fair:
                    timing = self._osdi_prefetch_timing
                    record_head_drain(self, tp2_head, timing.emit if timing is not None else None)
                    break
            if enable_tp2_bypass and timing_position == 1 and tp2_head not in adder.can_run_list:
''')
    source = replace(source,
        "                can_try = (timing_position + 1 < len(self.waiting_queue) and not _osdi_chunked_active\n",
        "                can_try = (head_allows_backfill(self, tp2_head, time.monotonic_ns())\n"
        "                           and timing_position + 1 < len(self.waiting_queue) and not _osdi_chunked_active\n")
    source = replace(source,
        '''            if tp2_bypass and req in adder.can_run_list and self._osdi_prefetch_timing is not None:
''',
        '''            if (enable_tp2_bypass and timing_position > 0
                    and tp2_head not in adder.can_run_list and req in adder.can_run_list):
                timing = self._osdi_prefetch_timing
                record_backfill(self, tp2_head, req, timing.emit if timing is not None else None)
            if tp2_bypass and req in adder.can_run_list and self._osdi_prefetch_timing is not None:
''')
    # Keep head wake-ups on real native capacity/write ACK progress when the
    # fairness budget ends. New follower arrivals alone cannot reopen a drain.
    source = replace(source,
        '''                    before_deadline = (
                        time.monotonic_ns() - self._osdi_tp2_backfill_head_since < ceiling_guard.BACKFILL_NS
                        or ceiling_guard.head_shadow_steps(
                            head, running_batch, self.token_to_kv_pool_allocator,
                            self.new_token_ratio_tracker.current) > 0
                    )
''',
        '''                    from full_v2_runtime import head_allows_backfill
                    before_deadline = head_allows_backfill(self, head)
''')
    source = replace(source,
        "                if (tp2_active(self.tree_cache) and not enable_tp2_bypass\n",
        "                if (tp2_active(self.tree_cache) and (not enable_tp2_bypass or\n"
        "                        not head_allows_backfill(self, tp2_head, time.monotonic_ns()))\n")
    source = replace(source,
        "            req.init_next_round_input(self.tree_cache)\n",
        '''            req.init_next_round_input(self.tree_cache)
            if enable_tp2_bypass and timing_position > 0 and tp2_head not in adder.can_run_list:
                from full_v2_runtime import follower_fit
                fits_follower, follower_bill = follower_fit(req)
                fits_follower = tp2_unanimous(self.tree_cache, "full_v4_follower_limits",
                    (req.rid, req.cache_request_handle.attempt_id, timing_position), fits_follower)
                if not fits_follower:
                    mark = (req.cache_request_handle, tp2_head_handle, tuple(follower_bill.values()))
                    if mark != getattr(req, "_full_v4_follower_limit_mark", None):
                        req._full_v4_follower_limit_mark = mark
                        self._osdi_prefetch_timing.emit(req, "full_v4_follower_limits_deferred",
                                                       queue_head=tp2_head.rid, **follower_bill)
                    continue
''')
    source = replace(source,
        "                    backfill=enable_tp2_bypass and (tp2_head_before_deadline or tp2_shadow_active) and not _osdi_chunked_active,\n",
        "                    backfill=(enable_tp2_bypass and timing_position > 0\n"
        "                              and tp2_head not in adder.can_run_list\n"
        "                              and (tp2_head_before_deadline or tp2_shadow_active) and not _osdi_chunked_active),\n")
    source = replace(source,
        "            permit_tp2_bypass = False\n",
        '''            if enable_tp2_bypass and timing_position == 0 and req not in adder.can_run_list:
                state = head_state(self, tp2_head)
                fair = tp2_unanimous(self.tree_cache, "full_v4_head_after_probe_budget",
                    (tp2_head.rid, tp2_head_handle.attempt_id, state["bypasses"]),
                    head_allows_backfill(self, tp2_head))
                if not fair:
                    timing = self._osdi_prefetch_timing
                    record_head_drain(self, tp2_head, timing.emit if timing is not None else None)
            permit_tp2_bypass = False
''')
    return replace(source,
        "                scheduler.release_host_resources()\n",
        '''                scheduler.release_host_resources()
                from prefetch_timing import flush_tick_trace
                from full_v4_trace_io import flush_all
                flush_tick_trace(final=True, reason="shutdown")
                flush_all(durable=True, close=True)
''')


def patch_schedule_policy(source):
    return replace(source,
        "        if osdi_observe_native:\n            from observe_native_capacity import prefill_budget as observe_natural_budget\n",
        '''        if osdi_observe_native:
            req._full_v4_native_budget = ((req.cache_request_handle, len(req.prefix_indices),
                req.host_hit_length, len(req.full_untruncated_fill_ids)), bool(can_admit))
            from observe_native_capacity import prefill_budget as observe_natural_budget
''')


def patch_rev9_restore(source):
    return replace(source,
        '''        for key, ticket in tuple(self.pending.items()):
            if now - ticket.touched_at > 1.0 and ticket.future.done():
                del self.pending[key]
                self.release(tree, ticket)
                trace(event="rev9_restore_abandoned", rid=key[0],
                      cancelled=ticket.touched_at == float("-inf"))
''',
        '''        from full_v2_runtime import pending_release_reason, park_completed
        for key, ticket in tuple(self.pending.items()):
            reason = pending_release_reason(self, ticket)
            if reason is None:
                park_completed(self, ticket, trace)
                continue
            if ticket.future.done():
                del self.pending[key]
                self.release(tree, ticket)
                trace(event="rev9_restore_abandoned", rid=key[0], reason=reason,
                      cancelled=ticket.touched_at == float("-inf"),
                      attempt_id=key[3].attempt_id)
''')


def patch_rev15_restore(source):
    source = replace(source,
        "            frames=self.collect(tree,anchor);key=(req.rid,anchor,tuple(frames),handle)\n",
        '''            frames=self.collect(tree,anchor);key=(req.rid,anchor,tuple(frames),handle)
            from full_v2_runtime import retire_changed_prefix, charged_tickets, match_signature, reacquire_credit
            retire_changed_prefix(self, tree, handle, key, v9.trace)
''')
    source = replace(source,
        "                live=len(self.pending)+len(self.active)+sum(len(tickets) for _,_,tickets,_ in self.inflight)\n",
        "                live=charged_tickets(self)\n")
    source = replace(source,
        "                ticket.osdi_oversized=oversized\n",
        "                ticket.osdi_oversized=oversized\n"
        "                ticket.full_v2_charge=charge\n")
    return replace(source,
        "            ticket.touched_at=time.monotonic()\n",
        '''            ticket.full_v2_match=match_signature(req)
            if not reacquire_credit(self,ticket,gpu_credit_bytes,v9.RESTORE_CREDITS,v9.trace):
                return ticket,1
            ticket.touched_at=time.monotonic()
''')


def patch_host_trace(source):
    source = replace(source, "    if not _TRACE:\n        return\n",
        '''    if not _TRACE:
        return
    from full_v2_trace import record
    if not record(row.get("event"), row, "rev3_host_compressed_pool"):
        return
''')
    return replace(source,
        '''    with _TRACE_LOCK:
        fd=os.open(_TRACE,os.O_CREAT|os.O_APPEND|os.O_WRONLY,0o644)
        try:os.write(fd,line.encode())
        finally:os.close(fd)
''',
        '''    from full_v2_trace import append_raw
    append_raw(_TRACE, line.encode())
''')


def patch_observability_trace(source):
    source = replace(source,
        "    if not path:return\n    from tp2_storage import rank\n",
        '''    if not path:return
    from full_v2_trace import record
    if not record(event, kwargs, "rev15_observability"):
        return
    from tp2_storage import rank
''')
    source = replace(source,
        "        row=snapshot(tree,mode)\n",
        '''        row=snapshot(tree,mode)
        from full_v2_trace import flush
        from full_v2_runtime import clean_timing_drain
        clean = clean_timing_drain(tree, row)
        flush(force=True, reason="quiescence_snapshot", durable=clean)
        if clean:
            from prefetch_timing import flush_tick_trace
            from full_v4_trace_io import flush_all
            flush_tick_trace(final=True, reason="shutdown")
            flush_all(durable=True)
            row["full_v4_timing_clean_drain"] = True
''')
    return replace(source,
        '''        fd = _TRACE_FILES.get((pid, path))
        if fd is None:
            with _TRACE_LOCK:
                fd = _TRACE_FILES.get((pid, path))
                if fd is None:
                    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC, 0o644)
                    _TRACE_FILES[pid, path] = fd
        if os.write(fd, data) != len(data):
            raise OSError("incomplete append to TP2 metric log")
''',
        '''        from full_v2_trace import append_raw
        append_raw(path, data)
''')


def patch_full_v5_scheduler(source):
    source = replace(source,
        "            req.storage_prefetch_last_match_len = matched_len\n",
        "")
    source = replace(source,
        "                return tree_cache.prefetch_from_storage(\n",
        "                result = tree_cache.prefetch_from_storage(\n")
    source = replace(source,
        "                    storage_hit_end=storage_hit_end,\n                )\n\n    def _process_storage_prefetch_retries(self):\n",
        "                    storage_hit_end=storage_hit_end,\n                )\n"
        "                if req.rid not in tree_cache.storage_prefetch_retries._pending:\n"
        "                    req.storage_prefetch_last_match_len = matched_len\n"
        "                return result\n"
        "            req.storage_prefetch_last_match_len = matched_len\n\n"
        "    def _process_storage_prefetch_retries(self):\n")
    source = replace(source,
        "                # Pop the L3-loaded span. Unified cache exposes its absolute\n",
        "                from full_v5_policy import deferred_admission_wait\n"
        "                if deferred_admission_wait(self, req, adder.can_run_list):\n"
        "                    tp2_soft_wait = True\n"
        "                    continue\n"
        "                # Pop the L3-loaded span. Unified cache exposes its absolute\n")
    old = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == "_retry_storage_prefetch")
    lines = source.splitlines(keepends=True)
    lines[old.lineno-1:old.end_lineno] = ['''    def _retry_storage_prefetch(
        self, req: Req, storage_hit_end: Optional[int] = None
    ) -> None:
        from full_v5_policy import deferred_retry_ready
        ready, storage_hit_end = deferred_retry_ready(self, req, storage_hit_end)
        if not ready:
            return
        active = self.tree_cache.ongoing_prefetch
        before = active.get(req.cache_request_handle)
        self._prefetch_kvcache(req, storage_hit_end)
        after = active.get(req.cache_request_handle)
        if after is None or after is before:
            return
        req.storage_prefetch_retry_attempts += 1
        max_attempts = get_memory().hicache_storage_prefetch_retry_max_attempts
        if req.storage_prefetch_retry_attempts >= max_attempts:
            logger.warning(
                "HiCache storage prefetch reissue cap reached req=%s attempts=%d; "
                "the request is admitted without further L3 lookups",
                req.rid, req.storage_prefetch_retry_attempts)
''']
    return "".join(lines)
