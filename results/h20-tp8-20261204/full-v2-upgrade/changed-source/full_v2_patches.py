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
    allowed, detail = rolling_fit(req, shape, cap, WAIT_PRICES)
    if full_tp.unanimous("ceiling_slab_rolling_fit", full_tp.request(req), allowed):
        stamp = (req.cache_request_handle, shape.head, shape.missing,
                 detail["remaining_output_tokens"])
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
                rolling_policy="full_v2_physical_slab_online_remaining_cost",
                rolling_cap_tokens=cap, hard_cap_tokens=None,
                extra_step_ratio_limit=None, extra_step_ratio_at_cap=None,
                slab_bytes=GG_SLAB_BYTES, resident_fraction_numerator=7,
                resident_fraction_denominator=10, q4_frame_bytes=FRAME_BYTES,
                page_tokens=PAGE,
                max_remaining_output_tokens=int(os.environ["OSDI_ROLLING_MAX_OUTPUT_TOKENS"]),
                max_extra_s=float(os.environ["OSDI_ROLLING_MAX_EXTRA_S"]),
                backfill_ns=ceiling_guard.BACKFILL_NS,
                head_max_wait_s=float(os.environ["OSDI_HEAD_MAX_WAIT_S"]),
                head_max_admitted_bypasses=int(os.environ["OSDI_HEAD_MAX_BYPASSES"]),
                hold_s=ceiling_guard.HOLD_S, max_hold_s=cost.MAX_HOLD_S)
''')


def patch_scheduler(source):
    source = replace(source, "            self.tree_cache.check_hicache_events()\n",
        '''            from full_v2_runtime import sync_waiters
            sync_waiters(self)
            self.tree_cache.check_hicache_events()
            from full_v2_trace import flush as flush_full_v2_trace
            flush_full_v2_trace()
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
    return replace(source,
        "                if (tp2_active(self.tree_cache) and not enable_tp2_bypass\n",
        "                if (tp2_active(self.tree_cache) and (not enable_tp2_bypass or\n"
        "                        not head_allows_backfill(self, tp2_head, time.monotonic_ns()))\n")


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
    return replace(source, "    if not _TRACE:\n        return\n",
        '''    if not _TRACE:
        return
    from full_v2_trace import record
    if not record(row.get("event"), row, "rev3_host_compressed_pool"):
        return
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
    return replace(source,
        "        row=snapshot(tree,mode)\n",
        '''        row=snapshot(tree,mode)
        from full_v2_trace import flush
        flush(force=True, reason="quiescence_snapshot")
''')
