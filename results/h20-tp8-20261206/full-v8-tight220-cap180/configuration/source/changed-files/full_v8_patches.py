"""Full-v8 scheduling edits after the frozen reference and v2 transforms."""
from full_v2_patches import replace


def patch_ceiling(source):
    # The reference already supplies H200's sorted-peer release forecast. Keep
    # that algorithm and ordinary EOS estimates; bind fixed outputs to v7 pages.
    source = replace(source,
        '''    head_need = len(getattr(head, "origin_input_ids", ())) + head_out + int(head_left * ratio)
    head_need = ((head_need + 255) // 256) * 256 if head_need > 0 else 0
''',
        '''    if getattr(head_sp, "ignore_eos", False):
        page = allocator.page_size
        prompt = len(getattr(head, "origin_input_ids", ())) + head_out
        head_need = ((prompt + page - 1) // page + (head_left + page - 1) // page) * page
    else:
        head_need = len(getattr(head, "origin_input_ids", ())) + head_out + int(head_left * ratio)
        head_need = ((head_need + 255) // 256) * 256 if head_need > 0 else 0
''')
    return replace(source,
        '''        pinned = ((committed + int(left * ratio) + 255) // 256) * 256
''',
        '''        if getattr(req.sampling_params, "ignore_eos", False):
            page = allocator.page_size
            pinned = ((committed + page - 1) // page + (left + page - 1) // page) * page
        else:
            pinned = ((committed + int(left * ratio) + 255) // 256) * 256
''')


def patch_scheduler(source):
    start = source.index('        tp2_head_before_deadline = True\n        tp2_shadow_steps = 0\n')
    end = source.index('            if self.enable_lora and not self.can_schedule_lora_req', start)
    source = source[:start] + '''        tp2_head_before_deadline = True
        tp2_shadow_steps = 0
        tp2_shadow_active = False
        tp2_head_native_blocked = False
        for timing_position, req in enumerate(self.waiting_queue):
            timing = self._osdi_prefetch_timing
            if (timing is not None and timing.mode in ("late", "late_lookahead")
                    and timing_position >= timing.window
                    and not (enable_tp2_bypass and tp2_bypass and tp2_head_native_blocked and not _osdi_chunked_active
                             and adder.new_chunked_req is None)):
                if timing is not None:
                    timing.emit(req, "timing_window_boundary", position=timing_position,
                                window=timing.window, reason="nonbackfill", soft_wait=tp2_soft_wait)
                break
            if enable_tp2_bypass and timing_position >= 1 and tp2_head not in adder.can_run_list:
                state = head_state(self, tp2_head, now)
                fair = tp2_unanimous(self.tree_cache, "full_v2_head_backfill_budget",
                    (tp2_head.rid, tp2_head_handle.attempt_id, state["bypasses"]),
                    head_allows_backfill(self, tp2_head, time.monotonic_ns()))
                if timing_position == 1:
                    tp2_head_before_deadline = tp2_unanimous(
                        self.tree_cache, "backfill_head_deadline",
                        (tp2_head.rid, tp2_head_handle.attempt_id),
                        now - self._osdi_tp2_backfill_head_since < ceiling_guard.BACKFILL_NS)
                tp2_shadow_active = False
                if not fair or not tp2_head_before_deadline:
                    tp2_shadow_steps = (ceiling_guard.head_shadow_steps(
                        tp2_head, running_batch, self.token_to_kv_pool_allocator,
                        self.new_token_ratio_tracker.current)
                        if tp2_bypass and not _osdi_chunked_active and adder.new_chunked_req is None else 0)
                    tp2_shadow_active = tp2_unanimous(
                        self.tree_cache, "backfill_head_shadow",
                        (tp2_head.rid, tp2_head_handle.attempt_id, timing_position),
                        tp2_shadow_steps > 0)
                    if not tp2_shadow_active:
                        if not fair:
                            record_head_drain(self, tp2_head, timing.emit if timing is not None else None)
                        break
                if tp2_shadow_active:
                    from prefetch_timing import gpu_fit
                    req_left = max(1, req.sampling_params.max_new_tokens - len(req.output_ids))
                    fits, bill = gpu_fit(req, adder)
                    shadow_ok = tp2_unanimous(
                        self.tree_cache, "backfill_follower_shadow",
                        (req.rid, req.cache_request_handle.attempt_id, timing_position),
                        fits and req.sampling_params.ignore_eos
                        and req_left <= int(tp2_shadow_steps * 0.8))
                    if not shadow_ok:
                        continue
                    if timing is not None:
                        timing.emit(req, "timing_shadow_eligible", position=timing_position,
                                    shadow_steps=tp2_shadow_steps, remaining_output=req_left,
                                    deterministic_output=True, chunked_active=False, **bill)
''' + source[end:]
    source = replace(source, '                limit = 4 if len(private) > 1 else ceiling_guard.GRAPH_ROWS\n',
                     '                limit = ceiling_guard.GRAPH_ROWS\n')
    source = replace(source,
        '''                    backfill=(enable_tp2_bypass and timing_position > 0
                              and tp2_head not in adder.can_run_list
                              and (tp2_head_before_deadline or tp2_shadow_active) and not _osdi_chunked_active),
                ):
                    tp2_soft_wait = True
                    continue
''',
        '''                    backfill=(enable_tp2_bypass and tp2_bypass and tp2_head_native_blocked and timing_position > 0
                              and tp2_head not in adder.can_run_list
                              and (tp2_head_before_deadline or tp2_shadow_active)
                              and not _osdi_chunked_active and adder.new_chunked_req is None),
                ):
                    # Policy/window/capacity skips own no asynchronous wait.
                    tp2_soft_wait |= self._osdi_prefetch_timing.candidate_waits(req)
                    continue
''')
    source = replace(source,
        '''                can_try = (head_allows_backfill(self, tp2_head, time.monotonic_ns())
                           and timing_position + 1 < len(self.waiting_queue) and not _osdi_chunked_active
''',
        '''                can_try = ((head_allows_backfill(self, tp2_head, time.monotonic_ns())
                            or tp2_shadow_active or (timing_position == 0 and head_shadow > 0))
                           and timing_position + 1 < len(self.waiting_queue) and not _osdi_chunked_active
''')
    source = replace(source,
        '            permit_tp2_bypass = False\n',
        '            if timing_position == 0 and res in (AddReqResult.NO_TOKEN, AddReqResult.OTHER):\n'
        '                tp2_head_native_blocked = True\n'
        '            permit_tp2_bypass = False\n')
    source = replace(source,
        '                                                queue_head=tp2_head.rid, position=timing_position)\n',
        '                                                queue_head=tp2_head.rid, position=timing_position,\n'
        '                                                shadow=tp2_shadow_active, shadow_steps=tp2_shadow_steps,\n'
        '                                                remaining_output=max(1, req.sampling_params.max_new_tokens-len(req.output_ids)))\n')
    source = replace(source,
        '''            if running_batch.batch_is_full:
                self._osdi_hard_sweep = (
''',
        '''            if running_batch.batch_is_full:
                if self._osdi_prefetch_timing is not None:
                    self._osdi_prefetch_timing.emit(tp2_head, "timing_hard_sweep_set",
                        soft_wait=tp2_soft_wait, hard_wait=tp2_hard_wait,
                        rows=len(running_batch.reqs), window=self._osdi_prefetch_timing.window)
                self._osdi_hard_sweep = (
''')
    return replace(source,
        '''                    before_deadline = head_allows_backfill(self, head)
''',
        '''                    before_deadline = (head_allows_backfill(self, head)
                        or ceiling_guard.head_shadow_steps(head, running_batch,
                            self.token_to_kv_pool_allocator, self.new_token_ratio_tracker.current) > 0)
''')
