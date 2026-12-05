"""Two Full-v9 edits after the unchanged v12 reference/v2 assembly chain."""
from full_v2_patches import replace


def patch_scheduler(source):
    source=replace(source,
        '''            self._osdi_prefetch_timing.enqueue(self, req, is_retracted)
            self.waiting_queue.append(req)
''',
        '''            self._osdi_prefetch_timing.enqueue(self, req, is_retracted)
            from full_v9_aged_spf import enqueue, reorder
            enqueue(self, req, is_retracted)
            self.waiting_queue.append(req)
            reorder(self)
''')
    source=replace(source,
        '''                self.waiting_queue.pop(idx)
                self.beam_coordinator.retire_group(candidate_req)
''',
        '''                self.waiting_queue.pop(idx)
                from full_v9_aged_spf import reorder
                reorder(self)
                self.beam_coordinator.retire_group(candidate_req)
''')
    source=replace(source,
        '''        self.waiting_queue = [x for x in self.waiting_queue if x not in can_run_set]
''',
        '''        prior_waiting_count = len(self.waiting_queue)
        self.waiting_queue = [x for x in self.waiting_queue if x not in can_run_set]
        if len(self.waiting_queue) != prior_waiting_count:
            from full_v9_aged_spf import reorder
            reorder(self)
''')
    source=replace(source,
        '''            logger.debug(f"Abort queued request. {req.rid=}")

        if self.dllm_config is not None:
''',
        '''            logger.debug(f"Abort queued request. {req.rid=}")

        if to_del:
            from full_v9_aged_spf import reorder
            reorder(self)
        if self.dllm_config is not None:
''')
    return replace(source,
        '''        for timing_position, req in enumerate(self.waiting_queue):
''',
        '''        for timing_position, req in enumerate(self.waiting_queue):
            # The late window is two. Outside candidates own no async wait.
            if timing_position >= 2:
                break
''')
