"""Cross-worker HTTP credits and dependency-ready timestamps for one client.

Credits count every parent and child HTTP request. Lowering a cap never cancels
an active request; new admissions wait until occupancy falls below the cap.
"""
from __future__ import annotations
import fcntl
import json
import os
from pathlib import Path
import time
from session_release import eligibility_times


def permitted(phase, group, main, turn_index, warm_turns=2, max_target_turns=3, pressure_max_main_turns=None):
    if phase == 'stop':
        return False
    if phase == 'finish_children':
        return not main
    if group == 'pressure':
        within = not main or pressure_max_main_turns is None or turn_index < pressure_max_main_turns
        return within and phase in ('pressure', 'target', 'measure')
    if not main:
        return True
    if phase in ('warm', 'pressure'):
        return turn_index < warm_turns
    if phase == 'target':
        return max_target_turns is None or turn_index < max_target_turns
    return phase == 'measure'


def identity_key(conversation, turn):
    return json.dumps([conversation, turn], separators=(',', ':'))


class SharedLedger:
    def __init__(self, path):
        self.path = Path(path)

    def update(self, fn, ready_file=False):
        path=self.path.with_name(self.path.stem+'.ready.json') if ready_file else self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a+') as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            raw = f.read()
            data = json.loads(raw) if raw else {'active': {}, 'ready': {}, 'peak': 0}
            before = json.dumps(data, separators=(',', ':'), allow_nan=False)
            result = fn(data)
            after = json.dumps(data, separators=(',', ':'), allow_nan=False)
            if not raw or after != before:
                f.seek(0)
                f.truncate()
                f.write(after)
                f.flush()
            return result

    def ready(self, conversation, turn):
        key = identity_key(conversation, turn)
        def mark(data):
            new = key not in data['ready']
            if new:
                data['ready'][key] = {'wall_ns': time.time_ns(), 'monotonic_ns': time.monotonic_ns()}
            return new, data['ready'][key]
        return self.update(mark, ready_file=True)

    def eligible(self, conversation, turn, due=None):
        key = identity_key(conversation, turn)
        def mark(data):
            if key not in data['ready']:
                raise RuntimeError('eligibility recorded without dependency-ready time')
            row = data['ready'][key]
            fresh = 'eligible_wall_ns' not in row
            if fresh:
                row.update(eligibility_times(row, due, time.time_ns(), time.monotonic_ns()))
            return fresh, row
        return self.update(mark, ready_file=True)

    def acquire(self, rid, cap):
        if type(cap) is not int or cap < 1:
            raise ValueError('positive integer inflight cap required')
        def claim(data):
            if rid in data['active']:
                raise RuntimeError('duplicate live request RID')
            if len(data['active']) >= cap:
                return False, len(data['active'])
            data['active'][rid] = {'pid': os.getpid(), 'wall_ns': time.time_ns()}
            data['peak'] = max(data['peak'], len(data['active']))
            return True, len(data['active'])
        return self.update(claim)

    def release(self, rid):
        def unclaim(data):
            if rid not in data['active']:
                raise RuntimeError('HTTP credit released without acquisition')
            del data['active'][rid]
            return len(data['active'])
        return self.update(unclaim)
