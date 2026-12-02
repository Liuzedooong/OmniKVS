"""Observe shared normal-GG Condition waits over independent owner lifetimes.

Each condition is wrapped once. A registration observes the intersection of
each instrumented cv.wait invocation with its own lifetime, including a wait
already in progress when that registration begins. Unregister finalizes any
such intersection immediately, so a closed owner's JSON record is stable.

Overlapping owners observe the SAME wait. Their durations must never be added
as independent service cost, nor interpreted as CUDA stall time. A wait which
entered the original condition before the wrapper was first installed cannot
be reconstructed and is not charged retrospectively.

The observer uses its own lock and never acquires the condition lock. This
keeps registration/removal safe whether the caller already holds that lock,
including a non-reentrant threading.Condition(threading.Lock()).
"""

import threading
import time


_INSTALL = threading.Lock()
_ATTRIBUTE = "_osdi_multi_normal_gg_wait"
_SCOPE = "shared_cv_wait_lifetime_overlap_not_additive_across_owners_not_cuda_time"


class _Hub:
    def __init__(self, condition):
        self.condition = condition
        self.previous = condition.wait
        self.lock = threading.Lock()
        self.group = f"{id(condition):x}:{time.monotonic_ns()}"
        self.next_observer = 0
        self.next_wait = 0
        self.active = {}
        self.waits = {}
        self.wait_calls = 0

        def wait(timeout=None):
            with self.lock:
                start = time.monotonic_ns()
                token = self.next_wait
                self.next_wait += 1
                self.wait_calls += 1
                self.waits[token] = start
                for owner in self.active.values():
                    owner["pending"][token] = start
                    owner["record"]["normal_gg_wait_count"] += 1
            try:
                return self.previous(timeout)
            finally:
                with self.lock:
                    end = time.monotonic_ns()
                    del self.waits[token]
                    for owner in self.active.values():
                        begin = owner["pending"].pop(token, None)
                        if begin is not None:
                            owner["record"]["normal_gg_wait_ns"] += end - begin

        self.wrapper = wait

    def register(self, backup, rid):
        with self.lock:
            now = time.monotonic_ns()
            identity = self.next_observer
            self.next_observer += 1
            record = dict(normal_gg_wait_count=len(self.waits), normal_gg_wait_ns=0,
                          normal_gg_wait_scope=_SCOPE, normal_gg_wait_owner_rid=rid,
                          normal_gg_wait_group=self.group,
                          normal_gg_wait_observer_id=identity,
                          normal_gg_wait_observer_closed=False)
            self.active[id(record)] = dict(record=record, backup=backup,
                                           pending={token: now for token in self.waits})
            return record

    def unregister(self, backup, record):
        with self.lock:
            if record.get("normal_gg_wait_group") != self.group:
                raise RuntimeError("GG wait observer belongs to another condition")
            owner = self.active.get(id(record))
            if owner is None:
                if record.get("normal_gg_wait_observer_closed") is True:
                    return False
                raise RuntimeError("GG wait observer is not this registered record")
            if owner["record"] is not record or owner["backup"] is not backup:
                raise RuntimeError("GG wait observer belongs to another backup")
            end = time.monotonic_ns()
            record["normal_gg_wait_ns"] += sum(end - start for start in owner["pending"].values())
            owner["pending"].clear()
            del self.active[id(record)]
            record["normal_gg_wait_observer_closed"] = True
            return True


def register_wait(backup, rid):
    """Return one JSON-safe record; leave every other owner's registration live."""
    if not isinstance(rid, str) or not rid:
        raise ValueError("GG wait observer requires the actual nonempty request ID")
    condition = backup._gpu_cv
    with _INSTALL:
        hub = getattr(condition, _ATTRIBUTE, None)
        if hub is None:
            if getattr(backup, "_osdi_missing_wait", None) is not None:
                raise RuntimeError("legacy single-owner GG wait observer is still active")
            hub = _Hub(condition)
            setattr(condition, _ATTRIBUTE, hub)
            condition.wait = hub.wrapper
        elif hub.condition is not condition or condition.wait is not hub.wrapper:
            raise RuntimeError("shared GG condition wait wrapper changed after registration")
        return hub.register(backup, rid)


def unregister_wait(backup, record):
    """Finalize only this observer. A repeated removal is harmless and returns False."""
    hub = getattr(backup._gpu_cv, _ATTRIBUTE, None)
    if hub is None:
        raise RuntimeError("GG condition has no registered observer hub")
    return hub.unregister(backup, record)


def self_check():
    """Real CPU Condition waits/concurrency; no worker, tensor, CUDA, or GPU imports."""
    from types import SimpleNamespace

    # Intentionally non-reentrant: register/remove must not reacquire this lock.
    backup = SimpleNamespace(_gpu_cv=threading.Condition(threading.Lock()))
    cv = backup._gpu_cv
    a, b = register_wait(backup, "owner-a"), register_wait(backup, "owner-b")
    wrapper = cv.wait
    results, errors, threads = [], [], []

    def sleeping_waiter():
        entered = threading.Event()

        def run():
            try:
                with cv:
                    entered.set()
                    results.append(cv.wait(2.0))
            except BaseException as error:
                errors.append(repr(error))

        thread = threading.Thread(target=run, daemon=True)
        threads.append(thread)
        thread.start()
        if not entered.wait(1.0):
            raise AssertionError("CPU waiter did not enter")
        # Acquiring cv after entered guarantees wait has released the lock.
        with cv:
            pass
        return thread

    first = sleeping_waiter()
    with cv:
        assert a["normal_gg_wait_count"] == b["normal_gg_wait_count"] == 1
        assert unregister_wait(backup, a)
        closed_a = dict(a)
        c = register_wait(backup, "owner-c")
        assert c["normal_gg_wait_count"] == 1 and cv.wait is wrapper
        cv.notify_all()
    first.join(1.0)
    assert not first.is_alive() and not errors and results == [True]
    assert a == closed_a and b["normal_gg_wait_ns"] >= a["normal_gg_wait_ns"] > 0
    assert 0 < c["normal_gg_wait_ns"] <= b["normal_gg_wait_ns"]

    # Two real waits overlap; registration in their midst observes both once.
    second, third = sleeping_waiter(), sleeping_waiter()
    with cv:
        d = register_wait(backup, "owner-d")
        assert d["normal_gg_wait_count"] == 2
        assert b["normal_gg_wait_count"] == c["normal_gg_wait_count"] == 3
        assert unregister_wait(backup, b)
        closed_b = dict(b)
        cv.notify_all()
    for thread in (second, third):
        thread.join(1.0)
    assert not any(thread.is_alive() for thread in threads) and not errors
    assert results == [True, True, True] and a == closed_a and b == closed_b
    assert getattr(cv, _ATTRIBUTE).wait_calls == 3
    assert sum(x["normal_gg_wait_count"] for x in (a, b, c, d)) == 9
    assert unregister_wait(backup, c) and unregister_wait(backup, d)
    assert not unregister_wait(backup, a) and cv.wait is wrapper
    assert not getattr(cv, _ATTRIBUTE).active and not getattr(cv, _ATTRIBUTE).waits

    # Condition timeout and error behavior is preserved without holding cv twice.
    e = register_wait(backup, "owner-e")
    with cv:
        assert cv.wait(0) is False
    assert e["normal_gg_wait_count"] == 1 and unregister_wait(backup, e)
    try:
        cv.wait(0)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Condition's lock-ownership error was swallowed")
    other = SimpleNamespace(_gpu_cv=threading.Condition())
    foreign = register_wait(other, "foreign")
    try:
        unregister_wait(backup, foreign)
    except RuntimeError:
        pass
    else:
        raise AssertionError("unregister accepted a different condition's observer")
    assert not foreign["normal_gg_wait_observer_closed"]
    unregister_wait(other, foreign)
    return dict(status="CPU_SHARED_GG_WAIT_LIFECYCLE_PASSED", gpu_started=False,
                concurrent_real_wait_calls=3, overlapping_owner_observations=9,
                closed_records_stable=True, wrapper_installed_once=True,
                mid_wait_registration_and_removal=True, condition_semantics_preserved=True,
                scope=_SCOPE)


if __name__ == "__main__":
    import json
    import sys
    if sys.argv[1:] != ["--self-check"]:
        raise SystemExit("usage: multi_wait.py --self-check")
    print(json.dumps(self_check(), indent=2))
