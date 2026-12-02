"""Select an executable history-use plan for one observed consumer cohort.

Providers enumerate only actions their native scheduler/worker can commit.  Prices
and physical work refer to the same consumer progress.  This module owns neither
a reservation nor a reader and never treats an unverified source as available.
"""
from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple


class Selection(NamedTuple):
    action: str
    reason: str


@dataclass(frozen=True)
class Work:
    new_pages: int
    restore_pages: int
    prefill_tokens: int
    host_pages: int
    expansions: int
    pipeline_boundaries: int | None

    @classmethod
    def read(cls, offer):
        keys = ("new_pages", "restore_pages", "prefill_tokens", "host_pages", "expansions")
        values = [offer.get(key) for key in keys]
        bounds = offer.get("pipeline_boundaries")
        if any(type(n) is not int or n < 0 for n in values):
            return None
        if bounds is not None and (type(bounds) is not int or bounds < 0):
            return None
        return cls(*values, bounds)

    def dominates(self, other):
        if (self.pipeline_boundaries is None) != (other.pipeline_boundaries is None):
            return False
        left = (self.new_pages, self.restore_pages, self.prefill_tokens, self.host_pages, self.expansions)
        right = (other.new_pages, other.restore_pages, other.prefill_tokens, other.host_pages, other.expansions)
        if self.pipeline_boundaries is not None:
            left += (self.pipeline_boundaries,)
            right += (other.pipeline_boundaries,)
        return left != right and all(x <= y for x, y in zip(left, right))


def _interval(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    if not all(type(x) in (int, float) and isfinite(x) for x in value):
        return None
    low, high = value
    return (low, high) if 0 <= low <= high else None


def classify(site, options, facts, *, default, mode):
    """Choose once before irreversible work; providers validate again at commit."""
    if not options or default not in options or len(set(options)) != len(options):
        raise ValueError("default must be one of the unique feasible actions")
    if mode == "independent" or len(options) == 1:
        return Selection(default, "existing_rule" if mode == "independent" else "single_feasible_action")
    if mode == "always_attach":
        return Selection("attach" if "attach" in options else default, "prefer_ready_view")
    if mode != "joint":
        raise ValueError("unknown history decision mode")
    if not all(facts.get(k) is True for k in ("same_progress","version_checked","commit_ready")):
        return Selection(default, "incomplete_live_evidence")
    plans = facts.get("plans") or {}
    if not all(isinstance(plans.get(a),dict) for a in options):
        return Selection(default, "unpriced_candidate")

    # A calibrated interval already includes upfront and repeated work for the
    # stated progress, plus the visible ordinary rows. Compare only like prices.
    times = {a: _interval(plans[a].get("time_ms")) for a in options}
    if facts.get("price_evidence") and all(times.values()):
        for a in options:
            if all(times[a][1] < times[b][0] for b in options if b != a):
                return Selection(a, "calibrated_time")
        return Selection(default, "overlapping_time_intervals")

    # Installation and per-step work are separate dimensions: saving one page
    # on every future step does not make the first materialization free.
    work = {a: Work.read(plans[a]) for a in options}
    if any(value is None for value in work.values()):
        return Selection(default, "incomplete_physical_work")
    frontier = [a for a in options if not any(work[b].dominates(work[a]) for b in options if b != a)]
    if default in frontier:
        return Selection(default, "default_on_physical_frontier")
    if len(frontier) == 1:
        return Selection(frontier[0], "lower_incremental_physical_work")
    return Selection(default, "tradeoff_requires_price")


def choose(site, options, facts, *, default, mode):
    return classify(site, options, facts, default=default, mode=mode).action

