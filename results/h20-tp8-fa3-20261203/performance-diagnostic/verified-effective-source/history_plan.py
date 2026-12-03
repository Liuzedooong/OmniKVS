"""Select a history-use plan at a scheduler event. No prices or device policy live here."""
from math import isfinite


def _quantities(row):
    return isinstance(row, dict) and all(type(v) is int and v >= 0 for v in row.values())


def _interval(value, *, signed=False):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return False
    low, high = value
    return (all(type(v) in (float, int) and isfinite(v) for v in value)
            and low <= high and (signed or low >= 0))


def completion_bound(plan, progress):
    """Earliest completion under the supplied resource order; durations are bounds in ms.

    A provider emits one node for a joint operation, links all dependent readers
    to it, and includes the serialization edges of the actual implementation.
    A fused batch can be one measured node with multiple consumers.
    """
    ends = plan.get("ends")
    stages = plan.get("stages")
    if not stages or not isinstance(ends, dict) or ends.keys() != progress.keys():
        return None
    finish = {}
    for name, parents, duration in stages:
        if name in finish or not _interval(duration) or any(p not in finish for p in parents):
            return None
        start_low = max((finish[p][0] for p in parents), default=0)
        start_high = max((finish[p][1] for p in parents), default=0)
        finish[name] = (start_low + duration[0], start_high + duration[1])
    if any(node not in finish for node in ends.values()):
        return None
    return (max(finish[n][0] for n in ends.values()), max(finish[n][1] for n in ends.values()))


def _dominates(left, right):
    # Region/key equivalence alone does not license comparing different kernels,
    # query extents, allocation lifetimes, or progress horizons by a page count.
    scope = left.get("work_scope")
    if scope is None or scope != right.get("work_scope"):
        return False
    a, b = left.get("work"), right.get("work")
    if not a or not _quantities(a) or not _quantities(b) or a.keys() != b.keys():
        return False
    return a != b and all(value <= b[key] for key, value in a.items())


def select_plan(default, candidates, *, progress, evidence=None, available=None):
    """Return the choice and the bounded comparison that licensed it.

    The incumbent always refers to the existing path. Returning it never grants
    a resource or waives its native actor's checks. An alternative must be able
    to make the *same* progress from the current snapshot.
    """
    if default not in candidates or not isinstance(progress, dict) or not progress:
        raise ValueError("a reachable incumbent and named consumer milestones are required")
    rejected = {}
    eligible = {}
    for name, plan in candidates.items():
        if plan.get("progress") != progress:
            rejected[name] = "different_progress"
            continue
        if available is not None:
            peak = plan.get("peak")
            if (not _quantities(available) or not _quantities(peak) or peak.keys() != available.keys()
                    or any(q > available[r] for r, q in peak.items())):
                rejected[name] = "capacity_or_unknown_peak"
                continue
        eligible[name] = plan

    bounds = {name: completion_bound(plan, progress) if evidence else None
              for name, plan in eligible.items()}
    # Same-input, same-progress pairing can cancel common timing variation.
    # Comparing independently measured absolute bounds remains conservative.
    # Keep the difference as a difference rather than fabricating two clocks.
    differences = {}
    inconsistent = []
    if default in eligible and evidence:
        base = bounds[default]
        for name, plan in eligible.items():
            if name == default:
                continue
            delta = None
            if base is not None and bounds[name] is not None:
                low, high = bounds[name]
                delta = (low - base[1], high - base[0])
            paired = plan.get("paired_ms")
            if plan.get("paired_against") == default and _interval(paired, signed=True):
                if delta is None:
                    delta = tuple(paired)
                else:
                    delta = (max(delta[0], paired[0]), min(delta[1], paired[1]))
            if delta is not None:
                if delta[0] <= delta[1]:
                    differences[name] = delta
                else:
                    inconsistent.append(name)
    frontier = [name for name, plan in eligible.items()
                if not any(_dominates(other, plan) for other in eligible.values())]
    action, reason = default, "keep_incumbent"
    if default not in eligible:
        reason = "recheck_incumbent"
    elif len(eligible) == 1:
        reason = "single_feasible_plan"
    elif differences or inconsistent or bounds[default] is not None:
        improving = [name for name, delta in differences.items() if delta[1] < 0]
        if improving:
            action = min(improving, key=lambda name: (differences[name][1], name))
            reason = "smaller_group_completion_bound"
        else:
            reason = "no_certified_time_improvement"
    elif len(frontier) == 1 and _dominates(eligible[frontier[0]], eligible[default]):
        action = frontier[0]
        reason = "less_comparable_residual_work"
    else:
        reason = "incomparable_or_tied_work"

    return dict(action=action, reason=reason, bounds=bounds, differences_ms=differences,
                inconsistent_prices=inconsistent, frontier=frontier, rejected=rejected)
