"""Keep an existing shared execution unless changed query work can be priced."""
import cohort_views
from joint_history_choice import _interval


def comparable(plan):
    """Which feasible mappings can be ordered with the evidence in this quote?"""
    choices = tuple(plan.choices)
    facts = plan.facts
    if facts.get("price_evidence") and all(
            _interval(facts["plans"][key].get("time_ms")) is not None for key in choices):
        return choices, "measured_batch"
    original = facts["query_coverage"]["rolling"]
    if not original["common_host_runs"]:
        return choices, "no_existing_shared_read"
    # If a plan transfers extra query positions to native attention *and*
    # replaces an existing shared kernel family, expanded Host pages omit an
    # execution cost that can reverse the ranking even with zero extra cuts.
    options = []
    def shared_kernels(coverage):
        return {(frozenset(run[2]), kind) for run, kind in
                zip(coverage["common_host_runs"], coverage["dispatch_kind"], strict=True)}
    existing = shared_kernels(original)
    for key in choices:
        candidate = facts["query_coverage"][key]
        changes_kernel = not existing.issubset(shared_kernels(candidate))
        moves_queries = candidate["native_query_pages"] > original["native_query_pages"]
        if not (changes_kernel and moves_queries):
            options.append(key)
    return tuple(options), "comparable_execution"


def update(scheduler, batch, active, cap, emit, *, price=None):
    return cohort_views.update(scheduler, batch, active, cap, emit, price=price, comparison=comparable)
