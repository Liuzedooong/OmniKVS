"""Compute slack on a graph of observed replay dependencies and elapsed intervals."""
from collections import defaultdict, deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Edge:
    predecessor: str
    lag_ns: int = 0
    evidence: str = "replay_dependency"


@dataclass(frozen=True)
class Node:
    start_ns: int
    end_ns: int
    depends_on: tuple[Edge, ...] = ()
    kind: str = "request"

    @property
    def duration_ns(self):
        return self.end_ns - self.start_ns


def require(condition, message):
    if not condition:
        raise ValueError(message)


def critical_path(nodes, origin, sink, unknown=()):
    """Reconstruct the measured path. No scheduler or latency is simulated.

    Timestamped dispatch lag after satisfied gates belongs to the observed path.
    Only evidence-backed edges belong in the graph. Report unknown if any root
    dependency was unresolved rather than completing the graph by source order.
    """
    require(origin in nodes and sink in nodes and origin != sink, "missing distinct root endpoints")
    require(not nodes[origin].depends_on and nodes[origin].duration_ns == 0 and nodes[sink].duration_ns == 0,
            "root endpoints must be instantaneous")
    children = defaultdict(list)
    indegree = {}
    dispatch = {}
    for key, node in nodes.items():
        require(type(node.start_ns) is int and type(node.end_ns) is int
                and 0 <= node.start_ns <= node.end_ns, f"invalid observed interval {key}")
        require(len({edge.predecessor for edge in node.depends_on}) == len(node.depends_on),
                f"duplicate predecessor {key}")
        indegree[key] = len(node.depends_on)
        gate = []
        for edge in node.depends_on:
            require(edge.predecessor in nodes and type(edge.lag_ns) is int and edge.lag_ns >= 0,
                    f"invalid dependency {edge.predecessor} -> {key}")
            children[edge.predecessor].append((key, edge))
            gate.append(nodes[edge.predecessor].end_ns + edge.lag_ns)
        if key == origin:
            continue
        require(gate, f"interval lacks a release gate {key}")
        dispatch[key] = node.start_ns - max(gate)
        require(dispatch[key] >= 0, f"interval started before dependency resolved {key}")
    require(not children[sink], "completion has a dependent")

    order = []
    pending = deque([origin])
    while pending:
        key = pending.popleft()
        order.append(key)
        for child, _ in children[key]:
            indegree[child] -= 1
            if indegree[child] == 0:
                pending.append(child)
    require(len(order) == len(nodes), "cyclic or disconnected replay dependencies")

    tail = {sink: 0}
    for key in reversed(order[:-1] if order[-1] == sink else order):
        tails = [edge.lag_ns + dispatch[child] + nodes[child].duration_ns + tail[child]
                 for child, edge in children[key] if child in tail]
        if tails:
            tail[key] = max(tails)
    jct = nodes[sink].end_ns - nodes[origin].end_ns
    require(tail.get(origin) == jct, "observed root elapsed disagrees with dependency graph")
    reasons = sorted(set(unknown))
    result = {"root_jct_ns": jct, "dependency_coverage": "unknown" if reasons else "resolved",
              "unresolved_dependencies": reasons, "intervals": {}}
    for key in order:
        if key in (origin, sink):
            continue
        own_slack = None if reasons or key not in tail else nodes[sink].end_ns - nodes[key].end_ns - tail[key]
        beyond = reachable_bypass(nodes, order, dispatch, origin, sink, key) if own_slack == 0 else None
        bypass_lag = nodes[sink].end_ns - beyond if beyond is not None else None
        controller = None if reasons else controlling_branch(nodes, children, tail, dispatch, key, sink)
        result["intervals"][key] = {
            "observed_duration_ns": nodes[key].duration_ns,
            "observed_release_dispatch_lag_ns": dispatch[key],
            "root_completion_slack_ns": own_slack,
            "parallel_path_lag_ns": bypass_lag,
            "classification": classify(reasons, own_slack, bypass_lag, controller),
            "controller": controller,
        }
    return result


def reachable_bypass(nodes, order, dispatch, origin, sink, excluded):
    ends = {origin: nodes[origin].end_ns}
    for key in order[1:]:
        if key == excluded:
            continue
        gates = [ends[edge.predecessor] + edge.lag_ns for edge in nodes[key].depends_on if edge.predecessor in ends]
        if gates:
            ends[key] = max(gates) + dispatch[key] + nodes[key].duration_ns
    return ends.get(sink)


def classify(unknown, slack, bypass_lag, controller):
    if unknown:
        return "unknown_dependencies"
    if slack is None:
        return "no_completion_path"
    if slack > 0:
        kinds = {row["evidence"] for row in controller["controlling_intervals"]} if controller else set()
        if "source_absolute_release" in kinds:
            return "absorbed_by_scheduled_user_arrival"
        return "absorbed_by_parallel_path"
    if bypass_lag == 0:
        return "tied_parallel_path"
    return "on_controlling_path"


def controlling_branch(nodes, children, tail, dispatch, key, sink):
    """Name the first join on the strongest path at which another gate wins."""
    if key not in tail:
        return None
    while key != sink:
        continuations = [(child, edge) for child, edge in children[key] if child in tail]
        child, edge = max(continuations, key=lambda pair: (
            pair[1].lag_ns + dispatch[pair[0]] + nodes[pair[0]].duration_ns + tail[pair[0]], pair[0]))
        arrives = nodes[key].end_ns + edge.lag_ns
        alternatives = [(nodes[other.predecessor].end_ns + other.lag_ns, other.predecessor, other.evidence)
                        for other in nodes[child].depends_on if other.predecessor != key]
        if alternatives:
            latest = max(when for when, _, _ in alternatives)
            if latest >= arrives:
                winners = sorted((predecessor, evidence) for when, predecessor, evidence in alternatives if when == latest)
                return {"join": child, "controlling_intervals": [
                    {"key": predecessor, "kind": nodes[predecessor].kind, "evidence": evidence}
                    for predecessor, evidence in winners],
                    "arrival_gap_ns": latest - arrives}
        key = child
    return None
