"""Verify release receipts and classify actual replay intervals against each root."""
from collections import defaultdict, deque

from critical_path import Edge, Node, critical_path, require

MS = 10**6
USER_WAIT = "user_turn_gap"


def nodes_of(root):
    nodes = {node["id"]: node for node in root["nodes"]}
    require(len(nodes) == len(root["nodes"]), "duplicate frozen root node")
    return nodes


def replay_edges(spec, offer_id, source_start_ms, fixed_think=False):
    edges = []
    for dep in spec["deps"]:
        reason = dep["reason"]
        lag = dep["shadow_lag_ms"] if reason == USER_WAIT and fixed_think else dep["lag_ms"]
        edges.append(Edge(dep["id"], lag * MS, reason))
    floor = spec.get("absolute_floor_ms")
    if not edges or (floor is not None and not fixed_think):
        source_floor = (floor if floor is not None else spec["source_start_ms"]) - source_start_ms
        edges.append(Edge(offer_id, source_floor * MS, "source_absolute_release"))
    return tuple(edges)


def audit_graph(root_id, root, windows, planned_offer_ns, intervals):
    """Intervals use a common logical clock, identical to client monotonic until the tail."""
    source = nodes_of(root)
    terminal = root["terminal_id"]
    origin_id = root_id + ":offer"
    require(source.keys() == intervals.keys(), "workload coverage differs for root " + root_id)
    origin = Node(planned_offer_ns, planned_offer_ns, kind="root_offer")
    graph = {origin_id: origin}
    alternative = {origin_id: ()}
    for key, spec in source.items():
        stamp = intervals[key]
        kind = spec["kind"]
        edges = replay_edges(spec, origin_id, root["source_start_ms"])
        other_edges = replay_edges(spec, origin_id, root["source_start_ms"], fixed_think=True)
        graph[key] = Node(stamp["start_ns"], stamp["end_ns"], edges, kind)
        alternative[key] = other_edges
    for key, spec in source.items():
        node = graph[key]
        actual = intervals[key]
        require(actual["due_ns"] == max(graph[edge.predecessor].end_ns + edge.lag_ns for edge in node.depends_on),
                "observed scheduler due changed frozen release gate " + key)
        if spec["kind"] in ("external", "unsupported_target", "root_terminal"):
            require(node.duration_ns == (spec["source_end_ms"] - spec["source_start_ms"]) * MS,
                    "external/source-duration preservation mismatch " + key)
    result = critical_path(graph, origin_id, terminal)
    modeled = fixed_think_completion(graph, alternative, origin_id, terminal)
    turns = [(turn["source_start_ms"], turn["first_id"], turn["last_id"]) for turn in root["turns"]]
    turns.sort()
    require(turns, "missing frozen user-turn coverage " + root_id)
    turn_sinks = {}
    for index, (begin, first, end) in enumerate(turns):
        end_before = turns[index + 1][0] if index + 1 < len(turns) else float("inf")
        turn_sinks[(begin, end_before)] = (first, end)
    turn_paths = {}
    for key in windows:
        _, turn_end = next(pair for (begin, until), pair in turn_sinks.items()
                           if begin <= source[key]["source_start_ms"] < until)
        if turn_end in turn_paths:
            continue
        subgraph = upstream(graph, turn_end)
        end_key = turn_end + ":turn_end"
        end = graph[turn_end].end_ns
        subgraph[end_key] = Node(end, end, (Edge(turn_end),), "turn_terminal")
        turn_paths[turn_end] = critical_path(subgraph, origin_id, end_key)
    selected = {}
    for key in windows:
        _, relevant_end = next(pair for (begin, until), pair in turn_sinks.items()
                               if begin <= source[key]["source_start_ms"] < until)
        path = result["intervals"][key]
        within = turn_paths[relevant_end]["intervals"].get(key)
        selected[key] = {
            "root_completion_path": path,
            "within_current_turn_path": within,
            "current_turn_terminal_id": relevant_end,
            "classification_scope": "observed frozen replay DAG, including source-duration external intervals",
            "external_tool_parallelism_unknown": unresolved_parallel_tool(root, source, graph, key, path),
        }
    return {"observed_root_jct_ns": result["root_jct_ns"], "window_paths": selected,
            "fixed_think_sensitivity": {"classification": "offline_timing_model_not_service_pair",
                                        "modeled_root_jct_ns": modeled - planned_offer_ns},
            "external_source_duration_ns": sum(n.duration_ns for n in graph.values() if n.kind == "external"),
            "user_turns": [{"turn_index": turn["turn_index"], "first_id": turn["first_id"],
                            "last_id": turn["last_id"],
                            "observed_jct_ns": graph[turn["last_id"]].end_ns - planned_offer_ns
                                               - (turn["source_start_ms"] - root["source_start_ms"]) * MS}
                           for turn in root["turns"]],
            "root_terminal_ns": graph[terminal].end_ns}


def upstream(graph, ending):
    todo = [ending]
    result = {}
    while todo:
        key = todo.pop()
        if key in result:
            continue
        result[key] = graph[key]
        todo.extend(edge.predecessor for edge in result[key].depends_on)
    return result


def unresolved_parallel_tool(root, source, graph, key, path):
    for handoff in root["nested_handoffs"]:
        if (handoff["sibling_tools"] and key in upstream(graph, handoff["child_last_id"])
                and handoff["child_first_id"] in upstream(graph, key)):
            return {"join": handoff["continuation_id"], "reason": "sibling tool completion timing independently unknown"}
    controller = path["controller"]
    if not controller:
        return None
    specs = source.get(controller["join"], {})
    if any(edge["reason"] == "tool_result_gap" for edge in specs.get("deps", ())):
        return {"join": controller["join"], "reason": "gateway tool interval does not resolve individual tool completion"}
    return None


def fixed_think_completion(graph, alternative, origin, terminal):
    """Change only the user clock interpretation, reusing observed interval lengths."""
    children = defaultdict(list)
    waits = {}
    for key, edges in alternative.items():
        waits[key] = len(edges)
        for edge in edges:
            children[edge.predecessor].append(key)
    done = {origin: graph[origin].end_ns}
    queue = deque(children[origin])
    while queue:
        key = queue.popleft()
        waits[key] -= 1
        if waits[key] != 0:
            continue
        node = graph[key]
        original = max(graph[edge.predecessor].end_ns + edge.lag_ns for edge in node.depends_on)
        dispatch = node.start_ns - original
        due = max(done[edge.predecessor] + edge.lag_ns for edge in alternative[key])
        done[key] = due + dispatch + node.duration_ns
        queue.extend(children[key])
    require(len(done) == len(graph), "fixed-think sensitivity got incomplete dependencies")
    return done[terminal]
