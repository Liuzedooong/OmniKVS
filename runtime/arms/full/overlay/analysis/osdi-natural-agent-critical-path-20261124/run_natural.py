"""Serve the five-root FreeInference DAG on the sealed strong Native worker."""

import argparse
import asyncio
from collections import defaultdict, deque
from contextlib import ExitStack
import fcntl
import gzip
import hashlib
import heapq
import inspect
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = HERE.parent / "osdi-agent-resident-service-20261123"
PREVIOUS_NATIVE = PREVIOUS / "freeinference" / "grid-fi-native-v1"
MILLISECOND = 10**6
SECOND = 10**9
CONTEXT = 262144
CAP = 393216
ELIGIBLE_TARGETS = 337
MAX_REQUEST_SECONDS = 3600
IDLE_JUMP_MIN_NS = 600 * SECOND


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def load(contract_path):
    raw = contract_path.read_bytes()
    spec, digest = json.loads(raw), sha(raw)
    validated = read(contract_path.with_name("cpu-validation.json"))
    require(validated["contract_sha256"] == digest and
            validated["wire_set_sha256"] == spec["wire_set_sha256"], "contract validation fingerprint drift")
    return spec, digest


def graph(spec):
    union = spec["union"]
    origin_ms, offsets = union["source_origin_ms"], union["root_release_offsets_ms"]
    roots = spec["roots"]
    require(len(roots) == 5 and offsets.keys() == roots.keys()
            and origin_ms == min(r["source_start_ms"] for r in roots.values()), "invalid five-root source origin")
    nodes, owner, next_nodes = {}, {}, defaultdict(list)
    for root, item in roots.items():
        require(offsets[root] == item["source_start_ms"] - origin_ms
                and item["source_end_ms"] - item["source_start_ms"] == item["source_span_ms"],
                "root source span drift " + root)
        require(sum(n["kind"] == "root_terminal" for n in item["nodes"]) == 1, "wrong root terminals " + root)
        for node in item["nodes"]:
            key = node["id"]
            require(key == node["key"] and re.fullmatch(r"[a-z0-9-]+", key) and key not in nodes,
                    "invalid or duplicate node " + key)
            require(node["kind"] in ("target", "external", "root_terminal")
                    and item["source_start_ms"] <= node["source_start_ms"]
                    <= node["source_end_ms"] <= item["source_end_ms"], "invalid source node " + key)
            nodes[key], owner[key] = node, root
        terminal = nodes[item["terminal_id"]]
        require(owner[terminal["id"]] == root and terminal["kind"] == "root_terminal"
                and terminal["source_start_ms"] == terminal["source_end_ms"] == item["source_end_ms"],
                "root terminal does not match source " + root)
    counts = {}
    for key, node in nodes.items():
        root = owner[key]
        due = roots[root]["source_start_ms"]
        floor = node.get("absolute_floor_ms")
        if floor is not None:
            due = max(due, floor)
        parents = set()
        for edge in node["deps"]:
            parent, lag = edge["id"], edge["lag_ms"]
            require(parent in nodes and owner[parent] == root and parent not in parents and lag >= 0,
                    "invalid dependency for " + key)
            parents.add(parent)
            due = max(due, nodes[parent]["source_end_ms"] + lag)
            next_nodes[parent].append(key)
        counts[key] = len(parents)
        require(due == node["source_start_ms"], "causal source roundtrip mismatch for " + key)
    initial = deque(k for k in nodes if not counts[k])
    pending = counts.copy()
    seen = set()
    while initial:
        key = initial.popleft()
        seen.add(key)
        for child in next_nodes[key]:
            pending[child] -= 1
            if pending[child] == 0:
                initial.append(child)
    require(len(seen) == len(nodes), "cycle in release DAG")
    reached_terminal = set()
    for root in roots.values():
        upstream = [root["terminal_id"]]
        while upstream:
            key = upstream.pop()
            if key not in reached_terminal:
                reached_terminal.add(key)
                upstream.extend(edge["id"] for edge in nodes[key]["deps"])
    require(reached_terminal == seen, "a call does not close through its root terminal")
    return roots, nodes, owner, next_nodes, counts


def wire_rows(spec, checked_graph, contract_path, token_sha, *, keep_bodies):
    _, nodes, owner, _, _ = checked_graph
    rows, bodies = {}, {}
    for key, node in nodes.items():
        if node["kind"] != "target":
            continue
        raw = gzip.decompress((contract_path.parent / "wire" / (key + ".json.gz")).read_bytes())
        payload = json.loads(raw)
        ids = payload["input_ids"]
        require(payload["rid"] == node["rid"] and payload["stream"] is True
                and payload["sampling_params"] == dict(temperature=0, ignore_eos=True,
                                                       max_new_tokens=node["output"])
                and node["input"] == node["input_tokens"] == len(ids)
                and len(ids) + node["output"] <= CONTEXT and node["output"] > 0
                and node["payload_sha256"] == sha(raw) and node["input_ids_sha256"] == token_sha(ids),
                "incorrect frozen target wire " + key)
        rows[key] = dict(node, root=owner[key], turn=node["source_step"])
        if keep_bodies:
            bodies[key] = raw
    manifest = [[k, n["payload_sha256"], n["input_ids_sha256"]] for k, n in sorted(rows.items())]
    require(len(rows) == len({n["rid"] for n in rows.values()}) == ELIGIBLE_TARGETS
            and sha(canonical(manifest)) == spec["wire_set_sha256"], "target count or wire-set fingerprint drift")
    return rows, bodies


async def probe_transport(weka, out):
    probe = out / "cpu-transport-probe"
    probe.mkdir()
    sealed = PREVIOUS_NATIVE / "sse-probe"
    reference = read(sealed / "schema.json")
    response = (sealed / "schema.sse").read_bytes()
    ids = [10101, 19001, 20356, 17002]
    payload = dict(rid=reference["rid"], input_ids=ids, stream=True,
                   sampling_params=dict(temperature=0, ignore_eos=True, max_new_tokens=8))
    body = weka.base.canonical(payload)
    row = dict(key="schema", rid=reference["rid"], output=8, input_tokens=len(ids),
               payload_sha256=sha(body), input_ids_sha256=weka.base.token_sha(ids))
    require(row["payload_sha256"] == reference["payload_sha256"]
            and sha(response) == reference["response_sha256"], "prior accepted transport probe drift")

    async def serve_one(reader, writer):
        try:
            header = (await reader.readuntil(b"\r\n\r\n")).decode()
            match = re.search(r"(?m)^Content-Length: (\d+)\r$", header)
            require(header.startswith("POST /generate HTTP/1.1\r\n") and match is not None
                    and await reader.readexactly(int(match.group(1))) == body,
                    "local transport probe request mismatch")
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                         b"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n")
            for piece in response.splitlines(keepends=True):
                if piece:
                    writer.write(f"{len(piece):x}\r\n".encode() + piece + b"\r\n")
            writer.write(b"0\r\n\r\n")
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    transport = {}
    timeline = weka.Timeline(probe)
    try:
        async with await asyncio.start_server(serve_one, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            receipt = await asyncio.wait_for(weka.send(probe, port, row, body, timeline, transport=transport), 15)
    finally:
        timeline.close()
    require(transport["http_status"] == 200 and transport["wire"]["wire_drain_complete"]
            and receipt["response_sha256"] == reference["response_sha256"]
            and receipt["output_sha256"] == reference["output_sha256"],
            "sealed SSE transport dispatch drift")
    write(probe / "pass.json", dict(status="CPU_HTTP_TRANSPORT_PASS", http_status=transport["http_status"],
                                    reference=str(sealed), output_sha256=receipt["output_sha256"],
                                    response_sha256=receipt["response_sha256"]))


def next_target_due(future, nodes, done, remaining, next_nodes, initial, ready_at):
    queue = list(future)
    finished, unsatisfied = done.copy(), remaining.copy()
    while queue:
        due, stage, key = heapq.heappop(queue)
        if stage == 0:
            for child in initial[key]:
                heapq.heappush(queue, (ready_at(child, finished), 2, child))
        elif stage == 1:
            finished[key] = due
            for child in next_nodes[key]:
                unsatisfied[child] -= 1
                if not unsatisfied[child]:
                    heapq.heappush(queue, (ready_at(child, finished), 2, child))
        elif nodes[key]["kind"] == "target":
            return due
        else:
            duration = (nodes[key]["source_end_ms"] - nodes[key]["source_start_ms"]) * MILLISECOND
            heapq.heappush(queue, (due + duration, 1, key))
    return None


def physical_idle(weka, run, *, needs_future_targets):
    base = weka.base
    after = time.time()
    quiescence = base.quiescence(run, after, 30)
    while time.time() < after + 35:
        snapshots = base.tail_lines(run / "host-compression.jsonl", 1024**2)
        idle = next((e for e in reversed(snapshots) if e.get("event") == "osdi_natural_native_idle"
                     and e["pid"] == quiescence["pid"] and e["time_unix"] >= after), None)
        if idle is not None:
            break
        time.sleep(.25)
    else:
        raise TimeoutError("fresh scheduler idle receipt missing")
    proof = dict(quiescence=quiescence, scheduler_idle=idle)
    if needs_future_targets:
        name = f"{base.HERE.name}-{run.name}"
        used = int(base.command("docker", "exec", name, "du", "--summarize", "--one-file-system",
                                "--block-size=1", "--", "/ssd/cache").split()[0])
        high = 40 * 1024**3
        require(idle["cache_type"] == "UnifiedRadixCache" and idle["physical_cache_ttl"] is None,
                "wall-time aging state is not qualified")
        require(used < high, "SSD cleaner may still change future residency")
        proof.update(ssd_allocated_bytes=used, ssd_high_bytes=high)
    return proof


async def replay(weka, run, port, spec, digest, checked_graph, rows, bodies):
    roots, nodes, owner, next_nodes, counts = checked_graph
    unsatisfied = counts.copy()
    union = spec["union"]
    source_origin = union["source_origin_ms"]
    out = run / "sessions"
    out.mkdir()
    timeline = weka.Timeline(out)
    clock = time.monotonic_ns()
    offers, results, completion, pending = {}, {}, {}, {}
    future = []
    target_count = 0
    last_idle_check = -1
    shift = 0
    analytical = None
    tail = False
    tail_from = None
    jump_receipts = []

    def schedule(due, stage, key):
        # Finish before release at the same world time, and offer before all nodes.
        heapq.heappush(future, (due, stage, key))

    def ready_at(key, finished):
        node = nodes[key]
        dates = [offers[owner[key]]]
        dates.extend(finished[e["id"]] + e["lag_ms"] * MILLISECOND for e in node["deps"])
        floor = node.get("absolute_floor_ms")
        if floor is not None:
            dates.append(clock + (floor - source_origin) * MILLISECOND)
        return max(dates)

    def complete(key, done, *, receipt=None):
        node = nodes[key]
        root = owner[key]
        completion[key] = done
        timeline.emit("node_terminal", key=key, root=root, kind=node["kind"], logical_ns=done,
                      clock_mode=analytical or "real_time", clock_shift_ns=shift,
                      end_monotonic_ns=None if receipt is None else receipt["end_monotonic_ns"],
                      source_end_ms=node["source_end_ms"])
        for child in next_nodes[key]:
            unsatisfied[child] -= 1
            if unsatisfied[child] == 0:
                schedule(ready_at(child, completion), 2, child)
        if node["kind"] == "root_terminal":
            root_row = roots[root]
            record = dict(root=root, offered_ns=offers[root], end_ns=done, completed=True,
                          source_span_ms=root_row["source_span_ms"],
                          logical_jct_ns=done - offers[root], nodes_planned=len(root_row["nodes"]),
                          analytical_terminal=tail)
            results[root] = record
            timeline.emit("root_terminal", **record)

    async def play_target(key):
        transport = {}
        try:
            record = await asyncio.wait_for(
                weka.send(out, port, rows[key], bodies[key], timeline, transport=transport),
                MAX_REQUEST_SECONDS,
            )
        except Exception as exc:
            timeline.emit("step_failed", key=key, rid=rows[key]["rid"], error=repr(exc),
                          output_tokens_seen=timeline.inflight.pop(key, 0), transport=transport)
            raise
        return record

    first = defaultdict(list)
    for key, count in counts.items():
        if count == 0:
            first[owner[key]].append(key)
    for root, offset in union["root_release_offsets_ms"].items():
        offers[root] = clock + offset * MILLISECOND
        schedule(offers[root], 0, root)
    timeline.emit("root_replay_start", clock_ns=clock, wall_origin_ns=time.time_ns(),
                  source_origin_ms=source_origin, contract_sha256=digest,
                  wire_set_sha256=spec["wire_set_sha256"], mode="five_root_natural_union",
                  clock_policy="live_target_deltas_and_quiescent_external_only_idle_gaps")
    try:
        while future or pending:
            for key, task in list(pending.items()):
                if task.done():
                    receipt = task.result()
                    del pending[key]
                    target_count += 1
                    complete(key, receipt["end_monotonic_ns"] + shift, receipt=receipt)
            now = time.monotonic_ns() + shift
            if future and analytical and not tail and future[0][1] == 2 and nodes[future[0][2]]["kind"] == "target":
                target_due = future[0][0]
                require(target_due == jump_receipts[-1]["to_logical_ns"], "analytical idle crossed planned target")
                previous_shift = shift
                shift = max(shift, target_due - time.monotonic_ns())
                timeline.emit("real_time_resume", logical_ns=time.monotonic_ns() + shift,
                              intended_target_logical_ns=target_due, prior_clock_shift_ns=previous_shift,
                              clock_shift_ns=shift, first_target_key=future[0][2])
                analytical = None
                continue
            if future and (analytical or future[0][0] <= now):
                due, stage, key = heapq.heappop(future)
                if stage == 0:
                    timeline.emit("root_offer", id=key, intended_monotonic_ns=due, logical_ns=due,
                                  clock_mode=analytical or "real_time", clock_shift_ns=shift,
                                  source_start_ms=roots[key]["source_start_ms"])
                    for initial in first[key]:
                        schedule(ready_at(initial, completion), 2, initial)
                    continue
                node = nodes[key]
                if stage == 1:
                    complete(key, due)
                    continue
                kind = node["kind"]
                start = due if analytical else max(due, now)
                timeline.emit("node_release", key=key, rid=node.get("rid"), kind=kind, root=owner[key],
                              due_ns=due, logical_ns=start, source_start_ms=node["source_start_ms"],
                              source_floor_ms=node.get("absolute_floor_ms"),
                              clock_mode=analytical or "real_time", clock_shift_ns=shift,
                              deps=[dict(e, predecessor_completion_ns=completion[e["id"]]) for e in node["deps"]])
                if kind == "target":
                    require(analytical is None, "target would start under analytical clock")
                    pending[key] = asyncio.create_task(play_target(key))
                else:
                    duration = (node["source_end_ms"] - node["source_start_ms"]) * MILLISECOND
                    schedule(start + duration, 1, key)
                # Let due target connections run before processing another release.
                if kind == "target":
                    await asyncio.sleep(0)
                continue
            if future and not pending and analytical is None and last_idle_check != target_count:
                projected = next_target_due(future, nodes, completion, unsatisfied, next_nodes, first, ready_at)
                tail = target_count == len(rows)
                if tail or (projected is not None and projected - now >= IDLE_JUMP_MIN_NS):
                    require(tail is (projected is None), "target completion and analytical boundary differ")
                    last_idle_check = target_count
                    try:
                        proof = await asyncio.to_thread(physical_idle, weka, run, needs_future_targets=not tail)
                    except (TimeoutError, ValueError) as exc:
                        if tail:
                            raise
                        timeline.emit("clock_jump_disqualified", logical_ns=time.monotonic_ns() + shift,
                                      projected_target_logical_ns=projected, error=str(exc))
                        continue
                    logical_now = time.monotonic_ns() + shift
                    if tail:
                        tail_from = logical_now
                        analytical = "analytical_external_tail"
                        timeline.emit("analytical_tail_start", logical_ns=logical_now, clock_shift_ns=shift,
                                      positive_http_terminals=target_count, physical_quiescence=proof,
                                      first_future_due_ns=future[0][0])
                    elif projected - logical_now >= IDLE_JUMP_MIN_NS:
                        analytical = "analytical_external_idle"
                        jump = dict(from_logical_ns=now, to_logical_ns=projected,
                                    prior_clock_shift_ns=shift, targets_completed=target_count,
                                    physical_quiescence=proof)
                        jump_receipts.append(jump)
                        timeline.emit("analytical_idle_start", **jump)
                    continue
            timeout = max(0, future[0][0] - now) / SECOND if future else None
            if pending:
                await asyncio.wait(pending.values(), timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            elif timeout is not None:
                await asyncio.sleep(timeout)
        require(len(completion) == len(nodes) and len(results) == len(roots) and target_count == len(rows),
                "incomplete natural DAG")
        actual_end = time.monotonic_ns()
        logical_end = max(r["end_ns"] for r in results.values())
        report = dict(roots=results, completed_nodes=len(completion), expected_nodes=len(nodes),
                      target_calls_completed=target_count, actual_end_ns=actual_end, clock_ns=clock,
                      logical_end_ns=logical_end, analytical_tail_start_ns=tail_from,
                      analytical_idle_intervals=jump_receipts, final_clock_shift_ns=shift,
                      elapsed_actual_s=(actual_end - clock) / SECOND, elapsed_logical_s=(logical_end - clock) / SECOND,
                      contract_sha256=digest, wire_set_sha256=spec["wire_set_sha256"])
        write(out / "task_results.json", report)
        timeline.emit("all_terminal", **report)
    finally:
        for task in pending.values():
            task.cancel()
        await asyncio.gather(*pending.values(), return_exceptions=True)
        timeline.close()


def install_native(name, weka, base, graph_arm, host, previous_profile):
    class NativeArm(graph_arm):
        def prepare(self, out, manifest, direct, port):
            new = super().prepare(out, manifest, direct, port)
            server = out / "server.sh"
            shell = host.patch_engine.replace(server.read_text(), "--context-length 196608 ",
                                               f"--context-length {CONTEXT} ")
            require("export GPU_TIMING=1\n" in shell and "--max-total-tokens 393216 " in shell
                    and "--prefill-attention-backend fa3 " in shell, "strong Native settings drift")
            src = Path(weka.__file__)
            obs = out / "launch-sources" / "bench" / "observability"
            observer = obs / "observe_weka.py"
            previous_observer = sha(observer.read_bytes())
            source = host.patch_engine.replace(observer.read_text(), "state = (outcome, req.cache_request_handle.attempt_id)",
                                               "committed = any(r is req for r in adder.can_run_list)\n"
                                               "    state = (outcome, req.cache_request_handle.attempt_id, committed)")
            source = host.patch_engine.replace(source, "decision=outcome, running_batch_size",
                                               "decision=outcome, committed=committed, running_batch_size")
            source = host.patch_engine.replace(
                source, "    if not (waiting or active or issued or chunk_rid in _RIDS):\n        return",
                "    if not (waiting or active or issued or chunk_rid in _RIDS):\n"
                "        from observe_native_capacity import sample_idle\n"
                "        sample_idle(scheduler)\n"
                "        return",
            )
            compile(source, str(observer), "exec")
            observer.write_text(source)
            capacity = obs / "observe_native_capacity.py"
            capacity.write_bytes((HERE / capacity.name).read_bytes())
            target = host.PACKAGE + host.PATHS["schedule_policy"]
            [old_mount] = [s for s in self.orig_mount(manifest, out, new, out / "mount-preview")
                           if s.endswith(target + ":ro")]
            policy_source = Path(old_mount.rsplit(":", 2)[0])
            policy_sha = sha(policy_source.read_bytes())
            policy = out / "launch-sources" / "natural-schedule-policy.py"
            source = host.patch_engine.replace(
                policy_source.read_text(), "        if not can_admit:\n            return AddReqResult.NO_TOKEN\n",
                "        from observe_native_capacity import prefill_budget as observe_natural_budget\n"
                "        observe_natural_budget(self, req, can_admit, total_tokens, extend_len,\n"
                "                               host_hit_length, swa_host_hit_length, chunk_tokens_limit)\n"
                "        if not can_admit:\n            return AddReqResult.NO_TOKEN\n",
            )
            compile(source, str(policy), "exec")
            policy.write_text(source)
            self.mappings["schedule_policy"] = old_mount, f"{policy}:{target}:ro"
            shell = host.patch_engine.replace(shell, policy_sha, sha(policy.read_bytes()))
            server.write_text(shell)
            variant_path = out / "variant.json"
            variant = read(variant_path)
            require(variant["delivery"] == "grid" and variant["incremental_streaming_output"],
                    "delivery or incremental mode drift")
            variant.update(weka_observation_sha256=sha(observer.read_bytes()),
                           weka_observation_before_sha256=previous_observer,
                           native_prior_policy_sha256=policy_sha, native_policy_sha256=sha(policy.read_bytes()),
                           native_capacity_observer_sha256=sha(capacity.read_bytes()),
                           native_context_tokens=CONTEXT, previous_production_profile_sha256=previous_profile,
                           weka_send_sha256=sha(src.read_bytes()))
            base.write(variant_path, variant)
            return new

    arm = NativeArm("native", 172032)
    arm.install(name)
    original_ready = base.ready

    def ready(out, container, port, uuid):
        original_ready(out, container, port, uuid)
        info = read(out / "server-info.json")
        require(info["context_length"] == CONTEXT and info["max_total_tokens"] == CAP
                and info["served_model_name"] == "Qwen/Qwen3.8-27B"
                and info["tp_size"] == info["pp_size"] == 1
                and info["max_running_requests"] == 64 and info["chunked_prefill_size"] == 4096
                and info["prefill_attention_backend"] == "fa3" and not info["disable_overlap_schedule"],
                "runtime Qwen or launch settings drift")
        actual = read(out / "ready.json")
        require(actual["admission"]["gpu_timing"] == "1" and actual["budget"]["budget_pass"]
                and actual["budget"]["mode"] == "GG", "runtime did not attest positive-timing GG")

    base.ready = ready
    return arm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--contract", type=Path, default=HERE / "contract.json")
    args = parser.parse_args()
    require(re.fullmatch(r"grid-natural-native-[a-z0-9-]+", args.name), "invalid run tag")
    out = HERE / args.name
    require(not out.exists(), "require fresh run directory")
    # The accepted FreeInference wrapper loads the current HTTP package before
    # the server launcher prepends its older, service-only fixture tree.
    sys.path.insert(0, str(ROOT / "bench"))
    from placement_workload import client as accepted_client
    sys.path.insert(0, str(PREVIOUS / "engine"))
    import run_host_arm as host
    from run_controlled import verify_stream_schema
    from run_graph_arm import GraphArm

    base, weka = host.base, host.weka
    source_receipt = read(PREVIOUS_NATIVE / "freeinference-contract.json")["replay_sources_sha256"]
    transport_sources = dict(
        weka_send=sha(Path(weka.__file__).read_bytes()),
        http_response=sha(Path(accepted_client.__file__).read_bytes()),
    )
    require(all(source_receipt[key] == value for key, value in transport_sources.items())
            and base.open_post is accepted_client.open_post and base.read_response is accepted_client.read_response
            and base.NativeSSE is accepted_client.NativeSSE, "accepted HTTP transport source mismatch")
    inspect.signature(base.read_response).bind(None, None, None, max_bytes=1, observed={})
    spec, digest = load(args.contract)
    checked_graph = graph(spec)
    rows, bodies = wire_rows(spec, checked_graph, args.contract, base.token_sha,
                             keep_bodies=not args.prepare_only)
    weka.RIDS = tuple(row["rid"] for row in rows.values())
    manifest_path = base.SOURCE / "manifest.json"
    manifest = read(manifest_path)
    config = manifest["config"]
    proof = weka.pinned.resolve()
    require(manifest["image"] == proof["image"] and manifest["gpu_uuid"] == proof["gpu_uuid"]
            and config["gpu_index"] == 0 and config["hbm_tokens"] == CAP and config["ssd_cap_gib"] == 48
            and (weka.SERVICE / "triton").is_dir(), "source/native resource mismatch")
    model_config = Path(manifest["model"]) / "config.json"
    text_config = read(model_config)["text_config"]
    require(text_config["max_position_embeddings"] == CONTEXT and text_config.get("rope_scaling") is None,
            "Qwen native context mismatch")
    previous_profile = PREVIOUS_NATIVE / "resident-profile.json"
    arm = install_native(args.name, weka, base, GraphArm, host, sha(previous_profile.read_bytes()))
    contract_receipt = dict(
        mode="five_root_natural_union", contract_sha256=digest, wire_set_sha256=spec["wire_set_sha256"],
        source_sha256=spec["source_sha256"], input_contract=str(args.contract.resolve()), target_calls=len(rows),
        source_manifest_sha256=sha(manifest_path.read_bytes()), model_config_sha256=sha(model_config.read_bytes()),
        previous_context_tokens=196608, native_context_tokens=CONTEXT, native_cap_tokens=CAP,
        gpu_uuid=manifest["gpu_uuid"], image=manifest["image"], python="/work/env/sglang/bin/python",
        container=f"{base.HERE.name}-{out.name}", port=weka.PORT,
        server_cpus=config["server_cpus"], numa_node=config["numa_node"],
        launcher_sha256=sha(Path(__file__).read_bytes()), weka_send_sha256=transport_sources["weka_send"],
        http_response_sha256=transport_sources["http_response"],
    )

    async def play(run, port, _):
        affinity = os.sched_getaffinity(0)
        os.sched_setaffinity(0, base.cpu_set("32-35"))
        try:
            write(run / "natural-contract.json", contract_receipt)
            await verify_stream_schema(run, port)
            await replay(weka, run, port, spec, digest, checked_graph, rows, bodies)
        finally:
            os.sched_setaffinity(0, affinity)

    base.replay = play
    if args.prepare_only:
        new = arm.prepare(out, manifest, True, weka.PORT)
        arm.mounts(manifest, out, new, out / "mount-preview")
        base.command("docker", "image", "inspect", "--format", "{{.Id}}", manifest["image"])
        write(out / "natural-contract.json", contract_receipt)
        asyncio.run(probe_transport(weka, out))
        print("CPU PREFLIGHT PASS", len(rows), flush=True)
        return
    signal.signal(signal.SIGTERM, base.interrupted)
    with ExitStack() as locks:
        for path in (ROOT / "bench/io.lock", ROOT / "rev12/gpu0.lock"):
            lock = locks.enter_context(path.open("a+"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for lock in base.lock_cpu_resources(SimpleNamespace(**config), ROOT):
            locks.enter_context(lock)
        base.inspect_gpu(manifest, weka.PORT)
        launch = HERE / f"{args.name}-launch.json"
        write(launch, dict(contract_receipt, pid=os.getpid(), cwd=os.getcwd(), command=sys.argv,
                           proc_start_ticks=Path("/proc/self/stat").read_text().split(") ")[1].split()[19],
                           log=str(HERE / f"{args.name}.log"),
                           audit=f"python3 -B audit_natural.py {out}",
                           started_wall_ns=time.time_ns(), run=str(out)))
        try:
            base.serve(out, manifest, rows, True, weka.PORT)
            require(read(out / "sessions" / "task_results.json")["target_calls_completed"] == len(rows),
                    "missing complete natural stream receipts")
            (out / "arm-drained").touch(exist_ok=False)
            write(HERE / f"{args.name}-terminal.json", dict(status="RUN_DRAINED", run=str(out)))
        except BaseException as exc:
            write(HERE / f"{args.name}-terminal.json", dict(status="FAIL_CLOSED", run=str(out), error=repr(exc)))
            raise


if __name__ == "__main__":
    main()
