"""CPU regressions for snapshot projection, replay instrumentation and mechanism audit."""
import ast
from collections import deque
from concurrent.futures import Future
from contextlib import contextmanager
from functools import wraps
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Lock, Thread
import json
import time
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import call, patch

import run

from assemble import ORIGINS, REPLAY_ENV, digest, write_json
from evidence import (mixed_graph_witnesses, DRAIN, audit, compare, host_pairs, joined_numerics, paired_forwards,
                      replay_gpu_trace, triton_replay_changes, verify_replay_arrivals)
from run import model_file_identity, model_mounts, triton_artifacts
from workload import dispatch_replay, token_hash, validate_replay


def launcher_routes(root):
    """Run the CLI through preflight identity checks with a signature-checked worker stand-in."""
    root.mkdir()
    model = root / "model"
    model.mkdir()
    (model / "config.json").write_bytes((run.HERE / "config/qwen35-122b.json").read_bytes())
    index = model / "model.safetensors.index.json"
    index.write_text("{}")
    profile = run.read_json(run.DEFAULT_PROFILE)
    devices = [{"uuid": f"GPU-{i}", "pci": str(i)} for i in range(8)]
    info = {"pass": True, "profile": profile, "model": {"model_path": str(model), "index_sha256": digest(index)},
            "bundle_source": "source", "cpu_affinity": [0], "port": 32962, "runtime_env": None,
            "image_id": "image", "devices": devices, "ssd": {"mount": "nvme"}}
    (root / "preflight").mkdir()
    write_json(root / "preflight/preflight.json", info)
    for arm in ORIGINS:
        (root / arm).mkdir()
        write_json(root / arm / "audit.json", {"pass": True})
    wire = run.HERE / "examples/causal.json"

    def invoke(action, *extra):
        argv = ["run.py", action, "--model", str(model), "--out", str(root), *extra]
        with patch("sys.argv", argv):
            return run.main()

    with (patch.object(run, "release_signature", return_value="source"),
          patch.object(run, "host_cpu_ids", return_value=[0]),
          patch.object(run, "gpu_inventory", return_value=devices),
          patch.object(run, "command", side_effect=lambda exe, *args: "image" if exe == "docker" else "nvme"),
          patch.object(run, "start", autospec=True, return_value=True) as start):
        assert invoke("smoke") == 0
        args = start.call_args.args[0]
        assert start.call_args_list == [
            *(call(args, profile, info, arm) for arm in ORIGINS if arm != "full"),
            call(args, profile, info, "independent", independent=True),
            call(args, profile, info, "full", reference=root / "independent")]
        start.reset_mock()
        assert invoke("replay", "--workload", str(wire)) == 0
        args = start.call_args.args[0]
        assert start.call_args_list == [call(args, profile, info, arm + "-replay") for arm in ORIGINS]
        start.reset_mock()
        pilot = root / "pilot.json"
        write_json(pilot, short_pressure_fixture())
        (root / "strong-gg/audit.json").unlink()
        assert invoke("pressure", "--workload", str(pilot)) == 0
        pilot_args = start.call_args.args[0]
        assert pilot_args.arm == "strong-gg" and pilot_args.seconds is None
        start.assert_called_once_with(pilot_args, profile, info, "strong-gg-pressure-" + digest(pilot)[:12])
        start.reset_mock()
        for action, path in [("replay", pilot), ("pressure", wire)]:
            try:
                invoke(action, "--workload", str(path))
            except ValueError:
                pass
            else:
                raise AssertionError("pilot and formal replay were mixed")
        start.assert_not_called()
        assert invoke("serve", "--arm", "full") == 0
        start.assert_called_once_with(start.call_args.args[0], profile, info, "full-serve")
        start.reset_mock()
        start.return_value = False
        assert invoke("smoke", "--arm", "full") == 1
        start.assert_called_once_with(start.call_args.args[0], profile, info, "independent", independent=True)

    args.arm = "raw"
    with (patch.object(run, "check_port"), patch("run.shutil.disk_usage", return_value=NS(free=2**50))):
        try:
            run.start(args, profile, info, "raw")
        except FileExistsError:
            pass
        else:
            raise AssertionError("launcher reused an existing result directory")
    assert not (root / "raw/failure.json").exists()


def agentx_builder(root):
    from agentx_plan import build, scan, write_wire

    root.mkdir()
    source = root / "traces.jsonl"
    def call(t, duration, tail):
        return {"type":"n", "t":t, "api_time":duration, "model":"source",
                "in":260*64, "out":8, "hash_ids":[*range(259), tail]}

    def trace(name, requests):
        return dict(id=name, hash_id_scope="local", block_size=64, requests=requests)

    rows = [
        trace("fork", [call(0,1,600), call(1.5,4,601),
                       dict(type="subagent", agent_id="a", t=2, requests=[call(.2,2,602)]),
                       dict(type="subagent", agent_id="b", t=2.25, requests=[call(2.5,2,603)]),
                       call(6,1,604)]),
        trace("return", [call(0,.5,605), call(65,1,606)]),
        trace("peer", [call(0,.5,607), call(1,3,608)]),
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    plan = scan(source, 32768)
    low, pressure = build(source, plan, 16384, 1.)
    _, headroom = build(source, plan, 131072, 1.)
    assert pressure["pair_with_ordinary_above_pool_s"] > 0
    assert headroom["pair_with_ordinary_s"] == pressure["pair_with_ordinary_s"]
    assert headroom["pair_with_ordinary_above_pool_s"] == 0
    assert len(pressure["return_windows"]) == 1 and pressure["return_windows"][0]["gap_s"] == 64.5
    path = root / "replay.json"
    write_wire(path, low)
    wire = validate_replay(path.read_bytes(), {"context":32768})
    by_id = {row["id"]:row for row in wire}
    a, b = (by_id[key] for key in pressure["fork_reader_pairs"][0])
    assert a["after"][0]["at"] == b["after"][0]["at"] == "start"
    assert a["input_ids"][:16384] == b["input_ids"][:16384]
    assert a["input_ids"][-64:] != b["input_ids"][-64:]
    join, = (row for row in wire if row["join"])
    assert {edge["id"] for edge in join["after"]} == {a["id"], b["id"], a["after"][0]["id"]}
    assert all(edge["at"] == "end" and edge["delay_s"] == .5 for edge in join["after"])

    # A larger pool can need many simultaneous independent roots in the same causal window.
    from pressure import check_focus, slice_wire
    extra = [trace(f"peer-{i}", rows[2]["requests"]) for i in range(32)]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows + extra))
    plan = scan(source, 32768)
    peer = next(item for item in plan["suggested_plan"] if item["role"] == "peer")
    selected_sources = {item["trace"] for item in plan["suggested_plan"]}
    plan["suggested_plan"].extend(dict(peer, trace=item["id"]) for item in [rows[2], *extra]
                                  if item["id"] not in selected_sources)
    expanded, _ = build(source, plan, 131072, 1., pilot=True)
    assert len(expanded) == plan["candidates"]["fork"][0]["calls"] + 2 + 2 * (len(extra) + 1)
    wire = [dict(w, input_ids=[9]*256) for w, *_ in expanded]
    focus = check_focus(wire)
    wire[0]["pressure_request_limit"] = 1  # Old recorded policy no longer applies.
    cut = slice_wire(wire, focus, include=[r["id"] for r in wire])
    assert len(cut) == len(wire) and "pressure_request_limit" not in cut[0]


def snapshot_projection(root):
    repo = root / "hf"
    blobs, snapshot = repo / "blobs", repo / "snapshots" / "rev"
    blobs.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    weights = blobs / "chunk"
    weights.write_bytes(b"shard")
    name = "model-00001-of-00001.safetensors"
    (snapshot / name).symlink_to("../../blobs/chunk")
    files = {name: model_file_identity(snapshot / name)}
    mounts = model_mounts(snapshot, files, root / "projection")
    assert mounts == [(root / "projection", "/model", "readonly"), (weights, f"/model/{name}", "readonly")]
    assert (root / "projection" / name).stat().st_size == 0
    weights.write_bytes(b"other")
    try:
        model_mounts(snapshot, files, root / "projection")
    except ValueError:
        pass
    else:
        raise AssertionError("changed snapshot passed")


def replay_clock():
    data = [{"id": "seed", "input_ids": [1], "max_new_tokens": 1, "arrival_s": 0},
            {"id": "child", "input_ids": [2], "max_new_tokens": 1, "arrival_s": 1, "after": [{"id":"seed","at":"end","delay_s":0}]},
            {"id": "third", "input_ids": [3], "max_new_tokens": 1, "arrival_s": 2}]
    contract = validate_replay(json.dumps(data), {"context": 8})
    clock = [0]
    due = {}
    def send(name, prompt, new, salt):
        future = Future()
        due[future] = clock[0] + (5 if name == "seed" else 1)
        return future
    def wait_for(jobs, timeout, return_when):
        future = min(jobs, key=due.get)
        next_time = min(clock[0] + timeout, due[future])
        clock[0] = next_time
        done = {job for job in jobs if due[job] <= next_time}
        for job in done:
            job.set_result({"ended_mono_ns": int(due[job] * 1e9)})
        return done, set(jobs) - done
    outputs, offered, start = dispatch_replay(contract, send, monotonic=lambda: clock[0], await_any=wait_for)
    assert set(outputs) == {"seed", "child", "third"}
    assert {k: v["offered_s"] for k, v in offered.items()} == {"seed": 0, "third": 2, "child": 5}
    result = {name: {"start_mono_ns": int(w["offered_s"] * 1e9),
                     "ended_mono_ns": int((5 if name == "seed" else w["offered_s"] + 1) * 1e9)}
              for name, w in offered.items()}
    assert verify_replay_arrivals({"start_mono_s": start, "requests": offered}, contract, result) == [0, 0, 0]
    offered["child"]["offered_s"] = 2
    try:
        verify_replay_arrivals({"start_mono_s": start, "requests": offered}, contract, result)
    except ValueError:
        pass
    else:
        raise AssertionError("dependency offer before the producer finished passed")


def live_causal_replay(root):
    from workload import replay

    child_seen = Event()
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            rid = request["rid"]
            self.send_response(200)
            self.end_headers()
            row = {"meta_info": {"id": rid, "completion_tokens": 1}, "output_ids": [42]}
            self.wfile.write(("data: " + json.dumps(row) + "\n\n").encode())
            self.wfile.flush()
            if rid == "smoke-parent":
                assert child_seen.wait(2), "first-token child did not issue before parent completion"
            elif rid == "smoke-child":
                child_seen.set()
            self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *args):
            pass

    root.mkdir()
    wire = root / "wire.json"
    write_json(wire, [
        {"id": "parent", "arrival_s": 0, "input_ids": [1], "max_new_tokens": 1},
        {"id": "child", "arrival_s": 0, "input_ids": [1, 2], "max_new_tokens": 1,
         "after": [{"id": "parent", "at": "first_token", "delay_s": 0}]},
        {"id": "join", "arrival_s": 0, "input_ids": [1, 2, 3], "max_new_tokens": 1,
         "after": [{"id": "parent", "at": "end", "delay_s": 0},
                   {"id": "child", "at": "end", "delay_s": 0}]},
    ])
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result, _ = replay(root, server.server_port, {"context": 16}, wire, on_complete=lambda: None)
        finally:
            server.shutdown()
            thread.join()
    assert result["parent"]["first_mono_ns"] <= result["child"]["start_mono_ns"] < result["parent"]["ended_mono_ns"]
    assert result["join"]["start_mono_ns"] >= max(result[key]["ended_mono_ns"] for key in ("parent", "child"))


def short_pressure_fixture():
    from pressure import slice_wire

    def row(name, segment, *parents, gap=0):
        return dict(id=name, input_ids=[9]*256, max_new_tokens=1, arrival_s=0,
                    segment=segment, join=name=="join",
                    after=[dict(id=p, at="end", delay_s=gap) for p in parents])
    focus = dict(producer="donor", readers=["left", "right"], peer="peer", join="join",
                 return_seed="seed", revisit="return")
    all_rows = [row("seed","r"), row("donor","f"), row("left","f","donor"), row("right","f","donor"),
                row("peer","p"), row("join","f","left","right"), row("return","r","seed","join",gap=.01),
                row("unrelated","other")]
    selected = slice_wire(all_rows, focus)
    assert [r["id"] for r in selected] == [r["id"] for r in all_rows[:-1]]
    return selected


def pressure_probe(root):
    import pressure
    from subprocess import TimeoutExpired

    root.mkdir()
    profile = {"context": 512, "native_slots": 2048}
    write_json(root / "profile.json", profile)
    selected = short_pressure_fixture()
    wire = root / "pilot.json"
    write_json(wire, selected)
    ranks = {i: {"pid": 850+i, "rank":i} for i in range(8)}
    events = []
    for rank, rank_info in ranks.items():
        event = dict(pid=rank_info["pid"], tp_rank=rank, receipt_id=rank, node=1)
        events += [dict(event, event="tp2_native_restore_queued", rid="smoke-return", attempt_id=1,
                        kv_tokens=256, recurrent_source_refs=1, monotonic_ns=1),
                   dict(event, event="tp2_native_restore_h2d_ack", monotonic_ns=2)]
    events.append(dict(event="rev15_restore_deferred", reason="credits", rid="smoke-left", pid=850))
    trace = root / "host-compression.jsonl"
    def traces(rows):
        trace.write_text("".join(json.dumps(r)+"\n" for r in rows))
    traces(events)

    simultaneous = Barrier(3)
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            rid = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["rid"]
            self.send_response(200)
            self.end_headers()
            if rid in {"smoke-left","smoke-right","smoke-peer"}:
                simultaneous.wait(3)
                if rid != "smoke-peer":
                    time.sleep(.08)
            meta = dict(id=rid, completion_tokens=1)
            if rid == "smoke-return":
                meta.update(cached_tokens=256, cached_tokens_details={"host":256})
            self.wfile.write(("data: "+json.dumps(dict(meta_info=meta, output_ids=[42]))+"\n\ndata: [DONE]\n\n").encode())
        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1",0),Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with patch.object(pressure, "wait_drain", return_value={i: {} for i in ranks}):
                assert pressure.probe(root, server.server_port, wire, profile, ranks, None, alive=lambda: True)
        finally:
            server.shutdown()
            thread.join()
    result = run.read_json(root / "pressure.json")
    assert result["status"] == "qualified" and result["physical_drain"] and result["adopted_tiers"]["host"]
    assert result["peer_output_updates_during_readers"] == 1 and result["join_after_readers"]
    traces([r for r in events if r["pid"] != 857])
    assert pressure.assess(root, selected, ranks)["status"] == "insufficient_evidence"
    traces(events[:-1])
    assert pressure.assess(root, selected, ranks)["status"] == "insufficient_evidence"
    traces(events)
    write_json(root / "peer-progress.json", [])
    assert pressure.assess(root, selected, ranks)["status"] == "insufficient_evidence"
    limited = root / "timeout"
    limited.mkdir()
    with patch("pressure.subprocess.run", side_effect=TimeoutExpired("client", 1)):
        assert not pressure.probe(limited, 1, wire, profile, ranks, 1, alive=lambda: True)
    result = run.read_json(limited / "pressure.json")
    assert result["status"] == "time_limit" and not result["physical_drain"]


def triton_census(root):
    cache = root / "triton"
    cache.mkdir(parents=True)
    artifact = cache / "same.cubin"
    artifact.write_bytes(b"original")
    (cache / "removed.ptx").write_text("startup")
    a = triton_artifacts(root)
    replay_start = time.monotonic()
    artifact.write_bytes(b"changed!")
    (cache / "removed.ptx").unlink()
    last_response = time.monotonic_ns()
    b = triton_artifacts(root)
    (cache / "drain.cubin").write_bytes(b"late")
    c = triton_artifacts(root)
    changes = triton_replay_changes({"before_replay": a, "after_responses": b, "after_drain": c},
                                   replay_start, last_response)
    through = changes["through_response_census"]
    assert through["rewritten"] == ["same.cubin"] and through["removed"] == ["removed.ptx"]
    assert changes["after_response_census_through_drain"]["added"] == ["drain.cubin"]


def service_trace_hooks(path, *, full, replay):
    """Run the actual installed wrapper with fake backend and clock on CPU."""
    methods = ("_apply_cache_action", "evict_for_alloc", "_evict_device_next_node", "_evict_device_leaf", "_demote")
    old = lambda *args, **kwargs: None
    native = lambda *args, **kwargs: NS(can_run_cuda_graph=False)
    tree = type("Cache", (), dict.fromkeys(methods, old))
    scheduler = type("Scheduler", (), {"get_next_batch_to_run": old, "_add_request_to_queue": old})
    worker = type("TpModelWorker", (), {"forward_batch_generation": native})
    decode_windows, receipts = [], []

    @contextmanager
    def observe(ordinary):
        yield ["sample"]

    root = "sglang.srt."
    modules = {
        root + "managers.scheduler": {"Scheduler": scheduler},
        root + "managers.tp_worker": {"TpModelWorker": worker},
        root + "mem_cache": {"allocation": NS(alloc_paged_token_slots_extend=old),
                             "unified_radix_cache": NS(UnifiedRadixCache=tree)},
        "native_decode_page": {"observe_rebuilds": observe,
                               "graph_replayed": lambda pages, **kw: decode_windows.append(pages)},
        "resident": {"ACTIVE": {}},
        "osdi_tp8_live": {"mark_peer_frame": lambda *args: None, "wants_shared_witness": lambda: True, "is_shared_witness": lambda step: step == 2},
    }
    stubs = {name: ModuleType(name) for name in modules}
    for name, attrs in modules.items():
        vars(stubs[name]).update(attrs)
    parsed = ast.parse(path.read_text(), filename=str(path))
    functions = {node.name: node for node in parsed.body if isinstance(node, ast.FunctionDef)}
    parsed.body = [functions[name] for name in ("begin", "end", "install")]
    recorded = []
    clock = NS(cuda=NS(Event=lambda **kw: NS(record=recorded.append)))
    scope = dict(wraps=wraps, _anchor=object(), _TP8_NUMERICS=full and not replay, _TP8_REPLAY=replay,
                 time=time, torch=clock, _pending=deque(), _lock=Lock())
    exec(compile(parsed, str(path), "exec"), scope)
    codec_stream = object()
    scope["end"](scope["begin"](codec_stream), "encode", stream=codec_stream)
    assert recorded == ([] if replay else [codec_stream, codec_stream])
    assert len(scope["_pending"]) == (0 if replay else 1)
    scope["end"] = lambda event, kind, **kw: receipts.append((kind, kw))

    def mode(extend):
        return NS(is_extend=lambda: extend, is_decode=lambda: not extend)

    reqs = [NS(rid=rid, output_ids=[]) for rid in ("left", "right", "ordinary")]
    backend = NS(full_attn_backend=type("TritonAttnBackend", (), {})(),
                 linear_attn_backend=type("GDNAttnBackend", (), {})())
    runner = NS(attn_backend=backend, prefill_attention_backend_str="triton",
                decode_attention_backend_str="triton", decode_cuda_graph_runner=None)
    with patch.dict("sys.modules", stubs):
        scope["install"]()
        assert (tree._apply_cache_action is old) == replay and (scheduler._add_request_to_queue is old) == replay
        w = worker()
        w.model_runner = runner
        for step in (1, 2):
            w.forward_batch_generation(NS(reqs=reqs, forward_mode=mode(False), forward_iter=step))
        w.forward_batch_generation(NS(reqs=reqs, forward_mode=mode(True), forward_iter=3,
                                      extend_num_tokens=6, extend_lens=[1, 2, 3], decoding_reqs=[]))
    expected = ["prefill"] if replay else ["strict_triton_decode"] * (2 if full else 1) + ["prefill"]
    assert [kind for kind, _ in receipts] == expected
    assert decode_windows == ([["sample"]] if full and not replay else [])
    assert receipts[-1][1]["extend_tokens"] == 6


def single_owner_join():
    owner, peer = "smoke-pure-reader-0", "smoke-pure-peer-0"
    rids = [peer, owner]
    graph = dict(event="missing_suffix_decode_graph_replay", private_rids=[owner], rid=owner,
                 forward_iter=7, private_owner_count=1, unchanged_gdn_graph=True, layer_calls=12,
                 batch_size=2, graph_batch_size=2)
    gpu = dict(event="hq_cuda_interval", dense="TritonAttnBackend", operation="strict_triton_decode",
               forward_iter=7, graph_bs=2, used_graph=True, start_ns=1, end_ns=2, rids=rids)
    row = dict(event="tp8_native_peer_numerics", rid=owner, rids=rids, ordinary_rids=[peer], layer=3,
               passed=True, mismatched_bf16_words=[0], forward_iter=7, graph_batch_size=2)
    assert mixed_graph_witnesses([row, graph, gpu], 12) == ({(7, owner, tuple(rids), 2, 3): row}, [])
    for change in (dict(layer_calls=11), dict(forward_iter=8), dict(graph_batch_size=4)):
        assert not mixed_graph_witnesses([row, dict(graph, **change), gpu], 12)[0]
    for change in (dict(private_owner_count=2), dict(graph_batch_size=9)):
        assert mixed_graph_witnesses([row, dict(graph, **change), gpu], 12)[1]
    assert mixed_graph_witnesses([dict(row, mismatched_bf16_words=[1]), graph, gpu], 12)[1]
    assert not mixed_graph_witnesses([row, graph, dict(gpu, rids=rids[::-1])], 12)[0]


def ranking_and_join():
    base = dict(event="tp2_native_restore_queued", node=9, receipt_id=99, monotonic_ns=1,
                rid="match", attempt_id=1, kv_tokens=256, recurrent_source_refs=1)
    ack = dict(event="tp2_native_restore_h2d_ack", node=9, receipt_id=99, monotonic_ns=2)
    assert host_pairs([ack, base]) == set()
    assert host_pairs([base, dict(ack, node=10)]) == set()
    assert host_pairs([base, ack, dict(base, rid="reused_id", monotonic_ns=3)]) == {("match", 1, 256)}
    readers = ["left", "right"]
    batch = dict(event="missing_suffix_strict_multi_forward", phase="decode", shared_rows=2, ordinary_rows=1,
                 host_expanded_pages=32, private_rids=readers, step=9, forward_iter=12)
    gpu = dict(event="hq_cuda_interval", operation="strict_triton_decode", dense="TritonAttnBackend",
               forward_iter=12, start_ns=1, end_ns=2, rids=[*readers, "ordinary"])
    numeric = dict(event="tp8_shared_row_numerics", passed=True, forward_iter=12, layer=3,
                   begin=0, end=32, readers=readers)
    both = [batch, gpu, dict(numeric, rid="left"), dict(numeric, rid="right")]
    assert len(joined_numerics(both, paired_forwards(both))) == 1
    stale = [*both[:-1], dict(numeric, rid="right", forward_iter=13)]
    assert joined_numerics(stale, paired_forwards(stale)) == {}
    unrelated = [*both[:-1], dict(numeric, rid="right", begin=32, end=64)]
    assert joined_numerics(unrelated, paired_forwards(unrelated)) == {}
    reports = {i: {"pid": 400 + i} for i in range(8)}
    extend = dict(gpu, operation="prefill", rids=["left", "decode"], extend_lens=[256, 1],
                  extend_tokens=257, decoding_rids=["decode"], linear="GDNAttnBackend")
    gpu_rows = [dict(extend, pid=400 + i, tp_rank=i) for i in reports]
    contract = {"a": {"rid": "left", "prompt_tokens": 256}}
    receipt = replay_gpu_trace(gpu_rows, reports, contract)
    assert receipt["pass"] and receipt["requests"]["left"]["prefill_input_tokens"] == 256
    assert not replay_gpu_trace(gpu_rows[:-1], reports, contract)["pass"]
    assert not replay_gpu_trace([dict(r, extend_lens=[9999, 1], extend_tokens=0) for r in gpu_rows],
                                reports, contract)["pass"]
    assert not replay_gpu_trace([*gpu_rows[:-1], dict(gpu_rows[-1], rids=["left", "other"],
                                                     decoding_rids=["other"])], reports, contract)["pass"]


def adoption_audit(run):
    (run / "sse").mkdir(parents=True)
    contracts, outputs, snapshots, trace = {}, {}, {}, []
    for name, tier in [("host-return", "host"), ("ssd-return", "storage")]:
        rid = f"smoke-{name}"
        sse = run / "sse" / f"{name}.sse"
        sse.write_text("data: " + json.dumps({"meta_info": {"id": rid, "completion_tokens": 1,
                       "cached_tokens": 256, "cached_tokens_details": {tier: 256}},
                       "output_ids": [12]}) + "\n\ndata: [DONE]\n\n")
        contracts[name] = {"rid": rid, "max_new_tokens": 1, "cache_expectation": {"tier": tier, "min_tokens": 256}}
        outputs[name] = {"tokens": [12], "sse_sha256": digest(sse), "cache_tokens": {tier: 256, "total": 256},
                         "ended_ns": 9_000_000_000}
    write_json(run / "requests.json", contracts)
    write_json(run / "outputs.json", outputs)
    write_json(run / "mounts.json", {"arm": "strong-gg", "independent": False})
    write_json(run / "profile.json", {"hbm_headroom_mib_per_rank": 1, "ssd_gib": 48})
    for rank in range(8):
        pid = 200 + rank
        write_json(run / f"rank-{rank}-ready.json", dict(rank=rank, tp_size=8, pid=pid))
        snapshots[rank] = dict(pid=pid, tp_rank=rank, time_unix=11, components={
            k: dict(applicable=k != "ssd_cleaner_active" or rank == 0, known=True, count=0) for k in DRAIN
        }, hbm=dict(peak_allocated_bytes=2**20, peak_reserved_bytes=2**21, free_bytes=2**22, total_bytes=2**23))
        def row(event, **kwargs):
            trace.append(dict(event=event, pid=pid, tp_rank=rank, **kwargs))
        row("osdi_tp_storage_ssd_verified", key_suffix=f"_model_{rank}_8", cleaner_owner=(rank == 0),
            component_key_examples=[f"key-{rank}-{k}" for k in ("k", "v", "temporal", "conv")])
        # Early registration is normal: certify the four sealed component
        # owners and real final ACK, without a supplemental-registration event.
        row("rev9_backup_submitted", sequence=0, time_unix=1)
        owner=dict(action_attempt_id=1, intent_id=1, node_id=2, route="default", frames=4, staging_bytes=64)
        row("osdi_placement_ticket_owners", sequence=0, owners=[owner], time_unix=2)
        for i, component in enumerate(("k", "v", "temporal", "conv")):
            fields=dict(sequence=0, frame_key=[pid,i], frame_generation=0, component=component,
                        raw_bytes=64, staging_bytes=16, **{k:owner[k] for k in ("action_attempt_id","intent_id","node_id","route")})
            for event, stamp in [("rev15_frame_enqueued",3),("rev15_frame_captured",4),("rev15_frame_sealed",5)]:
                row(event, time_unix=stamp, **fields)
        row("rev15_ticket_capture_complete", sequence=0, frames=4, time_unix=5)
        row("rev15_ticket_seal_complete", sequence=0, frames=4, time_unix=6)
        row("rev15_native_write_ack", ack_id=2, time_unix=7)
        row("osdi_frontier_step")
        row("tp2_native_restore_queued", rid="smoke-host-return", attempt_id=2, node=5, receipt_id=pid,
            kv_tokens=256, recurrent_source_refs=1, monotonic_ns=1)
        row("tp2_native_restore_h2d_ack", node=5, receipt_id=pid, monotonic_ns=2)
        row("tp2_ssd_native_host_commit", rid="smoke-ssd-return", attempt_id=2, loaded_start=0,
            loaded_tokens=256, logical_keys_sha256="same", synchronized_aux_hits={"mamba": 1})
        row("tp2_ssd_native_span_taken", rid="smoke-ssd-return", attempt_id=2, loaded_start=0, loaded_tokens=256)
        row("rev18_ssd_measure", allocated_bytes=4096)
        row("timing_issue", where="first_probe")
    write_json(run / "physical-drain.json", {"after": 10, "ranks": snapshots})
    def publish(events):
        (run / "host-compression.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events))
    publish(trace)
    assert audit(run)["pass"]
    write_json(run / "command.json", {"env": {"OSDI_PREFETCH_TIMING": "early"}})
    assert not audit(run)["pass"], "late trace must not qualify early Strong-GG"
    publish([dict(row, where="enqueue") if row["event"] == "timing_issue" else row for row in trace])
    assert audit(run)["pass"]
    write_json(run / "command.json", {"env": {"OSDI_PREFETCH_TIMING": "late"}})
    publish(trace)
    # Missing a component, changing its generation, or accepting an early ACK
    # must fail even though a registration counter could still be positive.
    publish([row for row in trace if not (row["tp_rank"] == 7 and row["event"] == "rev15_frame_sealed" and row.get("component") == "conv")])
    assert not audit(run)["pass"]
    publish([dict(row, frame_generation=1) if row["tp_rank"] == 7 and row["event"] == "rev15_frame_sealed" and row.get("component") == "conv" else row for row in trace])
    assert not audit(run)["pass"]
    publish([dict(row, time_unix=2) if row["tp_rank"] == 7 and row["event"] == "rev15_native_write_ack" else row for row in trace])
    assert not audit(run)["pass"]
    publish([row for row in trace if (row["tp_rank"], row["event"]) != (7, "tp2_ssd_native_span_taken")])
    missed = audit(run)
    assert not missed["pass"] and missed["ranks"][7]["ssd_adoption"]["status"] == "未触发"
    publish(trace)
    sse = run / "sse/ssd-return.sse"
    content = sse.read_text()
    sse.write_text(content.replace('"storage": 256', '"storage": 0'))
    outputs["ssd-return"].update(cache_tokens={"storage": 0, "total": 256}, sse_sha256=digest(sse))
    write_json(run / "outputs.json", outputs)
    assert not audit(run)["pass"], "SSD token adoption reported without serving-time storage credit"


def replay_audit(root):
    for arm in ORIGINS:
        (root / arm).mkdir(parents=True)
        write_json(root / arm / "audit.json", {"pass": True})
    wire = root / "wire.json"
    write_json(wire, [{"id": "only", "input_ids": [42], "max_new_tokens": 1, "arrival_s": 4}])
    receipt = {"rid": "smoke-only", "prompt_tokens": 1, "input_sha256": token_hash([42]),
               "max_new_tokens": 1, "salt": "osdi122b-replay"}
    arrivals = {"start_mono_s": 100, "requests": {"only": {"planned_s": 4, "offered_s": 4}}}
    for arm in ORIGINS:
        lane = root / f"{arm}-replay"
        (lane / "sse").mkdir(parents=True)
        sse = lane / "sse/only.sse"
        sse.write_text('data: {"meta_info":{"id":"smoke-only","completion_tokens":1},"output_ids":[12]}\n'
                       'data: [DONE]\n')
        write_json(lane / "workload.json", {"sha256": digest(wire)})
        write_json(lane / "requests.json", {"only": receipt})
        write_json(lane / "outputs.json", {"only": {
            "tokens": [12], "cache_tokens": {"total": 0}, "sse_sha256": digest(sse),
            "start_mono_ns": 104_000_000_000, "first_mono_ns": 105_000_000_000,
            "ended_mono_ns": 106_000_000_000, "ended_ns": 100_000_000_000,
        }})
        write_json(lane / "profile.json", {"context": 16, "ssd_gib": 48, "hbm_headroom_mib_per_rank": 1})
        write_json(lane / "launch.json", {"preflight": "same"})
        write_json(lane / "command.json", {"env": {**REPLAY_ENV, "TRITON_CACHE_DIR": "/run/osdi/triton"}})
        write_json(lane / "replay-arrivals.json", arrivals)
        write_json(lane / "triton-replay.json", {
            key: {"files": {}, "unstable": [], "started_mono_ns": ns, "ended_mono_ns": ns}
            for key, ns in zip(("before_replay", "after_responses", "after_drain"),
                               (99_000_000_000, 107_000_000_000, 109_000_000_000))})
        hbm = dict(peak_allocated_bytes=2**20, peak_reserved_bytes=2**21, free_bytes=2**22, total_bytes=2**23)
        snaps, events = {}, []
        for rank in range(8):
            pid = 800 + rank
            write_json(lane / f"rank-{rank}-ready.json", {"pid": pid, "rank": rank, "tp_size": 8})
            snaps[rank] = {"pid": pid, "tp_rank": rank, "time_unix": 110, "hbm": hbm, "components": {
                k: dict(applicable=k != "ssd_cleaner_active" or rank == 0, known=True, count=0) for k in DRAIN}}
            events.append(dict(event="hq_cuda_interval", operation="prefill", pid=pid, tp_rank=rank,
                               dense="TritonAttnBackend", linear="GDNAttnBackend", forward_iter=18,
                               start_ns=1, end_ns=1_000_001, rids=["smoke-only"], extend_lens=[1],
                               extend_tokens=1, decoding_rids=[]))
        write_json(lane / "physical-drain.json", {"after": 100, "ranks": snaps})
        (lane / "host-compression.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events))
        (lane / "rev18-ssd.jsonl").write_text('{"event":"rev18_ssd_measure","allocated_bytes":4096}\n')
    result = compare(root, wire)
    assert result["pass"] and result["steady_state_verified"] is False
    write_json(root / "raw-replay/triton-seed.json", {"policy": "compiler-only"})
    try:
        compare(root, wire)
    except ValueError:
        pass
    else:
        raise AssertionError("mixed cold/seeded replay accepted")
    (root / "raw-replay/triton-seed.json").unlink()
    weak = root / "full-replay"
    launch_env = {"env": {**REPLAY_ENV, "TRITON_CACHE_DIR": "/run/osdi/triton"}}
    launch_env["env"]["OSDI_TP_STORAGE_PROFILE_VOTES"] = "1"
    write_json(weak / "command.json", launch_env)
    try:
        compare(root, wire)
    except ValueError:
        pass
    else:
        raise AssertionError("inconsistent replay instrumentation passed")
    launch_env["env"].update(REPLAY_ENV)
    write_json(weak / "command.json", launch_env)
    trace = weak / "host-compression.jsonl"
    trace.write_text("".join(trace.read_text().splitlines(keepends=True)[:-1]))
    assert not compare(root, wire)["pass"]
    write_json(weak / "replay-arrivals.json", {"start_mono_s": 100,
                                             "requests": {"only": {"planned_s": -1, "offered_s": -1000}}})
    try:
        compare(root, wire)
    except ValueError:
        pass
    else:
        raise AssertionError("forged arrival passed the replay comparison")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="osdi122b-review-") as temp:
        root = Path(temp).resolve()
        launcher_routes(root / "launcher")
        snapshot_projection(root)
        replay_clock()
        live_causal_replay(root / "live-replay")
        agentx_builder(root / "agentx")
        pressure_probe(root / "probe")
        triton_census(root / "census")
        single_owner_join()
        ranking_and_join()
        adoption_audit(root / "audit")
        replay_audit(root / "replay")
    print("PASS launcher routes, snapshot projection, open-loop replay clock, Triton census, GPU receipts and mechanism audit")
