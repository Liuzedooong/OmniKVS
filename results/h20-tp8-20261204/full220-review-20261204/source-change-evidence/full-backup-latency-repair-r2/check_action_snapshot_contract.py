"""CPU contract for a single-use identity handoff, using the actual native entry."""
import ast
import contextlib
import contextvars
import copy
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time
import types

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "source-h20-v04"
HELPER = "overlay/worker/launch-sources/tp2-storage/helper/tp2_storage.py"
CORE = "overlay/env/sglang/lib/python3.12/site-packages/sglang/srt/mem_cache/unified_radix_cache.py"
checks = []


def check(name, condition):
    assert condition, name
    checks.append(name)


class NotReady(RuntimeError):
    pass


stub = types.ModuleType("rev15_lifecycle")
stub.NotReady = NotReady
sys.modules[stub.__name__] = stub
timing = types.ModuleType("h20_timing")
events = []
timing.emit = lambda event, **kw: events.append(dict(event=event, **kw))
timing._context = lambda: {"observer_action_id": 7, "producer_rid": "cpu-contract"}
sys.modules[timing.__name__] = timing


def load_helper(path, candidate):
    names = {"endpoint", "transfer_shape"}
    if candidate:
        names |= {"_fresh_endpoint", "prepared_backup_endpoints"}
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    env = dict(hashlib=hashlib, struct=struct, time=time, os=os,
               contextmanager=contextlib.contextmanager,
               _BACKUP_ENDPOINT_PLAN=contextvars.ContextVar(str(path), default=None))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), env)
    return env


class Tensor:
    def __init__(self, values):
        self.values = values

    def __len__(self):
        return len(self.values)

    def numel(self):
        return len(self.values)


class Binding:
    def __init__(self):
        self.rows = {0: (None, [], None, None, False, None),
                     1: (0, [10, 20], "tenant", "salt", False, None),
                     2: (1, [30], "tenant", "salt", False, None)}
        self.reads = 0

    def rev15_conflict_node(self, node):
        self.reads += 1
        return self.rows[node]


class Tree:
    def __init__(self, endpoint, mutate=False):
        self.binding = Binding()
        self.tree_core = types.SimpleNamespace(_binding=self.binding,
            build_backup_spec=lambda node: (Tensor([node]), {}), commit_backup=self.commit)
        self.buffer_pipeline = None
        self.cache_controller = types.SimpleNamespace(write_queue=[])
        self.endpoint = endpoint
        self.mutate = mutate
        self.after_commit = []

    def commit(self, node, host, transfers):
        if self.mutate:
            self.binding.rows[node][1].append(99)
            # This call is after the entry's full identity list was consumed.
            self.after_commit.append(self.endpoint(self, node))

    def _build_backup_sidecar(self, *args):
        return []

    def _execute_kv_backup(self, node, *args):
        return Tensor([node])

    def inc_lock_ref(self, node):
        return types.SimpleNamespace(to_dec_params=lambda: (node, "pin"))

    def _backup_publish_node_ids(self, node, transfers):
        return [node]

    def _track_write_through_node(self, *args, **kw):
        pass


def native_entry(path, helper, log):
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "UnifiedRadixCache")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_execute_and_commit_kv_backup")
    def vote(obj, site, identity, value):
        log.append((site, copy.deepcopy(identity), value))
        return value
    tp = types.SimpleNamespace(endpoint=helper["endpoint"], transfer_shape=helper["transfer_shape"],
                               uniform=vote, unanimous=vote)
    env = {"_tp_storage": tp, "BackupKV": object}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), env)
    return env[fn.name]


class UndoScope(ast.NodeTransformer):
    def visit_ImportFrom(self, node):
        if node.module == "tp2_storage":
            node.names = [n for n in node.names if n.name != "prepared_backup_endpoints"]
        return node

    def visit_With(self, node):
        if len(node.items) == 1 and isinstance(node.items[0].context_expr, ast.Call):
            call = node.items[0].context_expr
            if isinstance(call.func, ast.Name) and call.func.id == "prepared_backup_endpoints":
                return node.body
        return self.generic_visit(node)


results = {}
old_env = os.environ.pop("OSDI_H20_TIMING_DIR", None)
try:
    for arm in ("full", "strong-gg"):
        base = SOURCE / "runtime/arms" / arm
        dest = HERE / "candidate/runtime/arms" / arm
        original = load_helper(base / HELPER, False)
        candidate = load_helper(dest / HELPER, True)
        endpoint = candidate["endpoint"]
        scope = candidate["prepared_backup_endpoints"]
        arm_checks_start = len(checks)

        logs = [[], []]
        trees = [Tree(original["endpoint"], mutate=True), Tree(endpoint, mutate=True)]
        action = types.SimpleNamespace(node_ids=[1, 2])
        entries = [native_entry(base / CORE, original, logs[0]), native_entry(base / CORE, candidate, logs[1])]
        for index, (tree, helper) in enumerate(zip(trees, [original, candidate])):
            plan = [helper["endpoint"](tree, n) for n in action.node_ids]
            logs[index] += [("backup_dependency_ready", copy.deepcopy(plan), True),
                            ("backup_reserved", copy.deepcopy(plan), 0)]
            if index == 0:
                result = entries[index](tree, action)
            else:
                with scope(tree, action.node_ids, plan):
                    result = entries[index](tree, action)
            check(arm + " native entry still returns last submitted tokens " + str(index), result == 1)
        check(arm + " actual native entry preserves every vote and evidence in order", logs[0] == logs[1])
        check(arm + " allocator/commit callbacks see fresh post-mutation paths", trees[0].after_commit == trees[1].after_commit)
        check(arm + " one fresh ancestry read per action node removed", trees[0].binding.reads - trees[1].binding.reads == 5)

        tree = Tree(endpoint)
        plan = [endpoint(tree, 1)]
        old = plan[0]
        before = tree.binding.reads
        with scope(tree, [1], plan):
            check(arm + " snapshot read is exact original digest", endpoint(tree, 1) == old)
            check(arm + " snapshot does not reread ABI", tree.binding.reads == before)
            tree.binding.rows[1][1].append(41)
            check(arm + " consumed scope immediately rereads mutable path", endpoint(tree, 1) != old)
        before = tree.binding.reads
        endpoint(tree, 1)
        check(arm + " next action does not retain snapshot", tree.binding.reads == before + 2)

        # Rev9's original credit refusal occurs before any entry endpoint call.
        before = tree.binding.reads
        with scope(tree, [1], [endpoint(tree, 1)]):
            pass
        endpoint(tree, 1)
        check(arm + " unused/credit-refused snapshot is cleared", tree.binding.reads == before + 4)
        try:
            with scope(tree, [1], [endpoint(tree, 1)]):
                raise ValueError("original downstream error")
        except ValueError:
            pass
        check(arm + " exception restores empty context", candidate["_BACKUP_ENDPOINT_PLAN"].get() is None)
        try:
            with scope(tree, [1], [endpoint(tree, 1)]):
                endpoint(tree, 2)
        except RuntimeError as exc:
            check(arm + " wrong entry order is not silently reused", str(exc) == "backup entry endpoint order changed")
        else:
            raise AssertionError("wrong order was accepted")
        check(arm + " mismatch also clears context", candidate["_BACKUP_ENDPOINT_PLAN"].get() is None)

        os.environ["OSDI_H20_TIMING_DIR"] = "cpu-contract-no-output"
        events.clear()
        plan = [endpoint(tree, 1)]
        with scope(tree, [1], plan):
            endpoint(tree, 1)
            endpoint(tree, 1)
        check(arm + " lightweight timing distinguishes fresh and reused calls", [e["mode"] for e in events] == ["fresh", "action_snapshot", "fresh"])
        check(arm + " timing retains request/action correlation", all(e["observer_action_id"] == 7 and e["producer_rid"] == "cpu-contract" for e in events))
        os.environ.pop("OSDI_H20_TIMING_DIR")

        old_funcs = {n.name: n for n in ast.parse((base / HELPER).read_text()).body if isinstance(n, ast.FunctionDef)}
        new_funcs = {n.name: n for n in ast.parse((dest / HELPER).read_text()).body if isinstance(n, ast.FunctionDef)}
        fresh = copy.deepcopy(new_funcs["_fresh_endpoint"])
        fresh.name = "endpoint"
        check(arm + " fresh implementation exactly preserves v04 endpoint AST", ast.dump(fresh) == ast.dump(old_funcs["endpoint"]))
        check(arm + " every other original helper function unchanged", all(ast.dump(fn) == ast.dump(new_funcs[name]) for name, fn in old_funcs.items() if name != "endpoint"))

        admission_files = []
        for candidate_path in sorted(dest.rglob("rev15_admission.py")):
            rel = candidate_path.relative_to(dest)
            old_ast = ast.parse((base / rel).read_text())
            normalized = UndoScope().visit(ast.parse(candidate_path.read_text()))
            check(arm + " admission changes only one-use handoff: " + str(rel), ast.dump(old_ast) == ast.dump(normalized))
            admission_files.append(str(rel))
        results[arm] = {
            "passed": True, "checks": checks[arm_checks_start:],
            "native_entry_source": str(base / CORE),
            "native_entry_source_sha256": hashlib.sha256((base / CORE).read_bytes()).hexdigest(),
            "base_reads_with_post_commit_callbacks": trees[0].binding.reads,
            "candidate_reads_with_post_commit_callbacks": trees[1].binding.reads,
            "identical_vote_count": len(logs[1]),
            "candidate_helper_sha256": hashlib.sha256((dest / HELPER).read_bytes()).hexdigest(),
            "admission_paths": admission_files,
        }
finally:
    if old_env is None:
        os.environ.pop("OSDI_H20_TIMING_DIR", None)
    else:
        os.environ["OSDI_H20_TIMING_DIR"] = old_env

receipt = {"passed": True, "per_arm": results,
           "scope": "Actual unchanged native-entry Python function, fake tree/tensors/collective recorder, no Torch/GPU/remote. Checks logical evidence and vote order, not real distributed execution or performance recovery.",
           "immutable_window": "Plan creation through reserve_action's build_backup_spec/frame reservation and Rev9 credit check is a scheduler-thread ancestry-read-only interval in this frozen source. The native entry consumes all plan entries before allocation, eviction or commit. No cache is kept beyond that interval."}
(HERE / "CPU_CONTRACT.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps({"passed": True, "arms": {k: {"checks": len(v["checks"]), "before_reads": v["base_reads_with_post_commit_callbacks"], "after_reads": v["candidate_reads_with_post_commit_callbacks"], "votes": v["identical_vote_count"], "candidate_helper_sha256": v["candidate_helper_sha256"]} for k, v in results.items()}}, indent=2))
