"""CPU-only check of the Full/Strong-private endpoint encoding candidate."""
import ast
import hashlib
import json
import random
import statistics
import struct
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "source-h20-v03"
ARM = sys.argv[1] if len(sys.argv) > 1 else "full"
assert ARM in ("full", "strong-gg")
REL = Path("runtime/arms") / ARM / "overlay/worker/launch-sources/tp2-storage/helper/tp2_storage.py"
LIFECYCLE = SOURCE / "runtime/arms" / ARM / "overlay/rev15/backend-a3/experimental/rev15_lifecycle.py"


def functions(path, names, env):
    tree = ast.parse(path.read_text())
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in selected} == set(names)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), env)
    return env


class NotReady(RuntimeError):
    pass


stub = types.ModuleType("rev15_lifecycle")
stub.NotReady = NotReady
sys.modules[stub.__name__] = stub
old = functions(LIFECYCLE, ["_node_path"], {"NotReady": NotReady})["_node_path"]
new = functions(HERE / "candidate" / REL, ["endpoint"], {
    "hashlib": hashlib, "struct": struct,
})["endpoint"]
votes = functions(SOURCE / "osdi_tp8_collective.py", ["exact_key", "fingerprint"], {
    "json": json, "struct": struct, "sha256": hashlib.sha256,
})


class Binding:
    def __init__(self, rows):
        self.rows = rows
        self.reads = []

    def rev15_conflict_node(self, node):
        self.reads.append(node)
        return self.rows[node]


def chain(chunks, extra="session", salt=None):
    rows = {0: (None, [], None, None, False, False)}
    for index, tokens in enumerate(chunks, 1):
        rows[index] = (index - 1, list(tokens), extra, salt, False, False)
    binding = Binding(rows)
    tree = types.SimpleNamespace(tree_core=types.SimpleNamespace(_binding=binding))
    return tree, len(chunks)


def original(tree, node):
    return old(tree.tree_core._binding, node)


def key_hash(endpoint):
    return votes["fingerprint"](("scalar", "storage", "backup_action",
                                  votes["exact_key"]((17, [endpoint]))))


checks = []


def check(name, predicate):
    assert predicate, name
    checks.append(name)


def failure(fn, tree, node):
    try:
        fn(tree, node)
    except Exception as exc:
        return type(exc).__name__, str(exc)
    raise AssertionError("expected failure")


rng = random.Random(20261204)
for i in range(160):
    length = rng.randrange(0, 600)
    tokens = [rng.randrange(-(1 << 63), 1 << 63) for _ in range(length)]
    split = rng.randrange(length + 1)
    left, ln = chain([tokens], salt="tenant-a")
    right, rn = chain([tokens[:split], tokens[split:]], salt="tenant-a")
    assert original(left, ln) == original(right, rn)
    assert new(left, ln) == new(right, rn)
    assert key_hash(new(left, ln)) == key_hash(new(right, rn))
check("160 signed-int64 paths preserve split/merge and TP-vote equivalence", True)

base, node = chain([[0, -(1 << 63), (1 << 63) - 1], [1, 2]])
before_old, before_new = original(base, node), new(base, node)
expected_bytes = b"".join(int(x).to_bytes(8, "little", signed=True) for x in before_old[1])
check("fixed little-endian signed-int64 byte contract", before_new == (
    "token-path-i64le-sha256-v1", before_old[0], len(before_old[1]),
    hashlib.sha256(expected_bytes).hexdigest()))
for name, mutation in [
    ("namespace", lambda rows: [rows.__setitem__(k, (v[0], v[1], "other", v[3], v[4], v[5])) for k, v in list(rows.items()) if k]),
    ("salt", lambda rows: [rows.__setitem__(k, (v[0], v[1], v[2], "other", v[4], v[5])) for k, v in list(rows.items()) if k]),
    ("ancestor-token", lambda rows: rows[1][1].__setitem__(0, 3)),
    ("length", lambda rows: rows[2][1].append(4)),
    ("order", lambda rows: rows[2][1].reverse()),
]:
    tree, n = chain([[0, -(1 << 63), (1 << 63) - 1], [1, 2]])
    a, b = original(tree, n), new(tree, n)
    mutation(tree.tree_core._binding.rows)
    check("fresh read detects " + name, original(tree, n) != a and new(tree, n) != b)

tree, n = chain([[8, 9], [10]])
a = new(tree, n)
rows = tree.tree_core._binding.rows
rows[n] = (0, [8, 9, 10], "session", None, False, True)
check("fresh split/merge and reused node id preserve logical identity", new(tree, n) == a)
rows[n] = (0, [8, 9, 11], "session", None, False, True)
check("node id reuse with changed path is not cached", new(tree, n) != a)

for label, rows in [
    ("cycle", {1: (1, [1], "s", None, False, False)}),
    ("namespace mismatch", {0: (None, [], None, None, False, False),
                            1: (0, [1], "a", None, False, False),
                            2: (1, [2], "b", None, False, False)}),
    ("bigram", {1: (None, [], None, None, True, False)}),
    ("non-bool bigram", {1: (None, [], None, None, 0, False)}),
]:
    tree = types.SimpleNamespace(tree_core=types.SimpleNamespace(_binding=Binding(rows)))
    check("same failure for " + label, failure(original, tree, max(rows)) == failure(new, tree, max(rows)))
missing = types.SimpleNamespace(tree_core=types.SimpleNamespace(_binding=object()))
check("missing ABI retains NotReady", failure(original, missing, 1) == failure(new, missing, 1))
root, _ = chain([])
check("root semantics", new(root, 0) == new(root, None)
      and original(root, 0) == original(root, None))
empty_salt, en = chain([[1]], salt="")
none_salt, nn = chain([[1]], salt=None)
check("empty salt normalization preserved", new(empty_salt, en) == new(none_salt, nn))

def without_endpoint(path):
    tree = ast.parse(path.read_text())
    tree.body = [n for n in tree.body if not (
        isinstance(n, ast.FunctionDef) and n.name == "endpoint") and not (
        isinstance(n, ast.Import) and [a.name for a in n.names] == ["struct"])]
    return ast.dump(tree, include_attributes=False)

check("all non-endpoint functions and TP votes unchanged for " + ARM, without_endpoint(SOURCE / REL) == without_endpoint(HERE / "candidate" / REL))
expected_files = {str(Path("runtime/arms") / arm / "overlay/worker/launch-sources/tp2-storage/helper/tp2_storage.py") for arm in ("full", "strong-gg")}
check("candidate contains exactly two Full/Strong-private files", {str(p.relative_to(HERE / "candidate")) for p in (HERE / "candidate").rglob("*") if p.is_file()} == expected_files)
endpoint_ast = lambda arm: ast.dump(next(n for n in ast.parse((HERE / "candidate/runtime/arms" / arm / "overlay/worker/launch-sources/tp2-storage/helper/tp2_storage.py").read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "endpoint"), include_attributes=False)
check("Full and Strong endpoint algorithms identical", endpoint_ast("full") == endpoint_ast("strong-gg"))

bench = []
for length in [16384, 65536, 247040]:
    values = [i % 152064 for i in range(length)]
    tree, node = chain([values[i:i + 4096] for i in range(0, length, 4096)])
    row = {"tokens": length, "edge_tokens": 4096}
    for name, fn in [("original", original), ("candidate", new)]:
        times = []
        for _ in range(7):
            start = time.perf_counter_ns()
            key_hash(fn(tree, node))
            times.append((time.perf_counter_ns() - start) / 1e6)
        row[name + "_median_ms"] = statistics.median(times)
        row[name + "_samples_ms"] = times
    bench.append(row)

result = {
    "passed": True, "arm": ARM, "checks": checks,
    "cpu_benchmark": bench,
    "benchmark_scope": "Local CPU only; mocked ABI returns existing token lists; actual fresh traversal and original TP typed JSON/fingerprint functions. No Torch/GPU/remote execution. Not a claim of measured H20 savings.",
    "state_boundary": "No identity cache. Every ancestor is read on every call. Local pending/slot/frame generation are absent from original logical TP key; lifecycle/lease/generation and overlap checks are unchanged.",
    "source_sha256": hashlib.sha256((SOURCE / REL).read_bytes()).hexdigest(),
    "original_lifecycle_path": str(LIFECYCLE),
    "original_lifecycle_sha256": hashlib.sha256(LIFECYCLE.read_bytes()).hexdigest(),
    "candidate_sha256": hashlib.sha256((HERE / "candidate" / REL).read_bytes()).hexdigest(),
}
(HERE / ("CPU_CONTRACT-" + ARM + ".json")).write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({"passed": True, "arm": ARM, "checks": len(checks), "candidate_sha256": result["candidate_sha256"],
                  "cpu_medians_ms": [{k: v for k, v in x.items() if "samples" not in k} for x in bench]}, indent=2))
