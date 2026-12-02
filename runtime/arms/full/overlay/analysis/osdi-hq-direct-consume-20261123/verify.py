"""Fail if the matched direct-read probe loses source, correctness, or timing."""
import json
from pathlib import Path
import sys

run = Path(sys.argv[1])
raw = (run / "probe.log").read_text()
for marker in ("PREFLIGHT PASS", "SOURCE LOCK PASS", "DIRECT CONFIG PASS", "CORRECTNESS PASS"):
    assert marker in raw, marker
proof = json.loads(raw[raw.rindex("\n{") + 1:])
assert proof["status"] == "PASS"
assert proof["shape"] == {"q": 1, "prefix": 123392, "kv": 125185, "heads": [24, 4, 256], "layer": 7}
assert proof["source"]["frame_headers_and_crcs_verified"] == 964
assert len(proof["numerics"]) == 4
assert len({r["direct_output_sha256"] for r in proof["numerics"]}) == 4
for row in proof["numerics"]:
    for name, metric in row.items():
        if name.startswith("direct_vs_"):
            assert metric["relative_l2"] < .01 and metric["normalized_linf"] < .01
timings = proof["gpu_rows_heldout_queries_1_2_3"]
assert len(timings) == 8 * 5 * 3 and all(r["gpu_ms"] > 0 for r in timings)
assert len(proof["medians_ms"]) == 5 and sorted(set(r["call"] for r in timings)) == [1, 2, 3]
assert proof["bytes"]["direct_prefix_materialized_bytes"] == proof["bytes"]["explicit_timed_H2D_bytes"] == 0
assert proof["bytes"]["per_temporary_path_prefix_write_bytes"] == 505413632
assert proof["bytes"]["per_arm_new_bf16_append_write_bytes"] == 4096
(run / "proof.json").write_text(json.dumps(proof, indent=2) + "\n")
print(f"PASS {run / 'proof.json'}")
