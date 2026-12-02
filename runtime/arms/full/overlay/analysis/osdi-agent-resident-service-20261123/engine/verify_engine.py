"""Strict physical ownership and client-progress verification."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "analysis/osdi-kv-direct-service-20261122"))
from serve_pair import NativeSSE

p = Path(sys.argv[1])
launch = json.loads((p / "launch.json").read_text())
mode = launch["policy"]
inputs = json.loads((p / "inputs.json").read_text())
clients = {}
for name, expected in (("a", 80), ("b", 24)):
    parser = NativeSSE(capture_output_ids=True)
    parser.feed((p / f"{name}.sse").read_bytes())
    r = parser.finish()
    common = json.loads((p / f"{name}.json").read_text())
    assert r["sse_done"] and len(parser.output_ids) == expected
    assert r["server_rid"] == "resident-" + name
    assert r["meta_info"]["cached_tokens"] == 0
    assert common["input_sha256"] == inputs[name + "_sha"]
    clients[name] = {"output_ids": parser.output_ids, "receipt": common}
proof = {"status": "PASS", "mode": mode, "inputs": inputs, "clients": clients,
         "launch": launch, "no_serving_performance_claim": True}
if mode != "native":
    trace = [json.loads(line) for line in (p / "residency.jsonl").read_text().splitlines()]
    host_reserved, = [r for r in trace if r["event"] == "host_state_reserve"]
    assert host_reserved["bytes"] == 160 * 1024**2
    cp, = [r for r in trace if r["event"] == "checkpoint"]
    assert cp["temporal_bytes"] + cp["conv_bytes"] <= host_reserved["bytes"]
    demoted, = [r for r in trace if r["event"] == "demoted"]
    terminal, = [r for r in trace if r["event"] == "released"]
    assert len(cp["layers"]) == 16 and len(cp["crc"]) == 32
    assert cp["token_boundary"] == cp["native_committed"] == 4096
    assert cp["temporal_bytes"] > 0 and cp["conv_bytes"] > 0
    assert cp["reserved_bytes"] > cp["explicit_resident_bytes"]
    assert cp["extra_allocated_bytes"] <= cp["reserved_bytes"]
    assert cp["native_allocator_tokens"] == launch["native_cap"]
    assert launch["reserved_native_token_equivalents"] // 256 * cp["native_page_bytes"] == cp["reserved_bytes"]
    assert len(set(cp["old_pages"])) == 16
    assert set(cp["old_pages"]).issubset(demoted["actual_available_pages"])
    assert demoted["available_after"] - demoted["available_before"] == demoted["returned_slots"] == 4096
    reissued = [r for r in trace if r["event"] == "reallocated"]
    promotions = [r for r in trace if r["event"] == "promoted"]
    if mode == "keep":
        assert not promotions and terminal["last_status"] == "compressed"
        assert any(r["producer_still_compressed"] and r["rid"] == "resident-b" for r in reissued)
        assert terminal["calls"]["decode"] >= 16 and terminal["calls"]["mixed_decode"] >= 16
        assert terminal["calls"]["mixed_fa3"] >= 16
        assert launch["decode_consumer"] == "materialized"
        assert terminal["calls"]["fused_decode"] == 0 and terminal["calls"]["materialized_decode"] >= 16
        assert any(r["event"] == "decode_dispatch" and r["after_reuse"]
                   and r["consumer"] == "materialized" for r in trace)
    else:
        assert len(promotions) == 1 and terminal["last_status"] == "promoted"
        assert promotions[0]["available_before"] - promotions[0]["available_after"] == 4096
    proof["lifecycle"] = trace
(p / "proof.json").write_text(json.dumps(proof, indent=2) + "\n")
print("STRICT PASS", p / "proof.json", flush=True)
