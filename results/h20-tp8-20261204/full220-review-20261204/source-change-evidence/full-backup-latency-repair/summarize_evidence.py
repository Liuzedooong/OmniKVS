"""Extract matched existing Full26 receipts; never run a service or GPU test."""
import collections
import difflib
import hashlib
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "source-h20-v03"
ARCHIVE = ROOT / "receipts/node230-h20-20261204-v03-dev230--full26-v01"
CASE = ARCHIVE / "runs/h20-20261204-v03-dev230/full26"
REL = Path("runtime/arms/full/overlay/worker/launch-sources/tp2-storage/helper/tp2_storage.py")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


assert json.loads((ARCHIVE / "verified.json").read_text())["payload_verified"]
mounts = json.loads((CASE / "mounts.json").read_text())
assert mounts["effective"]["worker/launch-sources/tp2-storage/helper/tp2_storage.py"] == sha(SOURCE / REL)
timings = {}
for p in sorted(CASE.glob("h20-timing-*.jsonl")):
    rows = [dict(json.loads(line), source_line=index) for index, line in enumerate(p.open(), 1)]
    control = [r for r in rows if r.get("event") == "h20_control_timing"]
    if not control:
        continue
    counts = collections.Counter(r["stage"] for r in control)
    native = {r["action_id"]: r for r in control if r["stage"] == "backup_native" and "action_id" in r}
    outer = {r["action_id"]: r for r in control if r["stage"] == "backup_action" and "action_id" in r}
    paired = sorted(set(native) & set(outer))
    background = [r for r in control if r["stage"] == "backup_native" and "action_id" not in r]
    early = [r for aid, r in outer.items() if aid not in native]
    ms = lambda r: r["elapsed_ns"] / 1e6
    timings[str(control[0]["pid"])] = {
        "path": str(p), "stage_counts": dict(counts), "paired_count": len(paired),
        "paired_native_median_ms": statistics.median(ms(native[k]) for k in paired),
        "paired_outer_median_ms": statistics.median(ms(outer[k]) for k in paired),
        "paired_outer_minus_native_median_ms": statistics.median(ms(outer[k])-ms(native[k]) for k in paired),
        "background_native_count": len(background),
        "background_native_median_ms": statistics.median(map(ms, background)),
        "outer_without_native_count": len(early),
        "outer_without_native_median_ms": statistics.median(map(ms, early)),
    }
    if control[0]["pid"] == 387041:
        rank0_native, rank0_outer = native, outer

selected = {1, 108, 198, 202, 307}
milestones = collections.defaultdict(list)
attempts = {}
active = None
events = {"osdi_placement_action_attempt", "osdi_placement_route_decision", "rev15_admission_reserved",
          "rev15_admission_node_bound", "rev15_native_backup_submitted", "rev15_admission_unbound_released",
          "rev15_backup_admission"}
with (CASE / "host-compression.jsonl").open() as inp:
    for line_number, line in enumerate(inp, 1):
        if '387041' not in line:
            continue
        r = json.loads(line)
        if r.get("pid") != 387041:
            continue
        if r.get("event") == "osdi_placement_action_attempt":
            active = r.get("observer_action_id")
            if active in selected:
                attempts[active] = r["action_attempt_id"]
        if active in selected and r.get("event") in events:
            if "action_attempt_id" in r:
                assert r["action_attempt_id"] == attempts[active]
            milestones[active].append({"source_line": line_number, "record": r})
requests = json.loads((CASE / "requests.json").read_text())
matched = []
for action_id, items in sorted(milestones.items()):
    start = items[0]["record"]["time_unix"]
    rid = rank0_native[action_id]["producer_rid"]
    for item in items:
        item["ms_after_action_attempt"] = (item["record"]["time_unix"] - start) * 1000
    matched.append({
        "pid": 387041, "observer_action_id": action_id, "action_attempt_id": attempts[action_id],
        "producer_rid": rid, "request_prompt_tokens": requests[rid.removeprefix("smoke-")]["prompt_tokens"],
        "native": rank0_native[action_id], "outer": rank0_outer[action_id], "milestones": items,
    })
save("PAIRED_CALL_EVIDENCE.json", {
    "verified_archive": str(ARCHIVE / "verified.json"), "per_rank": timings,
    "rank0_selected_same_calls": matched,
    "alignment": "Exact pid + observer_action_id and source action_attempt_id. Admission/native-submit without id is associated only within the same sequential scheduler action interval. Milestone wall-clock deltas start at action_attempt, not native wrapper start. CPU spans are nested, not additive; no pure GPU duration is inferred.",
})

unchanged = {}
for arm in ["raw", "naive"]:
    helper = SOURCE / "runtime/arms" / arm / "overlay/worker/launch-sources/tp2-storage/helper/tp2_storage.py"
    unchanged[arm] = {"helper_path": str(helper.relative_to(SOURCE)), "helper_sha256": sha(helper),
                      "candidate_replacements_in_arm": [], "effective_code_change": False}
shared = ["assemble.py", "osdi_tp8_collective.py", "h20_timing.py", "h20_tuning.py"]
save("BASELINE_SCOPE.json", {
    "important": "All four original arm-private endpoint functions use _node_path. The same candidate is applied to Full and Strong-GG, as explicitly directed; this is not a Full-specific algorithmic benefit. Raw and Naive are unchanged.",
    "arm_selection_anchor": "assemble.py:191-192 copies runtime/shared then runtime/arms/<selected arm>/overlay",
    "unchanged_arms": unchanged,
    "unchanged_shared": {name: sha(SOURCE / name) for name in shared},
    "changed_files": [str(Path("runtime/arms") / arm / "overlay/worker/launch-sources/tp2-storage/helper/tp2_storage.py") for arm in ["full", "strong-gg"]],
    "new_release_signature_note": "Package/release identity will change; Raw/Naive selected runtime code and policy do not. Existing Naive measurements are not invalidated by this Full/Strong-only candidate.",
})

diff = ""
changed = []
contracts = {}
for arm in ["full", "strong-gg"]:
    rel = Path("runtime/arms") / arm / "overlay/worker/launch-sources/tp2-storage/helper/tp2_storage.py"
    diff += "".join(difflib.unified_diff((SOURCE / rel).read_text().splitlines(True),
                                      (HERE / "candidate" / rel).read_text().splitlines(True),
                                      fromfile="a/" + str(rel), tofile="b/" + str(rel)))
    changed.append({"arm": arm, "target_relative_path": str(rel), "base_source_sha256": sha(SOURCE / rel),
                    "candidate_file": str(HERE / "candidate" / rel), "candidate_sha256": sha(HERE / "candidate" / rel)})
    contracts[arm] = json.loads((HERE / ("CPU_CONTRACT-" + arm + ".json")).read_text())
(HERE / "FULL_STRONG_ENDPOINT_ENCODING.patch").write_text(diff)
cpu = {"passed": all(x["passed"] for x in contracts.values()), "per_arm": contracts,
       "checks": [arm + ": " + check for arm, receipt in contracts.items() for check in receipt["checks"]]}
save("CPU_CONTRACT.json", cpu)
save("PATCH_READY.json", {
    "status": "candidate_ready_cpu_contract_passed_gpu_recovery_not_yet_tested",
    "scope": "Identical Full and Strong-GG private logical endpoint encoding; local-only preparation",
    "source_root": str(SOURCE), "base_source_sha256": sha(SOURCE / REL),
    "candidate_file": str(HERE / "candidate" / REL), "target_relative_path": str(REL),
    "candidate_sha256": sha(HERE / "candidate" / REL),
    "changed_files": changed,
    "patch_path": str(HERE / "FULL_STRONG_ENDPOINT_ENCODING.patch"),
    "patch_sha256": sha(HERE / "FULL_STRONG_ENDPOINT_ENCODING.patch"),
    "cpu_contract": {"path": str(HERE / "CPU_CONTRACT.json"), "passed": cpu["passed"], "checks": len(cpu["checks"])},
    "observed_problem": "Repeated fresh full-prefix materialization followed by recursive typed-JSON serialization on the scheduler path. Paired measured slow backup calls spend the majority inside native submission/admission. No direct subspan timer assigns an exact number of run milliseconds to JSON.",
    "change": "Keep fresh native ancestry traversal and namespace validation; pack each edge's signed-int64 tokens as canonical little-endian bytes and hash root-to-leaf, independent of radix edge segmentation. Keep namespace, token count, explicit encoding version and SHA256 in the original TP vote.",
    "unchanged": ["TP group, phases, sequence, vote count and mismatch checks", "all Full and Strong non-endpoint functions", "fresh path/bigram/cycle/depth validation", "native overlap/prefix checks", "generation/lease/ACK/source-protection checks", "serial-frontier debt and persistence", "CRC and codec", "physical budgets", "Raw/Naive and global collective"],
    "mutable_state_boundary": "No cached digest or node-id cache. Every call rereads ancestors. Frame generation/pending/slot identities were intentionally absent from the previous cross-rank logical endpoint; their independent lifecycle checks remain byte-identical (rev15_lifecycle.py:156-183,280-283; _node_path313-327 and _paths_conflict330-340 remain intact).",
    "hash_boundary": "Canonical byte encoding is injective for signed-int64 sequences with length. As before TP equality is cryptographic: new path SHA256 is fed to unchanged approximately126-bit outer TP fingerprint; do not describe it as collision-free or claim old and new fingerprint bytes match.",
    "publishing": "Root applies the two arm-private files to a new version. assemble.stage_environment line154 derives OSDI_TP_STORAGE_MODULE_SHA256 from materialized file, so no frozen environment file edits are needed. All8 ranks of each arm must use the same revision.",
    "next_authorized_confirmation": "Sol/root first run only the already requested identical fixed26 Full case; Strong follow-up is coordinated by root. Retain original inputs/backend/budgets/persistence/numerical checks and existing timing receipts. Compare matched action/RID windows and actual backup/TTFT metrics; CPU speedup is not GPU recovery confirmation.",
    "remote_or_gpu_actions_by_this_repair": [],
    "baseline_scope_receipt": str(HERE / "BASELINE_SCOPE.json"),
    "runtime_pairing_receipt": str(HERE / "PAIRED_CALL_EVIDENCE.json"),
})
print(json.dumps({"ranks": len(timings), "selected_same_calls": len(matched),
                  "candidate_sha256": sha(HERE / "candidate" / REL), "patch_ready": str(HERE / "PATCH_READY.json")}, indent=2))
