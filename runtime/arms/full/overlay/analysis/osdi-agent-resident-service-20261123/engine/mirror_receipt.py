"""Check whether two drained Weka runs exercised different mirror ownership."""
from bisect import bisect_right
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PAGE = 256
PROOF_NAMES = ("resident", "candidate_source", "host_execution", "resident_fa3", "graph_resident",
               "revocable_mirror", "mirror_attention", "mirror_pin_if_fits", "scheduler",
               "schedule_policy", "model_runner")
PT = "mirror_pin_held"
REL = ("mirror_pin_released_for_promotion", "mirror_pin_released_terminal")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def document(path, name):
    return json.loads((path / name).read_bytes())


def events(path, name, rid):
    with (path / name).open() as stream:
        for line in stream:
            if rid in line:
                event = json.loads(line)
                if event.get("rid") == rid:
                    yield event


def event_time(row):
    return row["wall_ns"]


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def arm_receipt(path, service_arm):
    require((path / "arm-drained").is_file(), "experiment still owns the server")
    profile = document(path, "resident-profile.json")
    require(profile.get("mirror_mode") == "original-bf16", "mirror representation drift")
    require(not profile.get("forced_evict") and profile.get("performance_evidence", True),
            "short mirror qualification cannot serve as a performance arm")
    receipt = document(path, "revisit.json")
    rid = receipt["rid"]
    source = service_arm["all_request_metrics"]["revisit"]["first_tier_proof"]
    policy = profile["mirror_policy"]
    settings = {key: profile[key] for key in (
        "mode", "native_cap_tokens", "charged_full_pages", "total_cap_equivalent_tokens",
        "workspace_and_frame_reserve_bytes", "fixed_copy_reserve_bytes", "decode_consumer",
        "mirror_mode", "max_prefix_tokens", "worker_execution",
    )}
    hashes = {}
    proof_names = PROOF_NAMES
    if "packed_metadata_variant" in profile:
        require(profile["packed_metadata_variant"] == "forward-plan" and not profile["packed_metadata_timing"],
                "only the common uninstrumented metadata variant can be paired")
        settings["packed_metadata_variant"] = profile["packed_metadata_variant"]
        proof_names += ("packed_metadata",)
    for key in proof_names:
        entry = profile["source_sha256"][key]
        frozen = path / "launch-sources" / "resident" / Path(entry["target"]).name
        actual = hashlib.sha256(frozen.read_bytes()).hexdigest()
        require(actual == entry["overlay_sha256"], "frozen source digest drift for " + key)
        hashes[key] = actual
    base = dict(policy=policy, profile=settings, source_sha256=hashes,
                source_endpoint=source.get("digest"), packed=source["tier"] == "PackedHost",
                borrowed_forwards=0, borrowed_layer_calls=0, raw_spans=[],
                views=[], pin=None, pin_release=None, pin_admission_refused=False, revocations=0)
    if not base["packed"]:
        return base
    require(source["verified"], "packed endpoint lacks native identity proof")
    by_name = defaultdict(list)
    for event in events(path, "residency.jsonl", rid):
        by_name[event["event"]].append(event)

    auth, = by_name["host_packed_authenticated"]
    source_bytes, = by_name["mirror_verified_source"]
    require(source_bytes["node"] == auth["node"] and source_bytes["wall_ns"] <= auth["wall_ns"]
            and source_bytes["frame_counts"] == [auth["full_pages"], auth["full_pages"]]
            and len(source_bytes["hichq_header_crc_sha256"]) == 2
            and len(source_bytes["state_fingerprints"]) >= 2,
            "mirror did not authenticate the original HICHQ source")
    host = [e for e in events(path, "host-compression.jsonl", rid)
            if e.get("anchor") == auth["node"] and e.get("attempt_id") == auth["generation"]]
    components, = [e for e in host if e["event"] == "hq_restore_component_identity"]
    colored = {c["component"]: (c["frame_format"], c["frames"]) for c in components["components"]}
    require(colored == {"k": ("HICHQ4-v1", auth["full_pages"]), "v": ("HICHQ4-v1", auth["full_pages"]),
                         "temporal": ("HICHQ4-v1", 1), "conv": ("raw_exact", 1)},
            "four-component packing contract drift")
    crc, = [e for e in host if e["event"] == "rev15_restore_representation"]
    require(crc["crc_verified_frames"] == 2 * auth["full_pages"] + 1, "packed checksum coverage is incomplete")
    base["verified_frame_identity"] = {
        key: source_bytes[key] for key in ("frame_counts", "hichq_header_crc_sha256", "state_fingerprints")
    }
    bound, = by_name["host_packed_bound"]
    release, = by_name["host_packed_released"]
    captures = by_name["mirror_capture"]
    views = sorted(by_name["mirror_forward_view"], key=event_time)
    if not captures:
        require(not views and not by_name["mirror_owner_summary"], "orphan mirror holder")
        return base
    capture, = captures
    summary, = by_name["mirror_owner_summary"]
    require(auth["wall_ns"] <= capture["wall_ns"] <= bound["wall_ns"] <= summary["wall_ns"]
            <= release["wall_ns"] + 1000, "capture, bind and retire sequence drift")

    logical = []
    edges = capture["edges"]
    matching = [m for m in events(path, "rev17-telemetry.jsonl", rid)
                if m["event"] == "rev17_req_match" and m["attempt_id"] == auth["generation"]
                and m["best_match"]["node"] == auth["node"] and m["time_unix_ns"] <= auth["wall_ns"]
                and m["device_tokens"] == auth["original_device_tokens"]]
    require(matching, "mirror capture lacks the authentic native Device path")
    pages = matching[-1]["logical_page_key_digests"]
    count = 0
    page_ids = set()
    raw_prefix = 0
    for edge in edges:
        width = len(edge["pages"])
        require(width and len(set(edge["pages"])) == width and not page_ids.intersection(edge["pages"])
                and min(edge["pages"]) > 0 and 0 <= edge["raw_bf16_pages"] <= width,
                "repeated, invalid or unknown native page")
        end = count + width
        key = digest(edge["last_native_hash"])
        require(end <= len(pages) and pages[end - 1] == key, "mirror edge is not part of this native key")
        raw_ids = set(edge["raw_page_ids"])
        require(raw_ids.issubset(edge["pages"]) and len(raw_ids) == edge["raw_bf16_pages"],
                "raw origin flags differ from actual node slots")
        raw = [i + count for i, page in enumerate(edge["pages"]) if page in raw_ids]
        logical.append({"start_page": count, "end_page": end, "digest": key, "raw_logical_pages": raw})
        if raw_prefix == count:
            while raw_prefix < end and edge["pages"][raw_prefix - count] in raw_ids:
                raw_prefix += 1
        page_ids.update(edge["pages"])
        count = end
    require(count * PAGE == auth["original_device_tokens"], "capture does not cover the actual Device edges")
    require(all(bound["wall_ns"] <= e["wall_ns"] <= summary["wall_ns"]
                and 0 <= e["live_native_pages"] <= raw_prefix for e in views),
            "forward claims unrelated original BF16 pages")
    require(all(a["live_native_pages"] >= b["live_native_pages"] for a, b in zip(views, views[1:])),
            "previous mirror pages reappeared after downgrade")
    require((summary["borrowed_layer_calls"] > 0) == (summary["borrowed_page_layers"] > 0)
            and (not summary["borrowed_layer_calls"] or any(v["live_native_pages"] for v in views)),
            "view publication without actual attention consumption")

    token_walls = [progress[2] for progress in receipt["token_progress"]]

    def ordinal(wall):
        return bisect_right(token_walls, wall)

    borrow_views = [{"after_output": ordinal(v["wall_ns"]), "pages": v["live_native_pages"],
                     "wall_ns": v["wall_ns"]} for v in views]
    acquired = by_name[PT]
    released = [e for name in REL for e in by_name[name]]
    unavailable = by_name["mirror_pin_unavailable"]
    if policy == "revocable":
        require(not acquired and not released and not unavailable,
                "revocable arm attempted a persistent native lease")
    elif acquired:
        hold, = acquired
        end, = released
        require(hold["native_receipt"] == end["native_receipt"] and hold["node"] == end["node"]
                and hold["pages"] <= raw_prefix and hold["wall_ns"] <= bound["wall_ns"] < end["wall_ns"]
                and end["wall_ns"] <= summary["wall_ns"]
                and all(e["live_native_pages"] == hold["pages"] and e["wall_ns"] <= end["wall_ns"]
                        for e in views), "persistent lease is unbalanced or its live coverage changed")
        tried = hold["tried"]
        require(tried and tried[-1]["fits"] and tried[-1]["pages"] == hold["pages"]
                and all(not e["fits"] and e["pages"] > hold["pages"] for e in tried[:-1])
                and not unavailable, "held native edge is inconsistent with admission trials")
        base["pin"] = hold
        base["pin_release"] = end | {"after_output": ordinal(end["wall_ns"])}
    else:
        no_pin, = unavailable
        require(not released and not summary["borrowed_layer_calls"]
                and all(not e["fits"] for e in no_pin["tried"]),
                "borrowed or skipped native admission with no persistent control lock")
        base["pin_admission_refused"] = bool(no_pin["tried"])
    base.update(raw_spans=logical, views=borrow_views, borrowed_layer_calls=summary["borrowed_layer_calls"],
                borrowed_forwards=summary["borrowed_forwards"], revocations=summary["revoked_native_pages"],
                borrowed_page_layers=summary["borrowed_page_layers"], source_original_device_tokens=count * PAGE)
    return base


def classify(pin, revocable):
    if (pin["source_endpoint"] != revocable["source_endpoint"] or pin["raw_spans"] != revocable["raw_spans"]
            or pin.get("verified_frame_identity") != revocable.get("verified_frame_identity")):
        return "SOURCE_OR_ADMISSION_DIFF"
    if not (pin["borrowed_layer_calls"] or revocable["borrowed_layer_calls"]):
        return "NO_MIRROR_ADOPTION"
    if pin["pin"] and revocable["borrowed_layer_calls"] and revocable["revocations"]:
        pinned = pin["pin"]["pages"]
        while_pinned = pin["pin_release"]["after_output"]
        if any(view["pages"] < pinned and view["after_output"] < while_pinned for view in revocable["views"]):
            return "OBSERVED_REVOCATION_CONTROL_DIFFERENCE"
    if pin["pin_admission_refused"] and revocable["borrowed_layer_calls"]:
        return "OBSERVED_PIN_ADMISSION_DIFFERENCE"
    return "ACTUAL_MIRROR_USE_ONLY"


def main(case, pin, revocable):
    sys.path.insert(0, str(HERE.parent / "weka"))
    from compare_weka import run_pair

    pin, revocable = [Path(s).resolve() if "/" in s else HERE / s for s in (pin, revocable)]
    matched = run_pair(str(pin), str(revocable), case)
    a = arm_receipt(pin, matched["arms"][0])
    b = arm_receipt(revocable, matched["arms"][1])
    require(a["policy"] == "pin-if-fits" and b["policy"] == "revocable", "wrong policy pairing")
    require(a["profile"] == b["profile"] and a["source_sha256"] == b["source_sha256"],
            "source or full physical budget drift between mirror controls")
    status = classify(a, b)
    result = dict(status=status, physical_caps=matched["physical_caps"],
                  service=matched["per_request"], cohort=matched["cohort"],
                  shared_wire=matched["fixture_sha256"], gpu_uuid=matched["gpu_uuid"],
                  overlap=matched["same_card_live_children"], controls=[a, b],
                  actual_borrow_observed=any(x["borrowed_layer_calls"] for x in (a,b)),
                  actual_policy_separation=status.startswith("OBSERVED_"),
                  both_output_ids_equal=matched["all_output_token_ids_equal"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
