"""Exact, resource-matched paired prices for the replicated Full worker."""
from hashlib import sha256
from copy import deepcopy
import json
from math import isfinite
from os import environ
from pathlib import Path
import re
from time import monotonic_ns

from full_tp import SIZE, common, gather


SCHEMA = "osdi_tp2_paired_ms_v1"
RANGE_SCHEMA = "osdi_tp2_paired_ms_v2"
VARIABLES = {"admission": "OSDI_ORDINARY_PRIVATE_PRICE", "cohort": "OSDI_HISTORY_PLAN_PRICE"}
WORLDS = {"admission": "from_locked_quote_to_all_visible_sse", "cohort": "same_decode_batch_all_rows"}
WORK = ("native_query_pages", "host_query_pages", "dispatch_kind", "pipeline_boundaries")
LIMITS = ("host_pages", "expansions", "new_pages", "restore_pages", "prefill_tokens")
SHARD = [16, 12, 2, 256, 256]
CALIBRATION = environ.get("OSDI_TP2_PAIRED_CALIBRATION", "")
COHORT_PROBE_STEP = environ.get("OSDI_TP2_COHORT_PROBE_STEP", "")
TP8_CALIBRATION = bool(CALIBRATION and SIZE == 8 and environ.get("OSDI_TP8_CALIBRATION_ONLY") == "1")
if TP8_CALIBRATION:
    if any(environ.get(v) for v in VARIABLES.values()):
        raise ValueError("Dedicated TP8 calibration must not load a TP2 price book")
    if not environ.get("OSDI_TP8_PRICE_PROBE_JSON"):
        raise ValueError("TP8 calibration requires bounded measurement receipts")
if CALIBRATION and (not (TP8_CALIBRATION or (SIZE == 2 and environ.get("OSDI_TP2_CALIBRATION_ONLY") == "1")) or
                    CALIBRATION not in ("admission:native", "admission:rolling", "cohort:rolling", "cohort:attach")):
    raise ValueError("TP2 calibration control requires a dedicated qualified worker")
if COHORT_PROBE_STEP and (not CALIBRATION.startswith("cohort:") or not COHORT_PROBE_STEP.isdecimal()):
    raise ValueError("decode progress targeting is valid only for a controlled cohort price run")


def digest(data):
    return sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def interval(values):
    return (isinstance(values, list) and len(values) == 2 and
            all(type(v) in (int, float) and isfinite(v) for v in values) and values[0] <= values[1])


def comparable_shape(site, shape, dimensions):
    stable = deepcopy(shape)
    if site == "cohort":
        rows = stable.get("rows", ())
        if dimensions == [["rows", i, field] for i in range(len(rows)) for field in (1, 2)] and rows:
            # One decode step advances all rows together. Keep relative
            # position, exact stopping boundary and allocator page geometry.
            # The independent coordinate is the first row's produced count.
            if any(type(r[1]) is not int or type(r[2]) is not int or r[1] < 0 or r[2] < 2 for r in rows):
                return None
            step = rows[0][1]
            for row in rows:
                so_far, left = row[1:3]
                row[1:3] = [so_far - step, so_far + left]
                position = row[0] + so_far
                row.append([(position - 1) // SHARD[-1], position // SHARD[-1]])
            return stable, (step,)
    if len(dimensions) != 1:
        return None
    values = []
    for path in dimensions:
        try:
            group, index, field = path
            legal = (site == "cohort" and group == "rows" and field == 2) or (
                site == "admission" and group in {"ordered_peers", "accepted_prefills", "queued_consumers"}
                and field in {"output_so_far", "outputs_left"})
            if not legal or type(index) is not int or index < 0:
                return None
            row = stable[group][index]
            value = row[field]
            if type(value) is not int or value < (2 if site == "cohort" else 0):
                return None
            row[field] = None
            values.append(value)
        except (ValueError, TypeError, KeyError, IndexError):
            return None
    return stable, tuple(values)


def range_calibration(row, site):
    dimensions = row["dimensions"]
    # Use actual measurements on both ends of one dimension. More than one
    # varying dimension would need independent coverage of their interaction.
    if not dimensions or len(row["samples"]) < 3:
        raise ValueError("TP2 range price needs two boundaries and an interior check")
    anchored = comparable_shape(site, row["shape"], dimensions)
    if anchored is None:
        raise ValueError("TP2 range cannot omit query geometry or stage boundaries")
    skeleton, _ = anchored
    levels = set()
    receipts = set()
    bounds = {}
    ordered = {}
    for entry in row["samples"]:
        matched = comparable_shape(site, entry["shape"], dimensions)
        if matched is None or matched[0] != skeleton or matched[1][0] in levels:
            raise ValueError("incompatible TP2 range observations")
        source = entry["source_receipts"]
        if (len(source) != 4 or len(set(source)) != 4 or receipts.intersection(source)
                or not all(sha(value) for value in source)
                or set(entry["alternatives"]) != set(row["alternatives"])
                or not all(interval(value) for value in entry["alternatives"].values())):
            raise ValueError("TP2 range observations must have distinct paired receipts and action coverage")
        levels.add(matched[1][0])
        ordered[matched[1][0]] = entry["alternatives"]
        receipts.update(source)
        for action, (lo, hi) in entry["alternatives"].items():
            old_lo, old_hi = bounds.get(action, (lo, hi))
            bounds[action] = [min(old_lo, lo), max(old_hi, hi)]
    if row["alternatives"] != bounds:
        raise ValueError("TP2 range price must use the union of its measured intervals")
    for action in bounds:
        observations = [ordered[step][action] for step in sorted(ordered)]
        directions = {1 if a[1] < b[0] else -1 for a,b in zip(observations, observations[1:])
                      if a[1] < b[0] or b[1] < a[0]}
        if len(directions) > 1:
            raise ValueError("TP2 range measurements reverse beyond their uncertainty")
    return skeleton, min(levels), max(levels), sorted(receipts)


def validate(profile, site):
    if (not isinstance(profile, dict) or profile.get("schema") not in (SCHEMA, RANGE_SCHEMA) or profile.get("site") != site
            or profile.get("horizon") != WORLDS[site] or not sha(profile.get("worker_geometry_sha256"))
            or not sha(profile.get("kernel_seed_sha256")) or profile.get("shard") != SHARD
            or sorted(profile.get("orders", ())) != ["AB", "BA"]):
        raise ValueError("unqualified TP2 paired price metadata")
    devices = profile.get("devices", ())
    if (len(devices) != 2 or len(set(devices)) != 2 or
            any(not isinstance(p, str) or not p.startswith("GPU-") for p in devices)):
        raise ValueError("TP2 price requires two distinct physical GPU UUIDs")
    caps = profile.get("caps", {})
    if (set(caps) != {"native_slots", "gg_slab_bytes", "graph_limit_bytes"}
            or not all(type(v) is int and v > 0 for v in caps.values())):
        raise ValueError("unqualified TP2 price budget")
    groups = profile.get("required_triton_groups", ())
    for key, name, file_sha in groups:
        if (not re.fullmatch("[A-Z2-7]{52}|[a-f0-9]{64}", key)
                or not re.fullmatch("[A-Za-z0-9_]+\.cubin", name) or not sha(file_sha)):
            raise ValueError("invalid required TP2 Triton group")
    rows = profile.get("rows", ())
    seen = set()
    for row in rows:
        key = canonical(row["shape"])
        if key in seen:
            raise ValueError("duplicate TP2 price row")
        seen.add(key)
        if (not row["alternatives"] or row["default"] in row["alternatives"] or
                any(not interval(value) for value in row["alternatives"].values()) or
                len(row["source_receipts"]) != 4 or len(set(row["source_receipts"])) != 4 or
                not all(sha(value) for value in row["source_receipts"])):
            raise ValueError("unqualified TP2 price row")
        if "dimensions" in row or "samples" in row:
            if profile["schema"] != RANGE_SCHEMA or not {"dimensions", "samples"} <= row.keys():
                raise ValueError("TP2 range requires its own price schema")
            range_calibration(row, site)
    if not seen:
        raise ValueError("empty TP2 price book")
    return profile


def load(site):
    if SIZE == 1:
        return None, None
    var = VARIABLES[site]
    path, seal = environ.get(var), environ.get(var + "_SHA256")
    if not path and not seal:
        return None, None
    if not path or not sha(seal):
        raise ValueError(f"incomplete TP2 price seal for {var}")
    data = Path(path).read_bytes()
    if digest(data) != seal:
        raise ValueError(f"TP2 price seal mismatch for {var}")
    return validate(json.loads(data), site), seal


class Source:
    def __init__(self, site):
        self.site = site
        self.calibration = ("cohort:rolling" if TP8_CALIBRATION and CALIBRATION == "admission:rolling" and site == "cohort" else CALIBRATION)
        self.profile, self.seal = load(site)
        self._known_kernels = set()
        self._ranges = [(row, range_calibration(row, site)) for row in (self.profile or {}).get("rows", ())
                        if "dimensions" in row]
        self._emitted_missing = set()
        if self.profile is not None and CALIBRATION:
            raise ValueError("install TP2 prices after the controlled calibration")

    def enabled(self):
        return self.profile is not None or self.calibration.startswith(self.site + ":")

    def quote(self, scope, shape, default, actions, allocator, device, emit):
        site = self.site
        if not self.enabled():
            return {}, None, "no_tp2_price", None
        shape = common("price_shape_" + site, scope, shape)
        if shape is None:
            return {}, None, "different_or_unknown_rank_shape", None
        if site == "cohort" and COHORT_PROBE_STEP and shape["rows"][0][1] != int(COHORT_PROBE_STEP):
            return {}, None, "outside_controlled_probe_step", None
        platform = snapshot(scope, site, allocator, device)
        if self.calibration.startswith(site + ":"):
            override = self.calibration.split(":",1)[1]
            if override == "attach" and site == "cohort":
                # One mapping only. A separate calibrated fixture is needed
                # when it has several eligible aliases or atomic bundles.
                alternatives = tuple(k for k in actions if k != default)
                override = alternatives[0] if len(alternatives) == 1 else None
            if override not in actions:
                return {}, None, "calibration_action_unavailable", None
            emit("history_tp2_price_probe", site=site, fixed_action=override, default=default,
                 scope=scope, shape=shape, platform=platform, actions=actions, quote_monotonic_ns=monotonic_ns())
            return {}, None, "controlled_tp2_calibration", override
        if not same_boundary(platform, self.profile):
            return {}, None, "different_live_tp2_platform", None
        local_ready = self.kernels_ready()
        if not all(gather("price_kernel_readiness_" + site, scope, local_ready)):
            return {}, None, "tp2_calibrated_kernel_not_ready", None
        candidates = [(row, row["source_receipts"]) for row in self.profile["rows"]
                      if "dimensions" not in row and row["shape"] == shape and row["default"] == actions[default]]
        for row, (key, low, high, receipts) in self._ranges:
            current = comparable_shape(site, shape, row["dimensions"])
            if current is not None and current[0] == key and low <= current[1][0] <= high and row["default"] == actions[default]:
                candidates.append((row, receipts))
        if not candidates:
            witness = canonical((scope, shape, actions))
            if len(self._emitted_missing) < 128 and witness not in self._emitted_missing:
                self._emitted_missing.add(witness)
                emit("history_tp2_price_shape_uncovered", site=site, scope=scope, shape=shape,
                     default=default, actions=actions)
            return {}, None, "no_exact_tp2_shape" if not self._ranges else "no_measured_tp2_shape", None
        paired = {}
        sources = set()
        for key, mapping in actions.items():
            if key == default:
                continue
            observations = [row["alternatives"].get(mapping) for row, _ in candidates]
            if all(bounds is not None for bounds in observations):
                paired[key] = [min(bounds[0] for bounds in observations),
                               max(bounds[1] for bounds in observations)]
                sources.update(seal for _, seals in candidates for seal in seals)
        if not paired:
            return {}, None, "no_matching_tp2_alternative", None
        evidence = dict(price_source=self.seal, source_receipts=sorted(sources),
                        scope=WORLDS[site], calibration_orders=self.profile["orders"],
                        calibration_kernel_seed_sha256=self.profile["kernel_seed_sha256"],
                        runtime_kernel_seed_sha256=platform["kernel_seed_sha256"])
        return paired, evidence, "matched_tp2_paired_ms", None


    def kernels_ready(self):
        store = environ.get("TRITON_CACHE_DIR")
        for key, name, seal in self.profile.get("required_triton_groups", []):
            if (key, name, seal) in self._known_kernels:
                continue
            if not store:
                return False
            file = Path(store) / key / name
            if not file.is_file() or digest(file.read_bytes()) != seal:
                return False
            self._known_kernels.add((key, name, seal))
        return True


def same_boundary(live, recorded):
    identity = ("devices", "worker_geometry_sha256", "shard")
    capacity = ("gg_slab_bytes", "graph_limit_bytes")
    return (all(live[key] == recorded[key] for key in identity)
            and all(live["caps"][key] == recorded["caps"][key] for key in capacity))


def snapshot(scope, site, allocator, device):
    import torch

    props = torch.cuda.get_device_properties(device)
    uuid = str(getattr(props, "uuid", ""))
    if uuid and not uuid.startswith("GPU-"):
        uuid = "GPU-" + uuid
    devices = list(gather("price_platform_" + site, scope, uuid))
    shard = SHARD
    if TP8_CALIBRATION:
        from osdi_tp8_geometry import profile_geometry, PAGE
        g = profile_geometry()
        if g.tp != SIZE or len(devices) != SIZE or len(set(devices)) != SIZE:
            raise ValueError("TP8 calibration geometry/device mismatch")
        shard = dict(tp=g.tp, q_heads=g.q_heads, kv_heads=g.kv_heads, kv_replicas=g.kv_replicas, dense_layers=list(g.dense_ids), gdn_layers=list(g.gdn_ids), head_dim=g.width, page_size=PAGE, gdn_key_heads=g.gdn_key_heads, gdn_value_heads=g.gdn_value_heads)
    return dict(devices=devices, shard=shard,
                worker_geometry_sha256=environ.get("OSDI_TP2_PRICE_GEOMETRY_SHA256"),
                kernel_seed_sha256=environ.get("OSDI_TP2_PRICE_SEED_SHA256"),
                caps=dict(native_slots=getattr(allocator,"size_full",getattr(allocator,"size",None)),
                          gg_slab_bytes=(int(environ["OSDI_TP_STORAGE_GG_SLAB_MIB"])*2**20 if TP8_CALIBRATION else 384*2**20),
                          graph_limit_bytes=int(environ["OSDI_MISSING_DECODE_GRAPH_EXTRA_BYTES"])))


def remaining(req):
    return req.sampling_params.max_new_tokens - len(req.output_ids)


def stop_free(req):
    p = req.sampling_params
    return p.ignore_eos and not (p.stop_token_ids or p.stop_strs or p.stop_regex_strs)


def admission_shape(adder, req, running, waiter, key, *, free, native_demand):
    prefill = tuple(adder.can_run_list)
    existing = {id(row) for row in (req, *running, *prefill)}
    waiting = tuple(row for row in getattr(adder, "_osdi_route_waiters", ()) if id(row) not in existing)
    if (not (0 if TP8_CALIBRATION else 1) <= len(running) <= 4 or req.output_ids
            or (waiter is not None and id(waiter) not in existing and all(waiter is not row for row in waiting))
            or any(r.finished() for r in (*prefill, *waiting))
            or len(waiting) + len(prefill) != adder.waiting_queue_len - 1
            or not all(stop_free(r) for r in (req, *running, *prefill, *waiting))):
        return None
    page = adder.page_size
    growth = sum(-(-remaining(peer) // page) * page for peer in running)
    if (any(getattr(peer, "_osdi_host_resident", None) is not None for peer in running)
            or free < native_demand + growth + page):
        return None
    if TP8_CALIBRATION or len(running) > 1 or prefill or waiting or (waiter is not None and waiter is not req):
        # Preserve row order and the same group-finish objective. Price files
        # must contain this exact new shape from a paired TP2 measurement.
        def progress(rows):
            return [dict(output_so_far=len(row.output_ids), outputs_left=remaining(row),
                         full_input=len(row.full_untruncated_fill_ids)) for row in rows]
        return dict(admission=key, ordered_peers=progress(running),
                    accepted_prefills=progress(prefill), queued_consumers=progress(waiting),
                    pending_ordinary_uploads=key["other_ordinary_uploads"],
                    marginal_growth_covered=True)
    peer, = running
    return dict(admission=key, peer_output_so_far=len(peer.output_ids),
                peer_outputs_left=remaining(peer), peer_full_input=len(peer.full_untruncated_fill_ids),
                pending_ordinary_uploads=key["other_ordinary_uploads"],
                marginal_growth_covered=True)


def requests(batch):
    return tuple(r for r in batch.reqs if not r.finished())


def cohort_shape(batch, plan):
    reqs = requests(batch)
    ranks = {r.rid:i for i,r in enumerate(reqs)}
    if len(ranks) != len(reqs) or not all(stop_free(r) for r in reqs):
        return None, {}
    history = {}
    for obj, _, _, _, _, _, lease in plan.snapshot[1]:
        shape = obj["shape"]
        if obj["id"] not in ranks:
            return None, {}
        history[ranks[obj["id"]]] = [shape.head, shape.missing, shape.tail, lease.pages if lease else 0]
    alternatives = {}
    for key, alias in plan.choices.items():
        limits, coverage = plan.facts["plans"][key], plan.facts["query_coverage"][key]
        if any(r not in ranks for lease in alias.values() for r in lease.readers):
            return None, {}
        mapped = sorted([ranks[rid], lease.pages, sorted(ranks[r] for r in lease.readers)]
                        for rid, lease in alias.items())
        alternatives[key] = canonical(dict(alias=mapped, work={k:limits[k] for k in LIMITS},
                                           coverage={k:coverage[k] for k in WORK},
                                           common=[[b,e,[ranks[r] for r in rr]]
                                                   for b,e,rr in limits["shared_ranges"]]))
    if not TP8_CALIBRATION and any(plan.facts["plans"][action]["new_pages"] != 0 for action in alternatives):
        return None, {}
    # The mutable fill array also carries old output IDs after a rematch.
    # Use the actual immutable input; output progress is a separate field.
    rows = [[len(r.origin_input_ids), len(r.output_ids), remaining(r), history.get(i)]
            for i,r in enumerate(reqs)]
    return dict(rows=rows, candidates=sorted(alternatives.values())), alternatives
