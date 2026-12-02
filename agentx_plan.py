"""Select closed Weka trace windows, compose a workload, and project its pressure."""
import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import random

from osdi_tp8_geometry import PAGE, profile_geometry, require

BLOCK = 64


@dataclass(frozen=True)
class Call:
    index: str
    group: int
    agent: str
    start: int
    end: int
    model: str
    blocks: tuple
    inputs: int
    outputs: int


def calls(trace, context):
    require(trace["hash_id_scope"] == "local" and trace["block_size"] == BLOCK,
            "expected Weka session-local 64-token blocks")

    def parse(row, outer, agent="", marker=0, inner=None):
        start = row["t"]
        duration = row.get("api_time")
        length, output, hashes = row["in"], row["out"], row.get("hash_ids", [])
        if (not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0
                or not isinstance(start, (float, int)) or not math.isfinite(start) or start < 0
                or type(length) is not int or type(output) is not int or min(length, output) <= 0
                or length + output > context or not hashes or any(type(value) is not int for value in hashes)):
            return None
        if agent and start + .001 < marker:
            start += marker
        begin, end = round(start * 1000), round((start + duration) * 1000)
        if end <= begin:
            return None
        name = f"r{outer}" if inner is None else f"r{outer}-{inner}"
        return Call(name, outer, agent, begin, end, row["model"], tuple(hashes), length, output)

    result = []
    for index, entry in enumerate(trace["requests"]):
        if entry["type"] == "subagent":
            rows = [parse(row, index, entry["agent_id"], entry["t"], inner)
                    for inner, row in enumerate(entry["requests"])]
            result.append(("agent", rows))
        else:
            require(entry["type"] in {"n", "s"}, "unsupported Weka request type")
            result.append(("main", [parse(entry, index)]))
    return result


def common(*rows):
    if len({row.model for row in rows}) != 1:
        return 0
    count = min(min(len(row.blocks) - 1, row.inputs // BLOCK) for row in rows)
    for i in range(count):
        if len({row.blocks[i] for row in rows}) != 1:
            count = i
            break
    return count * BLOCK // PAGE * PAGE


def window(trace_id, groups, begin, end, role):
    entries = groups[begin:end + 1]
    rows = [row for _, group in entries for row in group]
    if not rows or any(not group for _, group in entries) or any(row is None for row in rows):
        return None
    if entries[0][0] != "main" or entries[-1][0] != "main":
        return None
    focus, overlap, shared, pair = rows[-1].start, 0, common(rows[0], rows[-1]), None
    if role == "fork":
        readers = [row for row in rows if row.agent]
        anchor = next(row for row in reversed(rows[:-1]) if not row.agent)
        if rows[-1].start < max(row.end for row in [anchor, *readers]):
            return None
        for left, right in combinations(readers, 2):
            start, finish = max(left.start, right.start), min(left.end, right.end)
            if left.group == right.group or left.agent == right.agent or start >= finish:
                continue
            if not common(left, right):
                continue
            before = min(left.start, right.start)
            prefix = max((common(donor, left, right) for donor in rows if donor.end <= before), default=0)
            if prefix > 0 and (finish - start, prefix) > (overlap, shared):
                focus, overlap, shared = start, finish - start, prefix
                pair = (left.index, right.index)
        if pair is None:
            return None
    elif len(rows) != 2 or rows[1].start < rows[0].end or (role == "return" and not shared):
        return None
    gap = rows[-1].start - rows[0].end
    if role == "return" and gap <= 0:
        return None
    start = min(row.start for row in rows)
    try:
        compile_window(rows, role, 0, "check")
    except ValueError:
        return None
    return dict(trace=trace_id, begin=begin, end=end, role=role, calls=len(rows),
                span_ms=max(row.end for row in rows) - start, focus_ms=focus - start,
                shared_tokens=shared, reader_overlap_ms=overlap, reader_pair=pair,
                return_gap_ms=gap if role == "return" else None)


def candidates(trace, context):
    groups = calls(trace, context)
    for i, (kind, _) in enumerate(groups[:-1]):
        if kind != "main":
            continue
        j = i + 1
        while j < len(groups) and groups[j][0] == "agent":
            j += 1
        if j == i + 1:
            for role in ("return", "peer"):
                result = window(trace["id"], groups, i, j, role)
                if result:
                    yield result
        elif j >= i + 3 and j < len(groups):
            begin = i - 1 if i > 0 and groups[i - 1][0] == "main" else i
            result = window(trace["id"], groups, begin, j, "fork")
            if result is None and begin != i:
                result = window(trace["id"], groups, i, j, "fork")
            if result:
                yield result


def suggested(catalogue):
    # Offer a starting window. Operators can add any number of independent sessions.
    if not all(catalogue.values()):
        return []
    peer_sources = {row["trace"] for row in catalogue["peer"]}
    return_sources = {row["trace"] for row in catalogue["return"]}
    sources = peer_sources | return_sources
    forks = (row for row in catalogue["fork"] if peer_sources != {row["trace"]}
             and return_sources != {row["trace"]} and len(sources) - (row["trace"] in sources) >= 2)
    fork = max(forks, key=lambda row: (
        row["reader_overlap_ms"] / row["span_ms"], row["shared_tokens"], -row["span_ms"]), default=None)
    if fork is None:
        return []
    return_sources.discard(fork["trace"])
    peers = (row for row in catalogue["peer"] if row["trace"] != fork["trace"]
             and return_sources != {row["trace"]})
    peer = min(peers, key=lambda row: row["span_ms"], default=None)
    if peer is None:
        return []
    returns = (row for row in catalogue["return"] if row["trace"] not in {fork["trace"], peer["trace"]})
    revisit = max(returns, key=lambda row: (
        min(row["return_gap_ms"], fork["span_ms"]) * row["shared_tokens"], -row["span_ms"]), default=None)
    if revisit is None:
        return []
    focus = max(row["focus_ms"] for row in (fork, peer, revisit))
    return [dict(trace=row["trace"], begin=row["begin"], end=row["end"], role=row["role"],
                 offset_ms=focus - row["focus_ms"]) for row in (fork, peer, revisit)]


def scan(source, context):
    pool = {role: [] for role in ("fork", "peer", "return")}
    checksum = sha256()
    with source.open("rb") as stream:
        for line in stream:
            checksum.update(line)
            for row in candidates(json.loads(line), context):
                pool[row["role"]].append(row)
    return dict(source_sha256=checksum.hexdigest(), context=context,
                suggested_plan=suggested(pool), candidates=pool)


def compile_window(rows, role, offset, salt):
    first = min(row.start for row in rows)
    parent, terminals, previous_child = None, [], {}
    compiled = []

    def edge(previous, row):
        event = "end" if previous.end <= row.start else "start"
        delta = row.start - (previous.end if event == "end" else previous.start)
        require(delta >= 0, "invalid Weka dependency clock")
        return dict(id=f"{salt}-{previous.index}", at=event, delay_s=delta / 1000)

    for row in rows:
        join = not row.agent and bool(terminals)
        if row.agent:
            require(parent is not None, "incomplete fork anchor")
            prior = previous_child.get(row.group, parent)
            after = [edge(prior, row)]
            if row.group in previous_child:
                terminals.remove(prior)
            previous_child[row.group] = row
            terminals.append(row)
        else:
            predecessors = [parent, *terminals] if parent is not None else []
            if join:
                barrier = row.start - max(p.end for p in predecessors)
                require(barrier >= 0, "join runs before the last branch ends")
                after = [dict(id=f"{salt}-{p.index}", at="end", delay_s=barrier / 1000) for p in predecessors]
            else:
                after = [edge(p, row) for p in predecessors]
            terminals.clear()
            parent = row
        start = offset + row.start - first
        compiled.append((dict(id=f"{salt}-{row.index}", arrival_s=start / 1000,
                              after=after, salt=salt, segment=salt, join=join,
                              max_new_tokens=row.outputs), row, start, start + row.end - row.start, role))
    require(not terminals, "incomplete fork join")
    return compiled


def project(compiled, slots, forks):
    page_sets = {}
    for wire, row, *_ in compiled:
        prior = sha256(repr((wire["salt"], row.model)).encode()).digest()
        whole = min(row.inputs // BLOCK, len(row.blocks) - 1) // (PAGE // BLOCK)
        pages = set()
        for i in range(whole):
            blocks = row.blocks[i * (PAGE // BLOCK):(i + 1) * (PAGE // BLOCK)]
            prior = sha256(prior + repr(blocks).encode()).digest()
            pages.add(prior)
        rest = row.inputs + row.outputs - whole * PAGE
        pages.update((wire["id"], i) for i in range((rest + PAGE - 1) // PAGE))
        page_sets[wire["id"]] = pages

    returns = []
    short = {}
    for wire, row, start, end, role in compiled:
        if role != "return":
            continue
        if wire["segment"] not in short:
            short[wire["segment"]] = row, end
            continue
        producer, previous_end = short[wire["segment"]]
        intervening = set().union(*(page_sets[other["id"]] for other, _, _, done, _ in compiled
                                    if other["segment"] != wire["segment"] and previous_end < done <= start))
        intervening_tokens = len(intervening) * PAGE
        returns.append(dict(request=wire["id"], gap_s=(start - previous_end) / 1000,
                            reusable_prefix_tokens=common(producer, row),
                            intervening_unique_tokens_with_output_reserve=intervening_tokens,
                            intervening_to_native_pool=intervening_tokens / slots))

    above, joint, joint_above, peak, peak_calls = 0, 0, 0, 0, 0
    bounds = sorted({at for _, _, start, end, _ in compiled for at in (start, end)})
    for start, end in zip(bounds, bounds[1:]):
        live = [(wire, role) for wire, _, lo, hi, role in compiled if lo <= start < hi]
        ids = {wire["id"] for wire, _ in live}
        pages = set().union(*(page_sets[key] for key in ids))
        used = len(pages) * PAGE
        peer = any(role == "peer" for _, role in live)
        paired = peer and any(set(pair) <= ids for pair in forks)
        span = end - start
        peak = max(peak, used)
        peak_calls = max(peak_calls, len(ids))
        above += span if used > slots else 0
        joint += span if paired else 0
        joint_above += span if paired and used > slots else 0
    return dict(native_slots=slots, peak_unique_tokens_with_output_reserve=peak, peak_active_requests=peak_calls,
                peak_to_native_pool=peak / slots,
                above_pool_s=above / 1000, pair_with_ordinary_s=joint / 1000,
                pair_with_ordinary_above_pool_s=joint_above / 1000,
                fork_reader_pairs=forks, return_windows=returns, source_clock_projection=True)


@lru_cache(maxsize=8192)
def synthetic_block(namespace, block):
    seed = sha256(repr((namespace, block)).encode()).digest()
    rng = random.Random(seed)
    return tuple(rng.randrange(256, 20000) for _ in range(BLOCK))


def short_window(compiled, forks):
    """Keep the focal fork and revisit, along with traffic contributing to their pressure."""
    groups = {}
    by_id = {}
    for item in compiled:
        wire = item[0]
        groups.setdefault((item[4], wire["segment"]), []).append(item)
        by_id[wire["id"]] = item
    best = None
    for pair in forks:
        left, right = (by_id[key] for key in pair)
        fork = groups["fork", left[0]["segment"]]
        lo, hi = max(left[2], right[2]), min(left[3], right[3])
        donors = [x for x in fork if x[3] <= min(left[2], right[2])]
        donor = max(donors, key=lambda x: common(x[1], left[1], right[1]))
        for (role, _), peers in groups.items():
            if role != "peer":
                continue
            for peer in peers:
                if min(hi, peer[3]) <= max(lo, peer[2]):
                    continue
                for (kind, _), revisit in groups.items():
                    if kind != "return":
                        continue
                    rows = fork + peers + revisit
                    origin = min(x[2] for x in rows)
                    span = max(x[3] for x in rows) - origin
                    churn = any(revisit[0][3] < x[3] <= revisit[1][2] for x in fork + peers)
                    score = (not churn, span, sum(x[1].outputs for x in rows))
                    if best is None or score < best[0]:
                        focus = dict(producer=donor[0]["id"], readers=pair, peer=peer[0]["id"],
                                     join=fork[-1][0]["id"], return_seed=revisit[0][0]["id"],
                                     revisit=revisit[1][0]["id"])
                        best = score, rows, origin, focus
    require(best is not None, "no overlapping fork/peer/return window; align the independent peer with the readers")
    _, core, _, focus = best
    segments = {row[0]["segment"] for row in core}
    left, right = (by_id[key] for key in focus["readers"])
    overlap = max(left[2], right[2]), min(left[3], right[3])
    gap = by_id[focus["return_seed"]][3], by_id[focus["revisit"]][2]
    keep = {row[0]["id"] for row in core}
    for (role, segment), group in groups.items():
        if segment in segments:
            continue
        active = [i for i, (_, _, start, end, _) in enumerate(group)
                  if any(start < hi and end > lo and lo < hi for lo, hi in (overlap, gap))]
        if active:
            # Preserve a whole fork/join, or the ordinary chain through its last contributing call.
            selected = group if role == "fork" else group[:active[-1] + 1]
            keep.update(row[0]["id"] for row in selected)
    rows = [row for row in compiled if row[0]["id"] in keep]
    origin = min(row[2] for row in rows)
    shifted = [(dict(w, arrival_s=(start-origin)/1000), row, start-origin, end-origin, role)
               for w, row, start, end, role in rows]
    shifted[0][0]["pressure_focus"] = focus
    return shifted, [pair for pair in forks if set(pair) <= keep]


def build(source, plan, slots, spacing, *, pilot=False):
    picked = plan["suggested_plan"]
    require(isinstance(picked, list) and {p["role"] for p in picked} == {"fork", "return", "peer"},
            "plan must include a closed fork, a long return, and an ordinary peer")
    wanted = {p["trace"] for p in picked}
    checksum = sha256()
    records = {}
    with source.open("rb") as stream:
        for line in stream:
            checksum.update(line)
            # The ID is near the start of each public JSONL record.
            if any(ident.encode() in line[:1024] for ident in wanted):
                trace = json.loads(line)
                if trace["id"] in wanted:
                    records[trace["id"]] = calls(trace, plan["context"])
    require(checksum.hexdigest() == plan["source_sha256"] and records.keys() == wanted,
            "source trace contents or selected sessions changed")
    compiled, forks, claims = [], [], Counter()
    for i, choice in enumerate(picked):
        trace, begin, end, role = (choice[k] for k in ("trace", "begin", "end", "role"))
        require(type(begin) is int and type(end) is int and 0 <= begin < end < len(records[trace])
                and type(choice["offset_ms"]) is int and choice["offset_ms"] >= 0, "invalid window bounds or offset")
        require(not any((trace, j) in claims for j in range(begin, end + 1)), "overlapping source windows")
        claims.update((trace, j) for j in range(begin, end + 1))
        witness = window(trace, records[trace], begin, end, role)
        require(witness is not None, f"{role} window no longer qualifies")
        salt = f"session-{i}"
        rows = [row for _, group in records[trace][begin:end + 1] for row in group]
        compiled.extend(compile_window(rows, role, round(choice["offset_ms"] * spacing), salt))
        if witness["reader_pair"]:
            forks.append([f"{salt}-{key}" for key in witness["reader_pair"]])
    if pilot:
        compiled, forks = short_window(compiled, forks)
    projection = project(compiled, slots, forks)
    projection["source_span_s"] = (max(x[3] for x in compiled) - min(x[2] for x in compiled)) / 1000
    if pilot:
        projection["pressure_focus"] = compiled[0][0]["pressure_focus"]
    return compiled, projection


def write_wire(path, compiled):
    with path.open("x") as output:
        output.write("[\n")
        for i, (wire, row, *_) in enumerate(compiled):
            ids = []
            namespace = (wire["salt"], row.model)
            # Weka exposes anonymous hashes. Render the final uncertain block
            # and any unrecorded suffix as deterministic request-private IDs.
            whole = max(0, min(len(row.blocks) - 1, row.inputs // BLOCK))
            for block in row.blocks[:whole]:
                ids.extend(synthetic_block(namespace, block))
            for tail in range((row.inputs - len(ids) + BLOCK - 1) // BLOCK):
                ids.extend(synthetic_block(wire["id"], tail))
            output.write(("," if i else "") + json.dumps(dict(wire, input_ids=ids[:row.inputs]), separators=(",", ":")) + "\n")
        output.write("]\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    find = commands.add_parser("scan", help="catalogue closed fork, long-return and ordinary windows")
    find.add_argument("trace", type=Path)
    find.add_argument("--context", type=int, default=profile_geometry().context)
    find.add_argument("--out", type=Path, required=True)
    make = commands.add_parser("build", help="project the selected workload and optionally write replay JSON")
    make.add_argument("trace", type=Path)
    make.add_argument("--plan", type=Path, required=True)
    make.add_argument("--native-slots", type=int, required=True)
    make.add_argument("--root-spacing-scale", type=float, default=1.)
    make.add_argument("--out", type=Path)
    make.add_argument("--pilot", action="store_true", help="emit only one closed pressure window from this plan")
    args = parser.parse_args()
    if args.action == "scan":
        require(0 < args.context <= profile_geometry().context, "invalid model context")
        report = scan(args.trace, args.context)
        with args.out.open("x") as output:
            json.dump(report, output, indent=2)
        print(json.dumps({role: len(rows) for role, rows in report["candidates"].items()}))
    else:
        require(args.native_slots > 0 and args.native_slots % PAGE == 0
                and math.isfinite(args.root_spacing_scale) and args.root_spacing_scale > 0,
                "native slots must be page aligned and root spacing positive")
        plan = json.loads(args.plan.read_bytes())
        compiled, projection = build(args.trace, plan, args.native_slots, args.root_spacing_scale, pilot=args.pilot)
        if args.out:
            require(projection["pair_with_ordinary_s"] > 0, "schedule has no projected shared pair with ordinary traffic")
            write_wire(args.out, compiled)
        print(json.dumps(dict(requests=len(compiled), **projection), indent=2))


if __name__ == "__main__":
    main()
