"""Frozen synthetic pressure fixture and append-only SSE receipts."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from threading import Condition
import time
from urllib.request import Request, urlopen

from assemble import digest, write_json
from evidence import wait_drain
from osdi_tp8_geometry import PAGE, profile_geometry, require

EVENT_FIELDS = {"start": "start_mono_ns", "first_token": "first_mono_ns", "end": "ended_mono_ns"}


def ids(label, length):
    rng = random.Random(label)
    return [rng.randrange(256, 20000) for _ in range(length)]


def token_hash(tokens):
    return sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def sse_update(row, rid, tokens, previous):
    meta = row.get("meta_info")
    require(isinstance(meta, dict) and meta.get("id") == rid and "error" not in row, f"{rid}: SSE error")
    count = meta.get("completion_tokens")
    require(type(count) is int and count >= previous, f"{rid}: SSE count regressed")
    payload = row.get("output_ids", [])
    require(isinstance(payload, list) and all(type(x) is int for x in payload), f"{rid}: malformed output IDs")
    if len(payload) == count - previous:
        tokens.extend(payload)
    elif len(payload) == count and payload[:previous] == tokens:
        tokens[:] = payload
    else:
        raise ValueError(f"{rid}: output IDs cannot be reconciled with {count} completion tokens")
    return count, meta


def cache_tokens(meta, counts):
    """Preserve cache provenance even when later SSE chunks omit the fields."""
    for kind, value in (meta.get("cached_tokens_details") or {}).items():
        if kind in {"host", "device", "storage"} and type(value) is int and value >= 0:
            counts[kind] = max(value, counts.get(kind, 0))
    total = meta.get("cached_tokens", 0)
    if type(total) is int and total >= 0:
        counts["total"] = max(total, counts.get("total", 0))


class Stream:
    def __init__(self, run, port, max_clients=12, progress_peer=None):
        self.run, self.url = run, f"http://127.0.0.1:{port}/generate"
        self.cv = Condition()
        self.out, self.contract, self.progress = {}, {}, {}
        self.events = {}
        self.progress_peer = progress_peer
        self.peer_updates = []
        (run / "sse").mkdir()
        self.pool = ThreadPoolExecutor(max_workers=max_clients)

    def send(self, name, prompt, new, salt="osdi122b-smoke", expectation=None):
        rid = f"smoke-{name}"
        require(name not in self.contract, f"duplicate request {name}")
        body = dict(input_ids=prompt, rid=rid, extra_key=salt, stream=True,
                    sampling_params=dict(temperature=0, ignore_eos=True, max_new_tokens=new))
        self.contract[name] = dict(rid=rid, prompt_tokens=len(prompt), input_sha256=token_hash(prompt),
                                   max_new_tokens=new, salt=salt)
        if expectation is not None:
            self.contract[name]["cache_expectation"] = expectation
        return self.pool.submit(self._request, name, rid, body)

    def _request(self, name, rid, body):
        encoded = json.dumps(body, separators=(",", ":")).encode()
        path = self.run / "sse" / f"{name}.sse"
        start = time.monotonic_ns()
        request = Request(self.url, encoded, headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
        with self.cv:
            self.events[name] = {"start": start / 1e9}
        tokens, count, meta, terminal, first, cache = [], 0, None, None, None, {}
        receipt = sha256()
        with path.open("wb") as log, urlopen(request, timeout=300) as reply:
            for line in reply:
                log.write(line)
                receipt.update(line)
                if not line.startswith(b"data:"):
                    continue
                value = line[5:].strip()
                if value == b"[DONE]":
                    terminal = time.monotonic_ns(), time.time_ns()
                    break
                previous = count
                count, meta = sse_update(json.loads(value), rid, tokens, count)
                if name == self.progress_peer and count > previous:
                    self.peer_updates.append(time.monotonic_ns())
                cache_tokens(meta, cache)
                if count:
                    first = first or time.monotonic_ns()
                    with self.cv:
                        self.events[name]["first_token"] = first / 1e9
                        self.progress[name] = count
                        self.cv.notify_all()
        require(terminal is not None and meta is not None and len(tokens) == body["sampling_params"]["max_new_tokens"],
                f"{rid}: missing successful SSE termination")
        result = dict(tokens=tokens, meta=meta, cache_tokens=cache, sse_sha256=receipt.hexdigest(), start_mono_ns=start,
                      first_mono_ns=first, ended_mono_ns=terminal[0], ended_ns=terminal[1])
        with self.cv:
            self.out[name] = result
            self.cv.notify_all()
        return result

    def event(self, name, at):
        with self.cv:
            return self.events.get(name, {}).get(at)

    def until_tokens(self, name, count, future):
        deadline = time.monotonic() + 300
        with self.cv:
            while self.progress.get(name, 0) < count:
                if future.done():
                    future.result()
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"{name} did not reach {count} output tokens")
                self.cv.wait(min(remaining, 1))

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        # The release of a dependent request must not wait for a rewrite of
        # every previous response. The raw stream already has its own journal.
        write_json(self.run / "requests.json", self.contract)
        write_json(self.run / "outputs.json", self.out)
        if self.progress_peer is not None:
            write_json(self.run / "peer-progress.json", self.peer_updates)


def smoke(run, port, profile, budget, ranks, *, full, alive=None):
    context, slots = profile["context"], profile["native_slots"]
    # The short fixture needs separate room for live pressure peers and rolling tails.
    seed = (context - 8 * PAGE) // PAGE * PAGE
    peer_length = min(seed, (slots - 8 * PAGE) // 4 // PAGE * PAGE)
    require(seed >= 8192 and seed + 8 * PAGE <= context
            and 0 < slots - 4 * peer_length < seed, "smoke profile cannot expose both private routes")
    branch_seed = seed
    peer_output = 384
    pure_reader_output, mixed_reader_output, second_reader_output = 320, 2048, 176
    if full:
        # Full's new rolling guard admits only a suffix that fits its GPU Q4
        # slab. Exercise that supported shape in this mechanism-only fixture;
        # preserve baseline fixtures and every formal AgentX request verbatim.
        from osdi_tp8_geometry import profile_geometry
        # Leave real native slots for peer decode growth, a small Device
        # head, and the private reader tail. The previous 97,792-token peers
        # left only 1,024 free slots and a negative admission budget. This is
        # only the mechanism fixture; frozen AgentX inputs are unchanged.
        peer_output = 1024
        native_tail_reserve = 48 * PAGE
        peer_length = (slots - 4 * peer_output - native_tail_reserve) // 4 // PAGE * PAGE
        require(4 * peer_length + 4 * peer_output + native_tail_reserve <= slots,
                "Full smoke tail reservation exceeds the native pool")
        kv_frame_bytes = 2 * profile_geometry().frames()["k"]
        slab_cap = (budget["slab_mib"] * 2**20 * 7 // 10 // kv_frame_bytes) * PAGE
        branch_seed = min(seed, (slab_cap - 8 * PAGE) // 4096 * 4096)
        require(branch_seed >= 8192 and 0 < slots - 4 * peer_length < branch_seed,
                "Full mechanism fixture cannot expose a supported rolling shape")
        # A private owner cannot publish its generated endpoint until it has
        # promoted to native. Keep the mixed publisher decoding after the
        # pressure peers can finish; its prior 320-token run ended too early.
        # This changes only the Full mechanism fixture, including its reference.
        require(mixed_reader_output >= peer_output + 4 * PAGE,
                "mixed publisher needs a decode window after pressure peers")
        page_ceil = lambda count: (count + PAGE - 1) // PAGE * PAGE
        mixed_head_tokens = page_ceil(4 * PAGE + 1 + 1)
        private_tail_tokens = sum(page_ceil(PAGE + n)
                                  for n in (max(pure_reader_output, mixed_reader_output), second_reader_output))
        require(mixed_head_tokens + private_tail_tokens <= native_tail_reserve,
                "Full mechanism native head/tails exceed the unchanged reservation")
        require(peer_length + peer_output <= context
                and branch_seed + PAGE + max(pure_reader_output, mixed_reader_output, second_reader_output) <= context
                and branch_seed + PAGE + mixed_reader_output + PAGE + 8 <= context,
                "Full mechanism producer/successor exceeds context")
        write_json(run / "smoke-plan.json", dict(
            purpose="Full mechanism coverage only; formal AgentX and baseline fixtures unchanged",
            cache_seed_tokens=seed, branch_seed_tokens=branch_seed,
            rolling_slab_cap_tokens=slab_cap, peer_tokens=peer_length,
            peer_output_tokens=peer_output, native_tail_reserve_tokens=native_tail_reserve,
            pure_reader0_output_tokens=pure_reader_output,
            mixed_reader0_output_tokens=mixed_reader_output,
            reader1_output_tokens=second_reader_output,
            planned_mixed_native_head_tokens=mixed_head_tokens,
            planned_private_native_tail_tokens=private_tail_tokens,
            prior_publication_limit="320-token private publisher finished before 1024-token peers; packed finish cannot publish generated endpoint",
            required_runtime_evidence="all-rank promotion before producer finish, generated endpoint publication, then same-RID successor Host restore ACK"))
    requests = Stream(run, port)
    def request(name, prompt, n=1, expectation=None):
        return requests.send(name, prompt, n, expectation=expectation).result(timeout=420)

    def settle():
        wait_drain(run, ranks, time.time(), alive=alive)

    try:
        cold = ids("cold-return", seed)
        request("ssd-seed", cold + [4500])
        settle()
        host_pressure = budget["host_kv_pages_per_rank"] * PAGE
        turnover = (host_pressure + slots + seed - 1) // seed
        arm = json.loads((run / "mounts.json").read_text())["arm"]
        if full or arm == "strong-gg":
            # Full and Strong-GG's Host mirror already includes native history.
            # Ten turnover requests in Strong-GG crossed the SSD cleaner's
            # high watermark and deleted all 1,016 target pages before revisit.
            # This dedicated mechanism probe revisits after Host eviction but
            # before exhausting SSD retention; runtime and formal inputs stay fixed.
            pressure = max(host_pressure, budget["host_states_per_rank"] * 4096, slots)
            turnover = (pressure + seed - 1) // seed
        if arm == "strong-gg":
            write_json(run / "ssd-mechanism-plan.json", dict(
                purpose="Exercise real SSD recovery before normal SSD eviction; retain original miss as an observed outcome",
                original_turnover=(host_pressure + slots + seed - 1) // seed,
                turnover=turnover, seed_tokens=seed, host_capacity_tokens=host_pressure,
                runtime_unchanged=True, formal_AgentX_unchanged=True))
        require(turnover <= 48, "smoke Host pressure exceeds the registered test bound")
        for i in range(turnover):
            request(f"ssd-turn-{i:02}", ids(f"ssd-turn-{i}", seed + PAGE))
            # Each producer owns real background writes before the next can evict it.
            settle()
        request("ssd-return", cold + ids("ssd-tail", PAGE), expectation={"tier": "storage", "min_tokens": PAGE})
        settle()
        host = ids("host-return", seed)
        request("host-seed", host + [4511])
        settle()
        for i in range((slots + seed - 1) // seed):
            request(f"host-turn-{i}", ids(f"host-turn-{i}", seed))
        settle()
        request("host-return", host + ids("host-tail", PAGE), expectation={"tier": "host", "min_tokens": PAGE})
        settle()
        if full:
            seed = branch_seed
            labels = ("pure", "mixed")
            for label in labels:
                common = ids(f"{label}-common", seed - 6 * PAGE)
                branches = [common + ids(f"{label}-branch-{i}", 6 * PAGE) for i in range(2)]
                for i, branch in enumerate(branches):
                    request(f"{label}-seed-{i}", branch + [4600])
                    settle()
                for i in range((slots + seed - 1) // seed):
                    request(f"{label}-turn-{i}", ids(f"{label}-turn-{i}", seed))
                settle()
                peers = []
                for i in range(4):
                    name = f"{label}-peer-{i}"
                    peers.append((name, requests.send(name, ids(name, peer_length), peer_output)))
                for name, future in peers:
                    requests.until_tokens(name, 1, future)
                if label == "mixed":
                    request("mixed-native-head", common[:4 * PAGE] + [4700])
                left_output = mixed_reader_output if label == "mixed" else pure_reader_output
                left = requests.send(f"{label}-reader-0", branches[0] + ids(f"{label}-tail-0", PAGE), left_output)
                requests.until_tokens(f"{label}-reader-0", 2, left)
                right = requests.send(f"{label}-reader-1", branches[1] + ids(f"{label}-tail-1", PAGE), second_reader_output)
                first = left.result(timeout=420)
                right.result(timeout=420)
                for _, future in peers:
                    future.result(timeout=420)
                settle()
                if label == "mixed":
                    inherited = branches[0] + ids(f"{label}-tail-0", PAGE) + first["tokens"]
                    # Apply native pressure again so the ordinary successor must
                    # recover the endpoint and its newly published private tail.
                    for i in range((slots + seed - 1) // seed):
                        request(f"successor-turn-{i}", ids(f"successor-turn-{i}", seed))
                    settle()
                    endpoint = (len(inherited) - 1) // PAGE * PAGE
                    require(endpoint > len(branches[0]) + PAGE, "successor does not include a generated KV page")
                    request("successor", inherited + ids("successor-tail", PAGE), 8, expectation={
                        "tier": "total", "min_tokens": endpoint, "producer": "mixed-reader-0",
                    })
        return requests.out
    finally:
        requests.close()


def validate_replay(raw, profile):
    contract = json.loads(raw)
    require(isinstance(contract, list) and contract, "workload must have a nonempty ordered request list")
    vocab = profile_geometry().vocab
    seen = set()
    for row in contract:
        name, ids_, output, arrival = (row[k] for k in ("id", "input_ids", "max_new_tokens", "arrival_s"))
        after = row.get("after", [])
        require(isinstance(name, str) and 0 < len(name) <= 120 and name.isascii()
                and all(c.isalnum() or c in "-_" for c in name) and name not in seen
                and isinstance(ids_, list) and ids_ and all(type(x) is int and 0 <= x < vocab for x in ids_)
                and type(output) is int and 0 < output and len(ids_) + output <= profile["context"]
                and type(arrival) in (int, float) and math.isfinite(arrival) and arrival >= 0
                and isinstance(after, list) and all(
                    isinstance(dep, dict) and set(dep) == {"id", "at", "delay_s"}
                    and isinstance(dep["id"], str) and dep["id"] in seen
                    and isinstance(dep["at"], str) and dep["at"] in EVENT_FIELDS
                    and type(dep["delay_s"]) in (float, int) and math.isfinite(dep["delay_s"])
                    and dep["delay_s"] >= 0 for dep in after)
                and isinstance(row.get("salt", ""), str) and isinstance(row.get("segment", ""), str)
                and isinstance(row.get("join", False), bool), "invalid workload geometry or dependencies")
        seen.add(name)
    return contract


def dispatch_replay(contract, send, *, observe=lambda name, at: None, monotonic=time.monotonic,
                    sleep=time.sleep, await_any=wait):
    # Submit independently eligible requests on the frozen arrival clock. A
    # dependency can defer its own descendants without delaying other roots.
    start = monotonic()
    pending, running, complete, offered = list(contract), {}, {}, {}
    while pending or running:
        for name, future in tuple(running.items()):
            if future.done():
                complete[name] = future.result()
                del running[name]
        remaining, next_due, waiting_live_edge = [], None, False
        for row in pending:
            name = row["id"]
            due = row["arrival_s"]
            pending_deps = False
            for edge in row.get("after", []):
                parent, event = edge["id"], edge["at"]
                if parent in complete:
                    observed_s = complete[parent][EVENT_FIELDS[event]] / 1e9
                else:
                    observed_s = observe(parent, event)
                if observed_s is None:
                    waiting_live_edge |= event != "end" and parent in running
                    pending_deps = True
                    break
                due = max(due, observed_s - start + edge["delay_s"])
            if pending_deps:
                remaining.append(row)
                continue
            now = monotonic() - start
            if due > now:
                next_due = due if next_due is None else min(next_due, due)
                remaining.append(row)
                continue
            offered[name] = {"planned_s": row["arrival_s"], "offered_s": now}
            running[name] = send(name, row["input_ids"], row["max_new_tokens"],
                                 row.get("salt", "osdi122b-replay"))
        pending = remaining
        delay = None if next_due is None else max(0, start + next_due - monotonic())
        if running:
            timeout = 0.01 if waiting_live_edge else 420
            if delay is not None:
                timeout = min(timeout, delay)
            completed, _ = await_any(running.values(), timeout=timeout, return_when=FIRST_COMPLETED)
            if not completed and timeout == 420:
                raise TimeoutError("replay stopped receiving completions")
        elif delay is not None:
            sleep(delay)
        else:
            require(not pending, "replay dependency graph made no progress")
    return complete, offered, start


def replay(run, port, profile, workload_file, *, on_complete, pressure=False):
    raw = workload_file.read_bytes()
    contract = validate_replay(raw, profile)
    write_json(run / "workload.json", {"sha256": sha256(raw).hexdigest(), "num_requests": len(contract)})
    peer = contract[0]["pressure_focus"]["peer"] if pressure else None
    requests = Stream(run, port, max_clients=len(contract), progress_peer=peer)
    try:
        outputs, offered, start = dispatch_replay(contract, requests.send, observe=requests.event)
        completion = on_complete()
        write_json(run / "replay-arrivals.json", {"start_mono_s": start, "requests": offered})
        return outputs, completion
    finally:
        requests.close()
