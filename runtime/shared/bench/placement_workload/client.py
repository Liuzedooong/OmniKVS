"""Fixed-arrival native SGLang client with exact inputs and complete offered ledger."""
from __future__ import annotations
import argparse
import asyncio
from collections import Counter
import hashlib
import json
import os
import sys
from pathlib import Path
import time
from urllib.parse import urlsplit
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from placement_workload.workload import DEPENDENCY_SCENARIOS, JOINT_ENDPOINT_SCENARIO, canonical, source_files, token_sha, validate_dataset

ROOT = Path(os.environ.get("OSDI_ROOT", os.environ.get("REV15_ROOT", Path(__file__).resolve().parents[2]))).resolve()
DEFAULT_RESPONSE_MIB = 64
MIB = 2**20


def validate_config(config):
    if config.get("kind") != "placement":
        raise ValueError("placement client requires explicit placement kind")
    if not isinstance(config.get("placement_dataset"), str):
        raise ValueError("frozen placement_dataset required")
    if config.get("inflight_cap") != 64 or config.get("grace_s") != 90 or config.get("measurement_s") != 420:
        raise ValueError("placement protocol requires HTTP64, measurement420s, grace90s")
    tail = config.get("dependency_tail_s", 0)
    if type(tail) is not int or tail < 0 or (tail and config.get("scenario") != JOINT_ENDPOINT_SCENARIO):
        raise ValueError("an extended dependency window requires the mixed replay protocol")
    if config.get("total_s", 0) < 530 + tail:
        raise ValueError("placement leaves no bounded abort/cleanup allowance")
    if config.get("source_once") is not True:
        raise ValueError("placement source must execute once")
    response_mib = config.get("response_cap_mib", DEFAULT_RESPONSE_MIB)
    if type(response_mib) is not int or not DEFAULT_RESPONSE_MIB <= response_mib <= 256:
        raise ValueError("placement response cap must be between 64 and 256 MiB")
    if config.get("scenario") in DEPENDENCY_SCENARIOS:
        if (config.get("dependency_policy") != "wait_success" or
                config.get("revisit_think_s") != 2 or
                config.get("finish_when_terminal") is not True):
            raise ValueError("natural prefill requires explicit dependency wait, 2s think time and terminal finish")
    elif (config.get("dependency_policy", "drop_at_due") != "drop_at_due" or
          config.get("finish_when_terminal", False)):
        raise ValueError("dependency/early-finish changes require a qualified scenario")
    return config


def phase_at(data, relative_s):
    for p in data["phase_schedule"]:
        if p["start_s"] <= relative_s < p["end_s"]: return p["label"]
    return "drain"


def identity(row):
    return {"root": row["root"], "source_trace_id": row.get("source_trace_id", row["root"]),
            "source_kind": row.get("source_kind", "controlled_captured_prompt"),
            "source_outer_idx": row.get("source_outer_idx", row["turn"]),
            "source_inner_idx": row.get("source_inner_idx"), "conversation_id": row["root"],
            "turn_index": row["turn"], "group": "target", "main": True, "expected_rid": row["rid"],
            "role": row["role"], "dispatch_index": row["dispatch_index"]}


class Events:
    def __init__(self, out):
        self.path = out / "workload-events.jsonl"
        self.file = self.path.open("x")
    def emit(self, event, **fields):
        self.file.write(json.dumps({"event": event, "wall_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns(),
                                    "pid": os.getpid(), **fields}, ensure_ascii=False, allow_nan=False) + "\n")
        self.file.flush()
    def close(self): self.file.close()


class NativeSSE:
    def __init__(self, progress=None, capture_output_ids=False):
        self.output_ids = [] if capture_output_ids else None
        self.progress = progress
        self.pending = b""
        self.ids = set()
        self.meta = None
        self.done = False
        self.first_token_wall_ns = None
        self.first_token_mono_ns = None
        self.event_count = 0
        self.last_token_mono_ns = None
        self.token_receipt_chunks = 0
        self.last_completion_tokens = 0
    def feed(self, chunk):
        self.pending += chunk
        while b"\n" in self.pending:
            line, self.pending = self.pending.split(b"\n", 1)
            line = line.strip()
            if not line.startswith(b"data:"): continue
            raw = line[5:].strip()
            if raw == b"[DONE]": self.done = True; continue
            data = json.loads(raw)
            if not isinstance(data, dict): raise ValueError("native SSE object required")
            if "error" in data: raise ValueError("native stream error: " + str(data["error"]))
            self.event_count += 1
            meta = data.get("meta_info")
            if not isinstance(meta, dict): raise ValueError("native SSE lacks meta_info")
            self.meta = meta
            if self.progress is not None: self.progress(meta)
            if isinstance(meta.get("id"), str): self.ids.add(meta["id"])
            count = meta.get("completion_tokens", 0)
            if self.output_ids is not None:
                segment = data.get("output_ids", [])
                if (type(count) is not int or count < len(self.output_ids) or not isinstance(segment, list)
                        or any(type(i) is not int or not 0 <= i <= 0xffffffff for i in segment)):
                    raise ValueError("invalid native output token stream")
                if len(segment) == count:
                    if segment[:len(self.output_ids)] != self.output_ids:
                        raise ValueError("native cumulative output prefix changed")
                    self.output_ids = segment
                elif len(segment) == count - len(self.output_ids):
                    self.output_ids.extend(segment)
                else:
                    raise ValueError("native output_ids do not cover declared progress")
            if type(count) is int and count > self.last_completion_tokens:
                observed_wall, observed_mono = time.time_ns(), time.monotonic_ns()
                if self.first_token_wall_ns is None:
                    self.first_token_wall_ns = observed_wall; self.first_token_mono_ns = observed_mono
                self.last_token_mono_ns = observed_mono
                self.last_completion_tokens = count
                self.token_receipt_chunks += 1
    def finish(self):
        if self.pending.strip(): self.feed(b"\n")
        return {"sse_done": self.done, "server_rid": next(iter(self.ids)) if len(self.ids) == 1 else None,
                "meta_info": self.meta, "first_token_wall_ns": self.first_token_wall_ns,
                "first_token_monotonic_ns": self.first_token_mono_ns, "sse_events": self.event_count}


class WriteDeadlineExceeded(TimeoutError):
    """No HTTP body write was started before the issue deadline."""


async def open_post(host, port, path, body, *, deadline_mono_ns=None, wire=None):
    header = (f"POST {path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\n"
              f"Accept: text/event-stream\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode()
    request_bytes = header + body
    remaining = None if deadline_mono_ns is None else (deadline_mono_ns-time.monotonic_ns())/1e9
    if remaining is not None and remaining <= 0:
        raise WriteDeadlineExceeded("issue deadline before connection")
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port, limit=2**20),
                                               5 if remaining is None else min(5, remaining))
    except asyncio.TimeoutError as exc:
        if deadline_mono_ns is not None and time.monotonic_ns() >= deadline_mono_ns:
            raise WriteDeadlineExceeded("connect consumed remaining issue budget") from exc
        raise
    try:
        start = time.monotonic_ns()
        if deadline_mono_ns is not None and start >= deadline_mono_ns:
            raise WriteDeadlineExceeded("issue deadline after connection, before HTTP write")
        if wire is not None:
            wire.update(wire_start_wall_ns=time.time_ns(), wire_start_monotonic_ns=start,
                        wire_write_attempted=True, wire_drain_complete=False)
        writer.write(request_bytes)
        await asyncio.wait_for(writer.drain(), 5)
        if wire is not None: wire["wire_drain_complete"] = True
        return reader, writer
    except BaseException:
        writer.close()
        raise
    finally:
        if wire is not None and wire.get("wire_write_attempted"):
            wire.update(wire_end_wall_ns=time.time_ns(), wire_end_monotonic_ns=time.monotonic_ns())
            wire["wire_crossed_cutoff"] = deadline_mono_ns is not None and wire["wire_end_monotonic_ns"] >= deadline_mono_ns


async def read_response(reader, parser=None, rawfile=None, *, max_bytes=DEFAULT_RESPONSE_MIB * MIB,
                        observed=None):
    header = await reader.readuntil(b"\r\n\r\n")
    lines = header.decode("iso-8859-1").split("\r\n")
    status = int(lines[0].split()[1])
    if observed is not None:
        observed["http_status"] = status
        if status != 200:
            parser = None
    headers = dict(line.split(":", 1) for line in lines[1:] if ":" in line)
    headers = {k.strip().lower(): v.strip().lower() for k, v in headers.items()}
    digest = hashlib.sha256(); size = 0
    def consume(chunk):
        nonlocal size
        size += len(chunk)
        if size > max_bytes:
            raise ValueError(f"response exceeded {max_bytes} bytes")
        digest.update(chunk)
        if rawfile is not None: rawfile.write(chunk)
        if parser is not None: parser.feed(chunk)
    if "chunked" in headers.get("transfer-encoding", ""):
        while True:
            line = await reader.readline()
            if not line: raise EOFError("HTTP chunk length missing")
            n = int(line.strip().split(b";", 1)[0], 16)
            if n == 0:
                while (await reader.readline()).strip(): pass
                break
            if size + n > max_bytes:
                raise ValueError(f"response exceeded {max_bytes} bytes")
            chunk = await reader.readexactly(n)
            if await reader.readexactly(2) != b"\r\n": raise ValueError("HTTP chunk terminator missing")
            consume(chunk)
    elif "content-length" in headers:
        remaining = int(headers["content-length"])
        while remaining:
            chunk = await reader.read(min(65536, remaining))
            if not chunk: raise EOFError("short Content-Length body")
            remaining -= len(chunk); consume(chunk)
    else:
        while True:
            chunk = await reader.read(65536)
            if not chunk: break
            consume(chunk)
    return status, digest.hexdigest(), size


async def abort_one(host, port, rid):
    writer = None
    try:
        reader, writer = await open_post(host, port, "/abort_request", canonical({"rid": rid, "abort_all": False}))
        status, digest, size = await asyncio.wait_for(read_response(reader), 3)
        return {"rid": rid, "http_status": status, "status": "accepted" if status == 200 else "failed"}
    except Exception as exc:
        return {"rid": rid, "status": "error", "error": repr(exc)}
    finally:
        if writer is not None: writer.close()


def summarize(records, end_wall_ns, cutoff_wall_ns):
    result = Counter(r["status"] for r in records)
    success = [r for r in records if r["status"] == "success"]
    return {"offered": len(records), "outcomes": dict(result),
            "dispatched": sum(r.get("dispatch_wall_ns") is not None for r in records),
            "completed_by_cutoff": sum(r["end_wall_ns"] <= cutoff_wall_ns for r in success),
            "completed_in_grace": sum(r["end_wall_ns"] > cutoff_wall_ns for r in success),
            "all_offered_success": len(success) == len(records),
            "producer_success": sum(r["role"] == "producer" for r in success),
            "revisit_success": sum(r["role"] == "revisit" for r in success),
            "maximum_dispatch_lag_s": max((r.get("dispatch_lag_s", 0) for r in records), default=0),
            "mean_native_ttft_s_success_only": sum(r["ttft_s"] for r in success if r.get("ttft_s") is not None) / len(success) if success else None,
            "end_wall_ns": end_wall_ns}


async def execute_dataset(url, out, config, data):
    """Fixed producer arrivals; natural mode records dependency-delayed revisits."""
    target = urlsplit(url)
    if target.scheme != "http" or target.hostname not in ("127.0.0.1", "localhost"):
        raise ValueError("placement client only supports its owned localhost server")
    host, port = target.hostname, target.port or 80
    out.mkdir(parents=True, exist_ok=True)
    events = Events(out)
    response_dir = out / "placement-responses"; response_dir.mkdir()
    rows = data["requests"]
    payloads = {r["rid"]: canonical(r["payload"]) for r in rows}
    records = {r["rid"]: {k: v for k, v in r.items() if k != "payload"} | {"status": "scheduled"} for r in rows}
    append_parents = {r["depends_on"] for r in rows if r.get("append_parent_output")}
    realized_parent_inputs = {}
    generated_outputs = {}
    active = {}
    uncertain_delivery = set()
    dispatch_sequence = 0
    changed = asyncio.Event()
    wait_dependencies = config.get("dependency_policy") == "wait_success"
    response_cap_bytes = config.get("response_cap_mib", DEFAULT_RESPONSE_MIB) * MIB
    think_ns = round(config.get("revisit_think_s", 0) * 1e9)
    terminal_finish = config.get("finish_when_terminal", False)
    epoch_wall, epoch_mono = time.time_ns(), time.monotonic_ns()
    dependency_tail = config.get("dependency_tail_s", 0)
    cutoff_seconds = data["measurement_seconds"] + dependency_tail
    cutoff_mono = epoch_mono + round(cutoff_seconds * 1e9)
    cutoff_wall = epoch_wall + round(cutoff_seconds * 1e9)
    end_mono = cutoff_mono + round(data["grace_seconds"] * 1e9)
    aborted = []
    fatal = None
    plan = {"schema": "osdi_placement_run_plan_v1", "kind": "placement", "config": config,
            "target_roots": sorted({r["root"] for r in data["roots"]}) if any(
                r.get("source_kind") == "weka_explicit_subagent" for r in rows) else [r["root"] for r in data["roots"]], "pressure_roots": [],
            "target_prefix_pages": {r["root"]: r["input_lcp_complete_page_upper_tokens"] // 256 for r in data["roots"]},
            "expected_requests": [{"root": r["root"], "turn": r["turn"],
                                   "outer": r.get("source_outer_idx", r["turn"]),
                                   "inner": r.get("source_inner_idx"), "budget": r["payload"]["sampling_params"]["max_new_tokens"],
                                   "role": "target", "placement_role": r["role"], "rid": r["rid"]} for r in rows],
            "measurement_turn_min": 0, "include_measurement_subagents": False, "warm_expected_count": 0,
            "primary_rule": "all_predeclared_requests_including_unissued", "phase_schedule": data["phase_schedule"],
            "epoch_wall_ns": epoch_wall, "epoch_monotonic_ns": epoch_mono, "cutoff_wall_ns": cutoff_wall,
            "cutoff_monotonic_ns": cutoff_mono, "grace_end_monotonic_ns": end_mono,
            "input_dataset_sha256": config.get("placement_dataset_sha256"),
            "tokenizer": data["tokenizer"], "roots": data["roots"]}
    (out / "workload-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    (out / "placement-input-manifest.json").write_text(json.dumps(
        {k: v for k, v in data.items() if k != "requests"} | {"requests": list(records.values())}, indent=2) + "\n")
    events.emit("hooks_installed", kind="placement_exact_tokens", root_count=len(data["roots"]))
    events.emit("placement_measurement_start", wall_epoch_ns=epoch_wall, monotonic_epoch_ns=epoch_mono,
                cutoff_wall_ns=cutoff_wall, offered=len(rows))

    def write_control(label, number, stop=False):
        ctl = {"phase": "stop" if stop else "measure", "phase_label": label, "epoch": number,
               "reason": "fixed placement schedule", "inflight_cap": data["inflight_cap"],
               "wall_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns(),
               "measurement_start_wall_ns": epoch_wall, "measurement_start_monotonic_ns": epoch_mono}
        tmp = out / "workload-control.json.tmp"; tmp.write_text(json.dumps(ctl)); tmp.replace(out / "workload-control.json")
        with (out / "workload-control-history.jsonl").open("a") as f: f.write(json.dumps(ctl) + "\n")
        events.emit("placement_phase", **{k: v for k, v in ctl.items() if k not in ("wall_ns", "monotonic_ns")})

    async def phases():
        for i, phase in enumerate(data["phase_schedule"]):
            await asyncio.sleep(max(0, (epoch_mono + round(phase["start_s"] * 1e9) - time.monotonic_ns()) / 1e9))
            write_control(phase["label"], i)
        await asyncio.sleep(max(0, (cutoff_mono - time.monotonic_ns()) / 1e9))
        write_control("drain", len(data["phase_schedule"]), True)

    async def consume(row, reader, writer):
        record = records[row["rid"]]
        def progress(meta):
            events.emit("placement_stream_progress", expected_rid=row["rid"], completion_tokens=meta.get("completion_tokens"), prompt_tokens=meta.get("prompt_tokens"))
        parser = NativeSSE(progress, row["rid"] in append_parents)
        try:
            with (response_dir / ("%03d.sse" % row["dispatch_index"])).open("xb") as f:
                http, response_sha, size = await read_response(reader, parser, f, max_bytes=response_cap_bytes)
            result = parser.finish(); meta = result.get("meta_info") or {}
            finish = meta.get("finish_reason") or {}
            success = (http == 200 and result["sse_done"] and result["server_rid"] == row["rid"] and
                       meta.get("prompt_tokens") == row["input_tokens"] and meta.get("completion_tokens") == row["payload"]["sampling_params"]["max_new_tokens"] and
                       isinstance(finish, dict) and finish.get("type") == "length")
            if success and parser.output_ids is not None:
                if len(parser.output_ids) != row["payload"]["sampling_params"]["max_new_tokens"]:
                    raise ValueError("complete parent generated IDs required")
                generated_outputs[row["rid"]] = parser.output_ids
                record["generated_output_sha256"] = token_sha(parser.output_ids)
            record.update(result, http_status=http, response_sha256=response_sha, response_bytes=size,
                          status="success" if success else "failed", usage={"prompt_tokens": meta.get("prompt_tokens"),
                          "completion_tokens": meta.get("completion_tokens"), "total_tokens": meta.get("prompt_tokens", 0) + meta.get("completion_tokens", 0)},
                          cached_tokens_details=meta.get("cached_tokens_details"), finish_reasons=[finish.get("type")])
        except asyncio.CancelledError:
            record.update(status="unfinished_after_grace", cancelled=True)
            raise
        except Exception as exc:
            record.update(status="failed", error=repr(exc))
            if wait_dependencies:
                uncertain_delivery.add(row["rid"])
                record["delivery_outcome_unconfirmed"] = True
        finally:
            record.setdefault("first_token_wall_ns", parser.first_token_wall_ns)
            record.setdefault("first_token_monotonic_ns", parser.first_token_mono_ns)
            record["last_observed_completion_tokens"] = (parser.meta or {}).get("completion_tokens", 0)
            record["end_wall_ns"] = time.time_ns(); record["end_monotonic_ns"] = time.monotonic_ns()
            first = record.get("first_token_monotonic_ns")
            record["ttft_s"] = (first - record["dispatch_monotonic_ns"]) / 1e9 if first is not None else None
            record["scheduled_to_first_token_s"] = (first - (epoch_mono + round(row["offset_s"] * 1e9))) / 1e9 if first is not None else None
            record["eligible_to_first_token_s"] = (first - record.get("eligible_monotonic_ns", epoch_mono + round(row["offset_s"] * 1e9))) / 1e9 if first is not None else None
            events.emit("request_terminal", **identity(row), status=record["status"], http_status=record.get("http_status"),
                        server_rid=record.get("server_rid"), payload_sha256=row["payload_sha256"], wire_sha256=row["payload_sha256"],
                        ready_wall_ns=epoch_wall + round(row["offset_s"] * 1e9), eligible_ready_wall_ns=record.get("eligible_wall_ns", epoch_wall + round(row["offset_s"] * 1e9)),
                        dispatch_wall_ns=record["dispatch_wall_ns"], request_start_ns=record["dispatch_wall_ns"],
                        request_end_ns=record["end_wall_ns"], output_budget=row["payload"]["sampling_params"]["max_new_tokens"], usage=record.get("usage"),
                        cached_tokens_details=record.get("cached_tokens_details"), finish_reasons=record.get("finish_reasons"),
                        first_token_wall_ns=record.get("first_token_wall_ns"), ttft_s=record["ttft_s"],
                        first_content_perf_ns=record.get("first_token_monotonic_ns"),
                        request_start_perf_ns=record["dispatch_monotonic_ns"],
                        last_content_perf_ns=parser.last_token_mono_ns, content_chunks=parser.token_receipt_chunks,
                        timing_kind="native_generated_token_receipt",
                        ready_to_first_token_ns=round(record["scheduled_to_first_token_s"] * 1e9) if record["scheduled_to_first_token_s"] is not None else None,
                        eligible_to_first_token_ns=round(record["eligible_to_first_token_s"] * 1e9) if record["eligible_to_first_token_s"] is not None else None,
                        phase="measure", phase_label=record["dispatch_phase"], error=record.get("error"), cancelled=record.get("cancelled", False))
            writer.close()
            active.pop(row["rid"], None)
            changed.set()

    def scheduled(row):
        due_mono = epoch_mono + round(row["offset_s"] * 1e9)
        due_wall = epoch_wall + round(row["offset_s"] * 1e9)
        records[row["rid"]].update(planned_due_monotonic_ns=due_mono, planned_due_wall_ns=due_wall)
        events.emit("request_scheduled", **identity(row), scheduled_due_wall_ns=due_wall,
                    scheduled_due_monotonic_ns=due_mono, payload_sha256=row["payload_sha256"],
                    input_ids_sha256=row["input_ids_sha256"], input_tokens=row["input_tokens"])
        return due_mono, due_wall

    def unissued(row, reason, **fields):
        record = records[row["rid"]]
        record.update(status=reason, end_wall_ns=time.time_ns(), end_monotonic_ns=time.monotonic_ns(), **fields)
        events.emit("request_censored_before_issue", **identity(row), reason=reason, **fields)
        changed.set()

    async def issue(row, due_mono, due_wall, eligible_mono):
        nonlocal dispatch_sequence
        record = records[row["rid"]]
        eligible_wall = epoch_wall + eligible_mono - epoch_mono
        record.update(eligible_monotonic_ns=eligible_mono, eligible_wall_ns=eligible_wall,
                      dependency_delay_s=(eligible_mono - due_mono) / 1e9)
        if time.monotonic_ns() >= cutoff_mono or len(active) >= data["inflight_cap"]:
            unissued(row, "unissued_at_cutoff" if time.monotonic_ns() >= cutoff_mono else "unissued_http_capacity")
            return
        events.emit("request_eligible", **identity(row), ready_wall_ns=due_wall, eligible_ready_wall_ns=eligible_wall,
                    eligible_monotonic_ns=eligible_mono, scheduled_due_wall_ns=due_wall,
                    scheduled_due_monotonic_ns=due_mono, dependency_delay_ns=eligible_mono-due_mono,
                    phase="measure", phase_label=phase_at(data, (eligible_mono-epoch_mono)/1e9))
        if row.get("append_parent_output"):
            parent = row["depends_on"]
            prior = realized_parent_inputs[parent]
            generated = generated_outputs[parent]
            suffix_start = len(prior) + len(generated)
            ids = prior + generated + row["payload"]["input_ids"][suffix_start:]
            payload = dict(row["payload"], input_ids=ids)
            body = canonical(payload)
            record.update(template_payload_sha256=row["payload_sha256"],
                          template_input_ids_sha256=row["input_ids_sha256"],
                          appended_parent_rid=parent, appended_parent_input_sha256=token_sha(prior),
                          appended_output_tokens=len(generated), appended_output_sha256=token_sha(generated),
                          input_ids_sha256=token_sha(ids), payload_sha256=hashlib.sha256(body).hexdigest())
            row = dict(row, payload=payload, input_ids_sha256=record["input_ids_sha256"],
                       payload_sha256=record["payload_sha256"])
        else:
            body = payloads[row["rid"]]
        if row["rid"] in append_parents:
            realized_parent_inputs[row["rid"]] = row["payload"]["input_ids"]
        try:
            if wait_dependencies:
                reader, writer = await open_post(host, port, data["endpoint"], body,
                                                 deadline_mono_ns=cutoff_mono, wire=record)
            else:
                record.update(wire_start_wall_ns=time.time_ns(), wire_start_monotonic_ns=time.monotonic_ns())
                reader, writer = await open_post(host, port, data["endpoint"], body)
        except WriteDeadlineExceeded as exc:
            unissued(row, "unissued_at_cutoff", error=str(exc), wire_write_attempted=False)
            return
        except Exception as exc:
            if wait_dependencies and record.get("wire_write_attempted"):
                uncertain_delivery.add(row["rid"])
                record.update(status="send_failed_delivery_uncertain", error=repr(exc),
                              end_wall_ns=time.time_ns(), end_monotonic_ns=time.monotonic_ns(),
                              delivery_outcome_unconfirmed=True)
                events.emit("request_send_uncertain", **identity(row), error=repr(exc),
                            wire_start_wall_ns=record["wire_start_wall_ns"], wire_end_wall_ns=record["wire_end_wall_ns"])
                changed.set()
            else:
                unissued(row, "failed_before_dispatch", error=repr(exc))
            events.emit("request_exception", **identity(row), error=repr(exc), stage="connect_write")
            return
        now_wall, now_mono = time.time_ns(), time.monotonic_ns()
        record.update(status="dispatched", dispatch_wall_ns=now_wall, dispatch_monotonic_ns=now_mono,
                      actual_dispatch_index=dispatch_sequence,
                      dispatch_lag_s=(now_mono-due_mono)/1e9,
                      eligible_dispatch_lag_s=(now_mono-eligible_mono)/1e9,
                      dispatch_phase=phase_at(data, (now_mono-epoch_mono)/1e9))
        events.emit("request_dispatch", **identity(row), ready_wall_ns=due_wall, eligible_ready_wall_ns=eligible_wall,
                    actual_dispatch_index=dispatch_sequence,
                    scheduled_due_wall_ns=due_wall, scheduled_due_monotonic_ns=due_mono,
                    eligible_monotonic_ns=eligible_mono, dependency_delay_ns=eligible_mono-due_mono,
                    admission_cap=data["inflight_cap"], admission_occupancy=len(active)+1,
                    client_wait_ns=now_mono-eligible_mono, phase_gate_wait_ns=0, phase="measure", phase_label=record["dispatch_phase"],
                    payload_sha256=row["payload_sha256"], input_ids_sha256=row["input_ids_sha256"], input_tokens=row["input_tokens"])
        dispatch_sequence += 1
        active[row["rid"]] = asyncio.create_task(consume(row, reader, writer))

    async def dispatch_natural():
        # One issuer keeps deterministic ordering among equally eligible rows.
        # Waiting for a dependency never waits in front of a later cold producer.
        pending = {r["rid"]: r for r in rows}
        for row in rows: scheduled(row)
        while pending and time.monotonic_ns() < cutoff_mono:
            changed.clear()
            now = time.monotonic_ns()
            next_time = cutoff_mono
            ready = []
            for rid, row in list(pending.items()):
                record = records[rid]
                dep = records.get(row["depends_on"]) if row["depends_on"] is not None else None
                # A failed producer makes its revisit impossible immediately;
                # keep future independent producer arrivals scheduled as before.
                if dep is not None and dep["status"] not in ("scheduled", "dispatched", "success"):
                    unissued(row, "dependency_failed", dependency_status=dep["status"])
                    pending.pop(rid)
                    continue
                due = record["planned_due_monotonic_ns"]
                if due > now:
                    next_time = min(next_time, due)
                    continue
                if not record.get("due_observed"):
                    record["due_observed"] = True
                    events.emit("request_ready", **identity(row), ready_wall_ns=record["planned_due_wall_ns"], ready_monotonic_ns=due)
                if dep is not None and dep["status"] != "success":
                    if not record.get("dependency_wait_observed"):
                        record["dependency_wait_observed"] = True
                        record["dependency_wait_start_monotonic_ns"] = now
                        events.emit("request_dependency_wait", **identity(row), dependency_rid=row["depends_on"], dependency_status=dep["status"])
                    continue
                eligible = max(due, dep["end_monotonic_ns"]+think_ns) if dep is not None else due
                record.update(eligible_monotonic_ns=eligible, eligible_wall_ns=epoch_wall+eligible-epoch_mono,
                              dependency_delay_s=(eligible-due)/1e9)
                if dep is not None:
                    record["dependency_success_monotonic_ns"] = dep["end_monotonic_ns"]
                if eligible > now:
                    next_time = min(next_time, eligible)
                else:
                    ready.append((eligible, row["dispatch_index"], row))
            if ready:
                eligible, _, row = min(ready, key=lambda x: (x[0], x[1]))
                pending.pop(row["rid"])
                record = records[row["rid"]]
                await issue(row, record["planned_due_monotonic_ns"], record["planned_due_wall_ns"], eligible)
                continue
            if pending:
                try:
                    await asyncio.wait_for(changed.wait(), max(0, (next_time-time.monotonic_ns())/1e9))
                except asyncio.TimeoutError:
                    pass
        for row in pending.values():
            dep = records.get(row["depends_on"]) if row["depends_on"] is not None else None
            unissued(row, "dependency_unready_at_cutoff" if dep is not None and dep["status"] != "success" else "unissued_at_cutoff",
                     **({"dependency_status": dep["status"]} if dep is not None else {}))

    clock = asyncio.create_task(phases())
    try:
        if wait_dependencies:
            await dispatch_natural()
        else:
            for row in rows:
                due_mono, due_wall = scheduled(row)
                await asyncio.sleep(max(0, (due_mono - time.monotonic_ns()) / 1e9))
                events.emit("request_ready", **identity(row), ready_wall_ns=due_wall, ready_monotonic_ns=due_mono)
                dep = records.get(row["depends_on"]) if row["depends_on"] is not None else None
                if dep is not None and dep["status"] != "success":
                    unissued(row, "due_dependency_not_ready", dependency_status=dep["status"])
                    continue
                await issue(row, due_mono, due_wall, due_mono)
        if not terminal_finish: await clock
        if active:
            await asyncio.wait(list(active.values()), timeout=max(0, (end_mono-time.monotonic_ns())/1e9))
        if terminal_finish and not active:
            write_control("all_terminal", len(data["phase_schedule"])+1, True)
    except Exception as exc:
        fatal = repr(exc)
        events.emit("placement_client_error", error=fatal)
    finally:
        clock.cancel()
        await asyncio.gather(clock, return_exceptions=True)
        pending = dict(active)
        abort_targets = set(pending) | uncertain_delivery
        if abort_targets:
            aborted = await asyncio.gather(*(abort_one(host, port, rid) for rid in sorted(abort_targets)))
            for result in aborted:
                records[result["rid"]]["cleanup_abort_status"] = result["status"]
        if pending:
            for task in pending.values(): task.cancel()
            await asyncio.gather(*pending.values(), return_exceptions=True)
        for record in records.values():
            if record["status"] == "scheduled":
                record.update(status="unissued_internal_stop", end_wall_ns=time.time_ns())
        events.emit("placement_end", fatal=fatal, aborts=aborted)
        events.close()
    ordered = [records[r["rid"]] for r in rows]
    (out/"placement-records.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered))
    summary = summarize(ordered, time.time_ns(), cutoff_wall)
    execution_ok = fatal is None and not uncertain_delivery and all(x["status"] == "accepted" for x in aborted)
    result = {"schema": "osdi_placement_execution_v1", "status": "PASS" if execution_ok else "INCONCLUSIVE",
              "execution_protocol_complete": execution_ok, "fatal": fatal, "aborts": aborted,
              "unconfirmed_delivery_rids": sorted(uncertain_delivery),
              "measurement_start_wall_ns": epoch_wall, "measurement_cutoff_wall_ns": cutoff_wall,
              "measurement_seconds": data["measurement_seconds"], "dependency_tail_s": dependency_tail,
              "grace_seconds": data["grace_seconds"],
              "actual_elapsed_s": (time.monotonic_ns()-epoch_mono)/1e9,
              "actual_dispatch_order": [r["rid"] for r in sorted(ordered, key=lambda r: r.get("actual_dispatch_index", len(rows))) if "actual_dispatch_index" in r],
              "dependency_policy": config.get("dependency_policy", "drop_at_due"),
              "arrival_note": "Producer arrivals are fixed. Revisit eligibility is max(planned due, producer success plus think time); actual revisit arrivals may differ across modes." if wait_dependencies else "Fixed exogenous arrivals; unready dependencies are censored at due time.",
              "cutoff_note": "Natural mode checks the deadline after connection and before starting a new HTTP body write. A write/drain started before cutoff may finish later; wire timestamps and crossing flags are retained. This is not a server-enqueue deadline." if wait_dependencies else "Legacy placement issue check.",
              "records": summary, "pressure_qualification": "PENDING_SERVER_EVIDENCE",
              "restore_qualification": "PENDING_SERVER_EVIDENCE",
              "scope": "Execution completion is separate from request success, real GPU pressure, actual lower-tier restoration and placement benefit. Fixed native first-token timing; not comparable to earlier chat-content TTFT."}
    (out/"probe-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (out/"placement-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return 0 if execution_ok else 2


async def run(url, out, config):
    validate_config(config)
    path = source_files(config, ROOT)[0]; raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != config.get("placement_dataset_sha256"):
        raise ValueError("frozen placement dataset SHA mismatch")
    data = validate_dataset(json.loads(raw))
    if config.get("scenario") != data.get("scenario"):
        raise ValueError("profile and frozen dataset scenario differ")
    if config.get("scenario") in DEPENDENCY_SCENARIOS:
        if any(config.get(k) != data.get(k) for k in ("dependency_policy", "revisit_think_s", "finish_when_terminal")):
            raise ValueError("profile and frozen natural dependency policy differ")
    if data["measurement_seconds"] != config["measurement_s"] or data["grace_seconds"] != config["grace_s"] or data["inflight_cap"] != config["inflight_cap"]:
        raise ValueError("profile and frozen dataset timing differ")
    return await execute_dataset(url, Path(out), config, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True); parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True); parser.add_argument("--workload", required=True)
    a = parser.parse_args()
    return asyncio.run(run(a.url, a.out, json.loads(a.config.read_text())))


if __name__ == "__main__": raise SystemExit(main())
