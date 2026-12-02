"""Check that the native L3 cleaner could not change cache residency during a fold."""

import argparse
from bisect import bisect_left
import hashlib
import json
from pathlib import Path


GIB = 1024**3
WATERMARKS = dict(high_bytes=40 * GIB, low_bytes=32 * GIB, ceiling_bytes=48 * GIB)


def data(path):
    return json.loads(path.read_bytes())


def jsonl(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def audit(run):
    if not (run / "arm-drained").is_file():
        raise ValueError("require clean end of the native run")
    log = run / "rev18-ssd.jsonl"
    timeline = run / "sessions/client-timeline.jsonl"
    scheduler = data(run / "ready.json")["wave"]["pid"]
    storage = sorted(
        (e for e in jsonl(log) if e["pid"] == scheduler),
        key=lambda e: e["time_unix_ns"],
    )
    measurements = [e for e in storage if e["event"] == "rev18_ssd_measure"]
    starts = [e for e in storage if e["event"] == "rev18_ssd_cleaner_ready"]
    if len(starts) != 1 or not measurements or any(
        e["path"] != "/ssd/cache" or any(e[k] != v for k, v in WATERMARKS.items())
        for e in [*starts, *measurements]
    ):
        raise ValueError("native SSD cleaner identity or watermarks drifted")
    changes = [e for e in storage if e["event"] == "rev18_ssd_cleaner_deleted"]
    deletions = sorted(file["time_unix_ns"] for group in changes for file in group["files"])
    high_hits = [e for e in measurements if e["allocated_bytes"] >= WATERMARKS["high_bytes"]]
    errors = [e for e in storage if e["event"] in ("rev18_ssd_breach", "rev18_ssd_measurement_error")]
    events = list(jsonl(timeline))
    jumps = [e for e in events if e["event"] == "analytical_idle_start"]
    resumes = [e for e in events if e["event"] == "real_time_resume"]
    tails = [e for e in events if e["event"] == "analytical_tail_start"]
    terminals = [e for e in events if e["event"] == "all_terminal"]
    if len(jumps) != len(resumes) or len(tails) != 1 or len(terminals) != 1:
        raise ValueError("missing clock boundaries for the native runtime")
    report = []
    for jump, resume in [*zip(jumps, resumes), (tails[0], None)]:
        if resume is None:
            begin = jump["wall_ns"]
            end = terminals[0]["wall_ns"]
            owned_bytes = None
            logical_gap = terminals[0]["logical_end_ns"] - jump["logical_ns"]
        else:
            start_mono = jump["from_logical_ns"] - jump["prior_clock_shift_ns"]
            begin = jump["wall_ns"] - (jump["monotonic_ns"] - start_mono)
            end = resume["wall_ns"]
            owned_bytes = jump["physical_quiescence"]["ssd_allocated_bytes"]
            logical_gap = resume["clock_shift_ns"] - jump["prior_clock_shift_ns"]
            if not begin <= jump["wall_ns"] <= end or owned_bytes >= WATERMARKS["high_bytes"]:
                raise ValueError("invalid SSD quiescent boundary")
        if end < begin or logical_gap <= 0:
            raise ValueError("invalid analytical clock interval")
        prior_measures = [e for e in measurements if e["time_unix_ns"] <= begin]
        high_before = [e for e in high_hits if e["time_unix_ns"] <= end]
        last_high = high_before[-1] if high_before else None
        known_complete = [
            e for e in changes if last_high and
            last_high["time_unix_ns"] <= e["time_unix_ns"] <= begin
        ]
        high_during = any(begin < e["time_unix_ns"] <= end for e in high_before)
        deletes_during = bisect_left(deletions, end + 1) - bisect_left(deletions, begin)
        status = (
            "UNKNOWN_OR_ACTIVE_CLEANUP" if (last_high and not known_complete) else
            "PREVIOUS_CLEANUP_ALREADY_COMPLETED" if last_high else "NO_PRIOR_HIGH_WATERMARK"
        )
        safe = bool(prior_measures and not high_during and not deletes_during and not errors
                    and (not last_high or known_complete))
        report.append(dict(
            phase=jump["event"], next_target=None if resume is None else resume["first_target_key"],
            physical_begin_wall_ns=begin, physical_end_wall_ns=end,
            logical_time_advanced_ns=logical_gap,
            native_direct_occupancy_bytes=owned_bytes,
            last_prior_measure=None if not prior_measures else prior_measures[-1],
            high_watermark_measurements_through_end=len(high_before), last_high_measurement=last_high,
            last_completed_cleanup_wall_ns=None if not known_complete else known_complete[-1]["time_unix_ns"],
            threshold_phase=status, native_file_unlinks_during_fold=deletes_during, qualified=safe,
        ))
    return dict(
        status="SSD_IDLE_CLOCK_PASS" if all(row["qualified"] for row in report) else "SSD_IDLE_CLOCK_FAIL_CLOSED",
        run=str(run), scheduler_pid=scheduler, watermarks=WATERMARKS, native_measurements=len(measurements),
        max_measured_allocated_bytes=max(e["allocated_bytes"] for e in measurements),
        total_high_watermark_measurements=len(high_hits), total_cleaner_file_unlinks=len(deletions),
        measurement_errors=len(errors), boundaries=report,
        native_ssd_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
        client_timeline_sha256=hashlib.sha256(timeline.read_bytes()).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.run)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(result["status"], len(result["boundaries"]), args.out, flush=True)
    return 0 if result["status"] == "SSD_IDLE_CLOCK_PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
