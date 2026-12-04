"""Compact storage of the exact fields consumed by the unchanged ACK audit."""
EVENT = "full_v2_frame_phase_batch"
SCHEMA = 1
PHASES = ("rev15_frame_enqueued", "rev15_frame_captured", "rev15_frame_sealed")
OWNER_FIELDS = ("action_attempt_id", "intent_id", "node_id", "route", "component",
                "raw_bytes", "staging_bytes")


def expand_events(events):
    for row in events:
        if row.get("event") != EVENT:
            yield row
            continue
        if row.get("schema") != SCHEMA:
            raise ValueError("unknown Full-v2 frame phase schema")
        count = 0
        for key, generation, phases in row["frames"]:
            for phase, owner, stamp in phases:
                if type(phase) is not int or not 0 <= phase < len(PHASES):
                    raise ValueError("invalid compact frame phase")
                if type(owner) is not int or not 0 <= owner < len(row["owners"]):
                    raise ValueError("invalid compact frame owner")
                values = row["owners"][owner]
                if len(values) != len(OWNER_FIELDS):
                    raise ValueError("invalid compact frame identity width")
                result = dict(event=PHASES[phase], pid=row["pid"], time_unix=stamp,
                              sequence=row["sequence"], frame_key=key,
                              frame_generation=generation, **dict(zip(OWNER_FIELDS, values)))
                if "tp_rank" in row:
                    result["tp_rank"] = row["tp_rank"]
                yield result
                count += 1
        if count != row["phase_records"]:
            raise ValueError("compact frame phase count mismatch")
