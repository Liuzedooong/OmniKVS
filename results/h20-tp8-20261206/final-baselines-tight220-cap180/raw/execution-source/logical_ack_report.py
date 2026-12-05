"""Use the sealed source's actual compact reader and unchanged ACK judgement."""
from collections import defaultdict
import importlib
import json
from pathlib import Path


def report(lane, source, ready, entry):
    if not entry:
        return dict(status="unknown_actual_expansion_entry_not_bound", pass_=None)
    module = importlib.import_module(entry["module"])
    assert Path(module.__file__).resolve().is_relative_to(source.resolve())
    reader = getattr(module, entry["function"])
    ack_module = importlib.import_module(entry.get("ack_module", "ack_witnesses"))
    assert Path(ack_module.__file__).resolve().is_relative_to(source.resolve())
    judge = getattr(ack_module, entry.get("ack_function", "ack_witnesses"))
    ranks = {r["pid"]: str(rank) for rank, r in ready["ranks"].items()}
    grouped = defaultdict(list)
    paths = entry.get("files") or getattr(module, "TRACE_FILES")
    for name in paths:
        path = lane / name
        if entry.get("input_kind") == "decoded_json_rows":
            def decoded():
                with path.open() as stream:
                    for line in stream:
                        if line.strip():
                            yield json.loads(line)
            events = reader(decoded())
        else:
            events = reader(path)
        for row in events:
            rank = ranks.get(row.get("pid"))
            if rank is not None:
                grouped[rank].append(row)
    results = {rank: judge(grouped[rank]) for rank in map(str, range(8))}
    return dict(status="actual_source_reader_and_original_ACK_judgement", reader_entry=entry,
                per_rank=results, pass_=all(row["pass_"] for row in results.values()),
                raw_compact_rows_are_not_logical_event_counts=True,
                scope="Actual expanded identities/timestamps feed the original ACK audit; no replacement of its judgement.")
