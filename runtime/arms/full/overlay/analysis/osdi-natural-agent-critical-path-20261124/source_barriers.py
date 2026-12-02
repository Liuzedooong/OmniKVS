"""Freeze the user-turn barriers after each preselected natural pressure window."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "osdi-agent-resident-service-20261123" / "freeinference"


def main(shard):
    budget_bytes = (OLD / "deployed-budget.json").read_bytes()
    cases_bytes = (OLD / "closure.json").read_bytes()
    budget = json.loads(budget_bytes)
    cases = json.loads(cases_bytes)["cases"]
    assert sha256(shard.read_bytes()).hexdigest() == budget["source_sha256"]
    with subprocess.Popen(["zstd", "-dc", str(shard)], stdout=subprocess.PIPE) as job:
        roots = {r["session_id"]: r["requests"] for r in map(json.loads, job.stdout)}
        assert job.wait() == 0

    def describe(member):
        sid, i = member["session"], member["step"]
        rows = roots[sid]
        row = rows[i]
        gaps = [(j, rows[j]["start_ms"] - rows[j-1]["end_ms"]) for j in range(i+1, len(rows))
                if rows[j]["step_trigger"] == "user"]
        assert all(gap >= 0 for _, gap in gaps)
        turn_end = gaps[0][0] - 1 if gaps else len(rows)-1
        return {"session":sid, "step":i, "turn":row["turn_index"], "turn_end_step":turn_end,
                "user_barriers_to_end":len(gaps), "first_user_gap_ms":gaps[0][1] if gaps else 0,
                "sum_user_gaps_ms":sum(gap for _, gap in gaps)}

    result = []
    assert len(cases) == len(budget["cases"])
    for case, economics in zip(cases, budget["cases"]):
        assert case["target"] == economics["target"]
        if economics["fits"]:
            result.append({"target": describe(case["target"]), "peers": list(map(describe, case["peers"]))})
    assert len(result) == 9
    print(json.dumps({"source_sha256":budget["source_sha256"],
          "analyzer_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
          "frozen_budget_sha256":sha256(budget_bytes).hexdigest(),
          "frozen_windows_sha256":sha256(cases_bytes).hexdigest(),
          "scope":"Published source durations, assuming subsequent user offers on the source clock; "
                  "not GPU evidence and not a delay estimate for the replay.",
          "windows":result}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    main(parser.parse_args().shard)
