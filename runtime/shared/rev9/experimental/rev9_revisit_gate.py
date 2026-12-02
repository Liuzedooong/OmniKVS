"""Gate original root turns while leaving AgentX's spawn/join graph intact."""
import asyncio
import json
import os
from pathlib import Path
import time

from aiperf.timing.strategies import cache_bust

original_marker = cache_bust.build_cache_bust_marker


def stable_marker(benchmark_id, recycle_pass, trajectory_index, trace_id, *, target):
    # Fixed across policy arms and independent of root start order.
    return original_marker("osdi-rev9-weka", 0, 0, trace_id, target=target)


cache_bust.build_cache_bust_marker = stable_marker

from aiperf.credit.issuer import CreditIssuer

CONFIG = json.loads(Path(os.environ["REV9_REPLAY_GATE"]).read_text())
LOG = Path(CONFIG["log"])
ROOTS = CONFIG["roots"]


def audit(event, root, turn_index, **detail):
    row = {"event": event, "root": root, "turn_index": turn_index,
           "time_unix": time.time(), **detail}
    fd = os.open(LOG, os.O_APPEND | os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        os.write(fd, (json.dumps(row) + "\n").encode())
    finally:
        os.close(fd)


async def permit(issuer, turn):
    rid = turn.conversation_id
    if rid not in ROOTS:
        if rid.split("::", 1)[0] not in ROOTS:
            raise RuntimeError(f"unknown Weka root {rid}")
        return True
    gate = ROOTS[rid]
    index = turn.turn_index
    relative = gate["offset_s"] + index * CONFIG["interval_s"]
    earliest = CONFIG["start_unix"] + relative
    parked = time.time() < earliest
    if parked:
        audit("park", rid, index, release_s=relative)
    while time.time() < earliest:
        checker = getattr(issuer, "_stop_checker", None)
        if checker is not None:
            allowed = (checker.can_start_new_session() if index == 0
                       else checker.can_send_any_turn())
            if not allowed:
                audit("expired", rid, index, release_s=relative)
                return False
        await asyncio.sleep(min(0.25, max(0, earliest - time.time())))
    audit("release", rid, index, release_s=relative, parked=parked)
    return True


def gated(original):
    async def dispatch(issuer, turn, *args, **kwargs):
        if not await permit(issuer, turn):
            return False
        return await original(issuer, turn, *args, **kwargs)
    return dispatch


CreditIssuer.issue_credit = gated(CreditIssuer.issue_credit)
CreditIssuer.try_issue_credit = gated(CreditIssuer.try_issue_credit)
