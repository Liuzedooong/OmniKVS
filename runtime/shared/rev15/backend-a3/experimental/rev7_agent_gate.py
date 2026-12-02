"""Rev7 experiment-local, safe, async per-root cohort release/park control.

AIPerf agentic replay uses CreditIssuer.issue_credit for parent root turns
and dispatch_child_turn for child DAG turns. Patch BOTH entry points once in
the dedicated client process, before requesting concurrency/prefill slots.

For each original root program (not GUID session), apply the cohort permit:
  A -> B -> C: release starts
  C then B: cooperative park future turns, *not* in-flight HTTP cancellation.
  Past in-flight credits may already be queued with the issuer, so measure
  real ack traffic and in-flight HTTP decline; never infer pressure from control.

No global AIPerf packages are changed. In paused sessions, original full DAG
remains in process memory; issuer waits, with stop_checker guarded on each
wake so duration expiration cannot deadlock phase teardown. Original traces
remain immutable. A future resumption can release parked credits.
"""
from __future__ import annotations
import asyncio
import json
import os
from pathlib import Path
import time

from aiperf.credit.issuer import CreditIssuer
from aiperf.credit.dispatch import ChildDispatchResult

CONTROL=Path(os.environ["REV7_COHORT_CONTROL"])
MANIFEST=Path(os.environ["REV7_ROOT_MANIFEST"])
TRACE=Path(os.environ["REV7_GATE_TRACE"])
if not CONTROL.is_absolute() or not MANIFEST.is_absolute() or not TRACE.is_absolute():
    raise RuntimeError("rev7 requires absolute experiment-owned paths")

doc=json.loads(MANIFEST.read_text())
ROOTMAP={
    root["id"]:root["cohort"]
    for root in doc["roots"]
}
if len(ROOTMAP)!=128 or {v for v in ROOTMAP.values()}!={"A","B","C"}:
    raise RuntimeError("rev7 manifest needs exact 128 distinct original root IDs")

_orig_issue=CreditIssuer.issue_credit
_orig_try=CreditIssuer.try_issue_credit
_orig_child=CreditIssuer.dispatch_child_turn

def record(event,**info):
    obj={"time_unix":time.time(),"pid":os.getpid(),"event":event,**info}
    TRACE.parent.mkdir(parents=True,exist_ok=True)
    fd=os.open(TRACE,os.O_CREAT|os.O_WRONLY|os.O_APPEND,0o644)
    try:os.write(fd,(json.dumps(obj,ensure_ascii=False)+"\n").encode())
    finally:os.close(fd)

_state={"mtime_ns":None,"cached_until":0.0,"doc":None}
def get_control():
    # Stat every admission to avoid a stale allowed-cohort decision directly
    # after an atomic park update. We cache parsed JSON, never cached permits.
    now=time.monotonic()
    stat=CONTROL.stat()
    if _state["doc"] is None or stat.st_mtime_ns!=_state["mtime_ns"]:
        data=json.loads(CONTROL.read_text())
        allowed=data.get("allowed_cohorts")
        if not isinstance(allowed,list) or not set(allowed)<=set("ABC") or "A" not in allowed:
            raise RuntimeError("invalid allowed cohorts in experiment control")
        if not isinstance(data.get("epoch"),int) or data["epoch"]<0:
            raise RuntimeError("invalid cohort epoch")
        _state["doc"]=data
        _state["mtime_ns"]=stat.st_mtime_ns
    _state["cached_until"]=now+.12
    return _state["doc"]

def cohort_of(turn):
    # Synthetic Weka child conversation ID is <source-root-id>::sa:<suffix>
    # (or <id>::fa:<suffix>). It must map to the unique original root tree.
    root=turn.conversation_id.split("::",1)[0]
    if root not in ROOTMAP:
        raise RuntimeError(f"unknown original Weka root, refusing fake cohort: {root!r}")
    return ROOTMAP[root],root

async def wait_permit(self,turn,kind):
    cohort,root=cohort_of(turn)
    first_wait=None
    first_epoch=None
    while True:
        state=get_control()
        if cohort in state["allowed_cohorts"]:
            if first_wait is not None:
                record("park_released",root=root,cohort=cohort,
                       waited_seconds=round(time.monotonic()-first_wait,4),
                       original_epoch=first_epoch,epoch=state["epoch"],
                       kind=kind,turn_index=turn.turn_index)
            return True
        if first_wait is None:
            first_wait=time.monotonic()
            first_epoch=state["epoch"]
            record("park_begin",root=root,cohort=cohort,epoch=state["epoch"],
                   kind=kind,turn_index=turn.turn_index)
        checker=getattr(self,"_stop_checker",None)
        if checker is not None:
            # On benchmark expiration let normal issuer report phase done,
            # rather than leaving 128 suspended coroutines hanging forever.
            allowed=checker.can_send_child_turn() if turn.agent_depth else (
                checker.can_start_new_session()
                if (turn.turn_index==0 or turn.is_session_start)
                else checker.can_send_any_turn()
            )
            if not allowed:
                record("park_expired",root=root,cohort=cohort,kind=kind,
                       waited_seconds=round(time.monotonic()-first_wait,4),
                       epoch=state["epoch"],turn_index=turn.turn_index)
                return False
        await asyncio.sleep(.30)

async def controlled_issue(self,turn):
    permitted=await wait_permit(self,turn,"issue")
    if not permitted:return False
    result=await _orig_issue(self,turn)
    cohort,root=cohort_of(turn)
    record("credit_issuer_return",root=root,cohort=cohort,
           kind="parent",turn_index=turn.turn_index,agent_depth=turn.agent_depth,
           epoch=get_control()["epoch"],ret=str(result))
    return result

async def controlled_try(self,turn):
    permitted=await wait_permit(self,turn,"try")
    if not permitted:return False
    return await _orig_try(self,turn)

async def controlled_child(self,turn):
    permitted=await wait_permit(self,turn,"child")
    if not permitted:return ChildDispatchResult.REJECTED
    result=await _orig_child(self,turn)
    cohort,root=cohort_of(turn)
    record("credit_issuer_return",root=root,cohort=cohort,
           kind="child",turn_index=turn.turn_index,agent_depth=turn.agent_depth,
           epoch=get_control()["epoch"],ret=str(result))
    return result

CreditIssuer.issue_credit=controlled_issue
CreditIssuer.try_issue_credit=controlled_try
CreditIssuer.dispatch_child_turn=controlled_child
record("rev7_gate_installed",root_count=len(ROOTMAP),cohorts={"A":32,"B":32,"C":64},
       initial=get_control())
