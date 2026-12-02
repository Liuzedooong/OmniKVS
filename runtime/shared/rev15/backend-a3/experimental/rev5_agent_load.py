"""Scoped runtime control of actual root-Agent session concurrency in AIPerf.

Loaded by sitecustomize ONLY for this benchmark client's Python interpreter.
The full 64-trace AgentX trajectory source remains intact; no fake GEMM or
synthetic benchmark workload is introduced. ConcurrencyManager already has a
supported set_session_limit() API with safe asyncio semaphore-debt handling.
We invoke it on the original asyncio loop, and never edit installed AIPerf.

The controller atomically updates a JSON containing active_limit 32/48/64.
An independent daemon thread observes that control and schedules updates on
the original asyncio loop. Each applied setting is recorded durably. Session
slots drain normally on decreases; sessions and DAGs are never truncated.
"""
from __future__ import annotations
import asyncio
import json
import os
from pathlib import Path
import threading
import time

from aiperf.timing.concurrency import ConcurrencyManager

_PATH=os.getenv("REV5_LOAD_CONTROL","")
_TRACE=os.getenv("REV5_LOAD_TRACE","")
if not _PATH or not _TRACE:
    raise RuntimeError("REV5_LOAD_CONTROL and REV5_LOAD_TRACE required")

_orig=ConcurrencyManager.configure_for_phase


def _control():
    v=json.loads(Path(_PATH).read_text())
    n=v.get("active_limit")
    if not isinstance(n,int) or n not in (32,48,64):
        raise RuntimeError(f"invalid active Agent limit {n}")
    return v


def _write_trace(record):
    row=json.dumps({"time":time.time(),"pid":os.getpid(),**record})+"\n"
    path=Path(_TRACE)
    path.parent.mkdir(parents=True,exist_ok=True)
    fd=os.open(path,os.O_CREAT|os.O_APPEND|os.O_WRONLY,0o644)
    try:os.write(fd,row.encode())
    finally:os.close(fd)


def _rev5_configure(self,phase,concurrency,prefill_concurrency):
    _orig(self,phase,concurrency,prefill_concurrency)
    if concurrency != 64:
        return
    current=_control()
    self.set_session_limit(phase,current["active_limit"])
    _write_trace({"event":"load_limit_applied","phase":str(phase),
                  "epoch":current["epoch"],"stage":current["stage"],
                  "requested_limit":current["active_limit"],"initial":True})
    loop=asyncio.get_running_loop()
    # Only one controller per timing orchestrator, but protect against repeated
    # configuration for WARMUP and PROFILING (separate phase keys).
    holder=getattr(self,"_rev5_watch_threads",None)
    if holder is None:
        holder={}
        self._rev5_watch_threads=holder
    if str(phase) in holder:
        return
    holder[str(phase)]=True

    def poll():
        last_epoch=current["epoch"]
        last_limit=current["active_limit"]
        while not loop.is_closed():
            try:
                update=_control()
                epoch=update["epoch"]
                limit=update["active_limit"]
                if epoch!=last_epoch or limit!=last_limit:
                    def commit(doc=update):
                        try:
                            self.set_session_limit(phase,doc["active_limit"])
                            self._rev5_ack=doc
                            _write_trace({
                                "event":"load_limit_applied",
                                "phase":str(phase),
                                "epoch":doc["epoch"],
                                "stage":doc["stage"],
                                "requested_limit":doc["active_limit"],
                                "initial":False,
                            })
                        except Exception as err:
                            _write_trace({"event":"load_limit_error",
                                          "error":repr(err),"epoch":doc.get("epoch")})
                    loop.call_soon_threadsafe(commit)
                    last_epoch,last_limit=epoch,limit
            except Exception as error:
                _write_trace({"event":"load_control_error",
                              "error":repr(error)})
            time.sleep(0.35)

    threading.Thread(target=poll,daemon=True,
                     name=f"rev5-session-limit-{phase}").start()


ConcurrencyManager.configure_for_phase=_rev5_configure
