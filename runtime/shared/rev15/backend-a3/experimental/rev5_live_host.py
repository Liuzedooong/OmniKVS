"""Hot-switchable Host INT4 CC/CG/GG while retaining actual compressed DRAM.

All three variants use the same persistent HICINT4 frame layout, pointers,
Mamba/conv checkpoint structure and native RawNIXL storage. We switch only
execution location at the entry to each L2 operation and hold that mode fixed
for its entire call. A completed restore writes all layers before returning;
remaining per-layer callbacks safely skip the work. When an epoch changes,
stale per-batch skip state is cleared (at worst duplicates a restore).
An operator-controlled atomic JSON file is read by both TP workers. The
in-flight operation is never changed half-way through. Every epoch actually
observed by a Host pool is acknowledged in the durable Host trace.
"""
from __future__ import annotations

from pathlib import Path
import json
import os
import threading
import time

import rev4_host_int4_paths as base
from rev3_host_compressed_pool import trace
# Capture original v4 class *before* patching module exports.
# Resolving base.OptimizedMHAHost inside a method after monkeypatch
# would recurse into LiveMHAHost itself.
_BASE_MHA = base.OptimizedMHAHost
_BASE_MAMBA = base.OptimizedMambaHost

MODE_FILE=os.getenv("REV5_MODE_CONTROL","")
if not MODE_FILE:
    raise RuntimeError("REV5_MODE_CONTROL must point to an owned control JSON file")

_cache_lock=threading.Lock()
_state={"mtime":None,"cached_at":0.0,"value":None}


def get_control():
    now=time.monotonic()
    with _cache_lock:
        if _state["value"] is not None and now-_state["cached_at"] < 0.08:
            return _state["value"]
        p=Path(MODE_FILE)
        stat=p.stat()
        if stat.st_mtime_ns!=_state["mtime"] or _state["value"] is None:
            doc=json.loads(p.read_text())
            if doc.get("mode") not in ("CC","CG","GG"):
                raise RuntimeError(f"unsupported Host mode {doc.get('mode')!r}")
            if not isinstance(doc.get("epoch"),int) or doc["epoch"]<0:
                raise RuntimeError("missing control epoch")
            if not isinstance(doc.get("active_limit"),int) or not 1<=doc["active_limit"]<=64:
                raise RuntimeError("invalid independent-agent limit")
            if not isinstance(doc.get("stage"),str) or not doc["stage"]:
                raise RuntimeError("missing named workload stage")
            _state["mtime"]=stat.st_mtime_ns
            _state["value"]=doc
        _state["cached_at"]=now
        return _state["value"]


class _HotMode:
    @property
    def exec_mode(self):
        local=getattr(self,"_rev5_local",None)
        mode=getattr(local,"mode",None) if local is not None else None
        return mode or getattr(self,"_rev5_default","CC")

    @exec_mode.setter
    def exec_mode(self,mode):
        if mode not in ("CC","CG","GG"):
            raise ValueError(mode)
        self._rev5_default=mode

    def _execute(self,pool,direction,func,*args,**kwargs):
        doc=get_control()
        mode=doc["mode"]
        epoch=doc["epoch"]
        local=getattr(self,"_rev5_local",None)
        if local is None:
            local=threading.local()
            self._rev5_local=local
        if getattr(local,"mode",None) is not None:
            raise RuntimeError("unexpected nested Host L2 mode override")
        previous=getattr(self,"_rev5_last_epoch",None)
        if previous!=epoch:
            # A transfer from the previous policy may have already restored
            # all layers. On epoch change fail safe: at most repeat work.
            if getattr(self,"_last_restored_batch",None) is not None:
                trace(event="rev5_epoch_discard_pending_skip",
                      pool=pool,prior_epoch=previous,
                      new_epoch=epoch,remaining_layers=len(
                          self._last_restored_batch.get("left",())))
                self._last_restored_batch=None
            self._rev5_last_epoch=epoch
            trace(event="rev5_mode_ack",pool=pool,mode=mode,epoch=epoch,
                  stage=doc["stage"],active_limit=doc["active_limit"],
                  load_policy=doc.get("load_policy","fixed"))
        local.mode=mode
        started=time.perf_counter()
        try:
            result=func(self,*args,**kwargs)
            return result
        finally:
            elapsed=time.perf_counter()-started
            trace(event="rev5_codec_op",pool=pool,direction=direction,
                  mode=mode,epoch=epoch,stage=doc["stage"],elapsed_s=elapsed)
            del local.mode


class LiveMHAHost(_HotMode,_BASE_MHA):
    def backup_from_device_all_layer(self,*args,**kwargs):
        return self._execute("kv","D2H",
            _BASE_MHA.backup_from_device_all_layer,*args,**kwargs)
    def load_to_device_per_layer(self,*args,**kwargs):
        return self._execute("kv","H2D",
            _BASE_MHA.load_to_device_per_layer,*args,**kwargs)


class LiveMambaHost(_HotMode,_BASE_MAMBA):
    def backup_from_device_all_layer(self,*args,**kwargs):
        return self._execute("mamba","D2H",
            _BASE_MAMBA.backup_from_device_all_layer,*args,**kwargs)
    def load_to_device_per_layer(self,*args,**kwargs):
        return self._execute("mamba","H2D",
            _BASE_MAMBA.load_to_device_per_layer,*args,**kwargs)


def install_live_host_pools():
    # Export initial static CC only to satisfy v4 constructor validation.
    if os.getenv("REV4_HOST_VARIANT") not in ("CC","CG","GG"):
        raise RuntimeError("set REV4_HOST_VARIANT=CC for v5")
    get_control()
    base.OptimizedMHAHost=LiveMHAHost
    base.OptimizedMambaHost=LiveMambaHost
    base.patch_sglang_host_pools()
    trace(event="rev5_live_host_installed",control_file=MODE_FILE)
