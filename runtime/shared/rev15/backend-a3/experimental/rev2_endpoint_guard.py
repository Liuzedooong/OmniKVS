"""Preserve a valid hybrid checkpoint boundary after native cache-mode truncation.

The native allocator may shorten a KV hit to available host pages. An arbitrary
KV page is not necessarily a Mamba checkpoint. Revalidate only a changed (or
previously unverified) endpoint before the first KV I/O batch. An invalid cut
returns zero to the ORIGINAL batch loop: it still emits the same progressive
ACK count, sidecar completion ACK and final completion, including across TP.

This conservative guard does not reallocate, change hashes, resize host indices,
publish a shorter prefix, create a new collective, or change queue policy.
Its explicit fallback can recompute; that cost is not a compression finding.
Install identically for raw, CC, CG and GG. It does not eliminate cleaner races
between an existence check and subsequent I/O.
"""
from __future__ import annotations
import functools
import inspect
import json
import logging
import os
import time

LOG=logging.getLogger(__name__)

def _append(row):
    path=os.getenv("REV2_ENDPOINT_TRACE") or os.getenv("E1_CONTEXT_NIXL_TRACE")
    if not path:return
    try:
        data=(json.dumps(row,sort_keys=True)+"\n").encode()
        fd=os.open(path,os.O_WRONLY|os.O_APPEND|os.O_CREAT,0o644)
        try:
            if os.write(fd,data)!=len(data):raise OSError("short endpoint guard trace write")
        finally:os.close(fd)
    except Exception:LOG.exception("could not record endpoint guard")

def install():
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import HybridCacheController
    from sglang.srt.mem_cache.hicache_storage import HiCacheStorageExtraInfo,PoolHitPolicy,PoolName
    cls=HybridCacheController
    if getattr(cls,"_rev2_endpoint_guard_installed",False):return
    query=cls._storage_hit_query
    batch=cls._page_transfer_kv_batch
    expected=["self","operation","batch_hashes","batch_host_indices","extra_info","kv_derived_transfers"]
    if list(inspect.signature(batch).parameters)!=expected:
        raise RuntimeError("native KV batch signature changed; endpoint guard requires review")

    def needs_checkpoint(operation):
        return any(t.hit_policy==PoolHitPolicy.TRAILING_PAGES and t.indices_from_pool!=PoolName.KV
                   for t in (getattr(operation,"pool_transfers",None) or []))

    @functools.wraps(query)
    def record_query(self,operation,*args,**kwargs):
        unchecked=bool(getattr(operation,"assume_stored",False))
        hashes,tokens=query(self,operation,*args,**kwargs)
        operation._rev2_original_hit_tokens=int(tokens)
        operation._rev2_original_endpoint=hashes[-1] if hashes else None
        operation._rev2_original_endpoint_checked=not unchecked
        operation._rev2_endpoint_guard_checked=False
        operation._rev2_endpoint_guard_declined=False
        return hashes,tokens

    @functools.wraps(batch)
    def checked_batch(self,operation,batch_hashes,batch_host_indices,extra_info,kv_derived_transfers):
        if not getattr(operation,"_rev2_endpoint_guard_checked",False) and needs_checkpoint(operation):
            operation._rev2_endpoint_guard_checked=True
            saved=getattr(operation,"sidecar_hash_values",None)
            hashes=saved or operation.hash_value
            pages=int(operation.sidecar_hit_pages) if saved is not None else len(operation.hash_value)
            chain=list(hashes[:pages])
            endpoint=chain[-1] if chain else None
            original=getattr(operation,"_rev2_original_endpoint",None)
            changed=endpoint!=original or not getattr(operation,"_rev2_original_endpoint_checked",False)
            if changed:
                t0=time.perf_counter();valid_pages=0;error=None
                try:
                    if not chain or len(chain)!=pages:raise ValueError("invalid sidecar boundary layout")
                    info=HiCacheStorageExtraInfo(prefix_keys=list(operation.prefix_keys) if operation.prefix_keys else None)
                    hit=self.storage_backend.batch_exists_v2(chain,operation.pool_transfers,info)
                    valid_pages=int(hit.kv_hit_pages)
                except Exception as exc:
                    error=f"{type(exc).__name__}: {exc}"
                valid=error is None and valid_pages==pages
                handle=getattr(operation,"handle",None)
                indices=getattr(operation,"host_indices",None)
                row={"event":"endpoint_guard","decision":"continue" if valid else "fallback",
                    "reason":"changed_endpoint_valid" if valid else "changed_endpoint_without_complete_checkpoint",
                    "rid":getattr(handle,"rid",getattr(operation,"request_id",None)),
                    "attempt_id":getattr(handle,"attempt_id",None),"operation_id":getattr(operation,"id",None),
                    "rank":getattr(self,"tp_rank",None),"pid":os.getpid(),"time_unix":time.time(),
                    "original_hit_tokens":getattr(operation,"_rev2_original_hit_tokens",None),
                    "admitted_tokens":int(operation.storage_hit_count),
                    "actual_alloc_tokens":int(indices.numel()) if indices is not None else 0,
                    "valid_prefix_tokens":valid_pages*self.page_size,
                    "validated_range_tokens":pages*self.page_size,
                    "storage_start":getattr(operation,"storage_start",None),
                    "original_endpoint":original,"actual_endpoint":endpoint,
                    "validation_s":time.perf_counter()-t0,
                    "no_kv_io_on_fallback":True,"native_ack_sequence_preserved":True}
                if error:row["error"]=error
                _append(row)
                if not valid:
                    operation._rev2_endpoint_guard_declined=True
                    LOG.warning("Rev2 endpoint guard fallback req=%s original_hit=%s admitted=%s valid_prefix=%s; no KV IO",
                                row["rid"],row["original_hit_tokens"],row["admitted_tokens"],row["valid_prefix_tokens"])
                    return 0
        if getattr(operation,"_rev2_endpoint_guard_declined",False):return 0
        return batch(self,operation,batch_hashes,batch_host_indices,extra_info,kv_derived_transfers)

    cls._storage_hit_query=record_query
    cls._page_transfer_kv_batch=checked_batch
    cls._rev2_endpoint_guard_installed=True
    LOG.info("Rev2 hybrid endpoint guard installed: unchanged native allocator and progressive ACK sequence")
