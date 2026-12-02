"""Experimental bounded TP1 request-owned Host checkpoint hold.

Standalone candidate, not installed by bench. No byte-cap claim: the native
receipt does not measure host bytes indirectly protected by the radix tree.
The scheduler owns this object and all of its operations; never call from an IO
thread. A failed native decrement is fatal and retains the receipt for audit.
"""
from __future__ import annotations
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass

LOG = logging.getLogger(__name__)


def trace(event, **data):
    path = os.getenv('READY_HOLD_TRACE')
    if not path:
        return
    try:
        payload = (json.dumps({'event':event, 'time_unix_ns':time.time_ns(),
                   'monotonic_ns':time.monotonic_ns(), 'pid':os.getpid(), **data},
                   sort_keys=True, allow_nan=False)+'\n').encode()
        fd=os.open(path, os.O_CREAT|os.O_APPEND|os.O_WRONLY, 0o644)
        try:
            if os.write(fd,payload) != len(payload): raise OSError('short hold trace')
        finally: os.close(fd)
    except BaseException:
        LOG.exception('ready-hold telemetry failed')


def _safe_trace(event, **data):
    try:trace(event, **data)
    except BaseException:pass


@dataclass
class Hold:
    handle: object
    operation_id: int
    generation: int
    node: int
    receipt: object
    acquired_at: float
    expires_at: float
    loaded_tokens: int
    storage_start: int


class ReadyHolds:
    def __init__(self, tree, *, max_holds=4, ttl_s=60.0, clock=time.monotonic, emit=trace):
        if type(max_holds) is not int or not 0 < max_holds <= 4:
            raise ValueError('max_holds must be 1..4')
        if not 0 < ttl_s <= 60:
            raise ValueError('ttl_s must be in (0,60]')
        self.tree=tree; self.max_holds=max_holds; self.ttl_s=float(ttl_s)
        self.clock=clock; self.emit=emit; self.holds={}; self.next_generation=0

    def _event(self, event, **data):
        try: self.emit(event, **data)
        except BaseException:
            try:LOG.exception('ready-hold telemetry failed')
            except BaseException:pass

    @staticmethod
    def _identity(handle):
        return {'rid':handle.rid,'attempt_id':handle.attempt_id}

    def release(self, handle, reason, *, operation_id=None):
        hold=self.holds.get(handle)
        if hold is None: return False
        if operation_id is not None and operation_id != hold.operation_id:
            self._event('ready_hold_release_stale', **self._identity(handle),
                        expected_operation_id=hold.operation_id, operation_id=operation_id,reason=reason)
            return False
        # Never remove the receipt before native dec succeeds. Failed dec
        # aborts the run and leaves explicit evidence instead of silent leakage.
        try:
            self.tree.dec_host_lock_ref(hold.node, hold.receipt)
        except BaseException as exc:
            self._event('ready_hold_release_failed', **self._identity(handle),
                        operation_id=hold.operation_id,generation=hold.generation,node=hold.node,reason=reason,error=repr(exc))
            raise RuntimeError('ready checkpoint hold release failed; run invalid') from exc
        del self.holds[handle]
        pending=getattr(self.tree, '_ready_loaded_generations', None)
        if pending is not None and pending.get(handle)==(hold.operation_id, hold.generation):
            pending.pop(handle, None)
        now=self.clock()
        self._event('ready_hold_released', **self._identity(handle), operation_id=hold.operation_id,
                    generation=hold.generation,node=hold.node, reason=reason,held_s=max(0,now-hold.acquired_at),
                    expiry_overrun_s=max(0,now-hold.expires_at),
                    loaded_tokens=hold.loaded_tokens,remaining=len(self.holds))
        return True

    def expire(self):
        now=self.clock()
        for handle,hold in list(self.holds.items()):
            if now >= hold.expires_at: self.release(handle,'ttl',operation_id=hold.operation_id)

    def acquire(self, handle, operation_id, node, loaded_tokens, storage_start):
        if type(operation_id) is not int or type(loaded_tokens) is not int or loaded_tokens <= 0:
            raise ValueError('hold requires positive loaded length and operation identity')
        if type(storage_start) is not int or storage_start < 0 or node is None:
            raise ValueError('invalid hold endpoint')
        self.expire()
        prior=self.holds.get(handle)
        if prior and prior.operation_id == operation_id:
            if (prior.node,prior.loaded_tokens,prior.storage_start)!=(node,loaded_tokens,storage_start):
                raise RuntimeError('same operation changed ready-hold endpoint; run invalid')
            self._event('ready_hold_duplicate', **self._identity(handle),operation_id=operation_id,generation=prior.generation)
            return (prior.operation_id,prior.generation)
        if prior:
            self.release(handle,'replaced',operation_id=prior.operation_id)
        if len(self.holds) >= self.max_holds:
            self._event('ready_hold_declined', **self._identity(handle),operation_id=operation_id,
                        reason='entry_cap',generation=None,max_holds=self.max_holds)
            return None
        now=self.clock()
        receipt=self.tree.inc_host_lock_ref(node).to_dec_params()
        try:
            self.next_generation+=1
            hold=Hold(handle,operation_id,self.next_generation,node,receipt,now,now+self.ttl_s,loaded_tokens,storage_start)
            self.holds[handle]=hold
        except BaseException:
            # If recording failed after acquisition, failure to undo is fatal.
            try:self.tree.dec_host_lock_ref(node,receipt)
            except BaseException as exc:raise RuntimeError('ready hold rollback failed; run invalid') from exc
            raise
        self._event('ready_hold_acquired', **self._identity(handle), operation_id=operation_id,
                    node=node,loaded_tokens=loaded_tokens,storage_start=storage_start,
                    generation=hold.generation,ttl_s=self.ttl_s,active=len(self.holds),protected_bytes='UNKNOWN')
        return (hold.operation_id,hold.generation)

    def release_generation(self, handle, token, reason):
        hold=self.holds.get(handle)
        if hold is None:return False
        if token != (hold.operation_id,hold.generation):
            self._event('ready_hold_release_stale', **self._identity(handle),
                        token=token,expected=(hold.operation_id,hold.generation),reason=reason)
            return False
        return self.release(handle,reason,operation_id=hold.operation_id)

    def release_all(self, reason):
        for handle in list(self.holds):self.release(handle,reason)

    def snapshot(self):
        return {'active_holds':len(self.holds),'max_holds':self.max_holds,
                'protected_bytes':'UNKNOWN'}


def _enabled():
    value=os.getenv('READY_HOLD_MODE','off')
    if value not in ('off','on'):
        raise RuntimeError('READY_HOLD_MODE must be off or on')
    return value=='on'


def _manager(tree, *, create=False):
    if not _enabled():return None
    state=getattr(tree,'_ready_holds',None)
    if state is None and create:
        if tree.tp_world_size!=1 or tree.pp_size!=1 or tree.host_memory_mode!='cache' or tree.buffer_pipeline is not None:
            raise RuntimeError('ready hold requires TP1/PP1 cache mode')
        state=ReadyHolds(tree);tree._ready_holds=state
    return state


def _eligibility(tree, operation, insert_result, loaded_tokens, anchor_node):
    """Read-only eligibility predicate shared by both policy arms."""
    from sglang.srt.mem_cache.hicache_storage import PoolName
    if tree.tp_world_size!=1 or tree.pp_size!=1 or tree.host_memory_mode!='cache' or tree.buffer_pipeline is not None:
        return False,'unsupported_topology'
    if operation.storage_start!=0:return False,'nonzero_storage_start'
    if not tree.tree_core.is_root(anchor_node):return False,'nonroot_anchor'
    if insert_result.prefix_len!=0:return False,'matched_head_not_protected'
    if insert_result.host_insert_dropped or insert_result.inserted_host_node is None:
        return False,'insert_not_committed'
    if insert_result.mamba_exist:return False,'mamba_already_present'
    if loaded_tokens <= 0 or loaded_tokens != operation.completed_tokens:
        return False,'incomplete_loaded_span'
    if operation.completed_tokens != len(operation.hash_value)*tree.page_size:
        return False,'incomplete_kv'
    mamba=[t for t in operation.pool_transfers or [] if t.name==PoolName.MAMBA]
    if len(mamba)!=1 or len(mamba[0].keys or ())!=1:
        return False,'unsupported_mamba_transfer'
    if operation.pool_storage_result.extra_pool_hit_pages.get(PoolName.MAMBA,0)!=1:
        return False,'mamba_read_incomplete'
    return True,'eligible'


def try_hold_ready(tree, operation, insert_result, loaded_tokens, anchor_node):
    """After complete commit, before old anchor unlock; OFF records eligibility.

    Eligibility alone cannot establish capacity, receipt ownership or that a
    checkpoint would have survived/been used. Existing observer fingerprints
    still do not prove node generation across an eviction or split.
    """
    enabled=_enabled();handle=operation.handle
    # A new ready operation supersedes older ownership even if ineligible.
    if enabled:
        prior=_manager(tree)
        if prior and handle in prior.holds and prior.holds[handle].operation_id!=operation.id:
            prior.release(handle,'new_operation',operation_id=prior.holds[handle].operation_id)
    try:
        eligible,reason=_eligibility(tree,operation,insert_result,loaded_tokens,anchor_node)
    except BaseException as exc:
        try:trace('ready_hold_eligibility',rid=handle.rid,attempt_id=handle.attempt_id,
                  operation_id=operation.id,mode='on' if enabled else 'off',eligible=None,
                  reason='predicate_error',error=repr(exc))
        except BaseException:pass
        if enabled:raise RuntimeError('ready hold eligibility invalid; run invalid') from exc
        return False
    try:
        node=None if insert_result.inserted_host_node is None else int(insert_result.inserted_host_node)
        endpoint=hashlib.sha256(str(operation.hash_value[-1]).encode('utf-8')).hexdigest() if operation.hash_value else None
        trace('ready_hold_eligibility',rid=handle.rid,attempt_id=handle.attempt_id,
              operation_id=operation.id,mode='on' if enabled else 'off',eligible=eligible,
              reason=reason,node=node,storage_start=operation.storage_start,
              loaded_tokens=loaded_tokens,endpoint_digest=endpoint,
              identity_note='digest_match_is_not_node_generation_proof')
    except BaseException:
        pass  # Telemetry must never alter receipt ownership or native execution.
    if not eligible:
        if enabled:
            if reason=='unsupported_topology':raise RuntimeError('ready hold requires TP1/PP1 cache mode')
            _safe_trace('ready_hold_declined',rid=handle.rid,attempt_id=handle.attempt_id,
                  operation_id=operation.id,reason=reason)
        return False
    if not enabled:return False
    state=_manager(tree,create=True)
    return state.acquire(handle,operation.id,insert_result.inserted_host_node,
                         loaded_tokens,operation.storage_start)


def release_for_request(tree, handle, reason, *, operation_id=None):
    state=_manager(tree)
    return state.release(handle,reason,operation_id=operation_id) if state else False


def release_all(tree, reason):
    state=_manager(tree)
    if state:state.release_all(reason)


def expire(tree):
    state=_manager(tree)
    if state:state.expire()



def release_generation(tree, handle, token, reason):
    if token is None:return False
    state=_manager(tree)
    return state.release_generation(handle,token,reason) if state else False


def finish_request_generation(cache, req, token, reason, *, fulfilled_tokens=None, native_admission_ok=None):
    """Release only the token bound to this Req by the scheduler pop.

    Call from the synchronous admission/retraction path, after native
    bookkeeping. Unsupported wrappers have no callback and rely on TTL/abort.
    """
    if token is None:
        if _enabled() and reason == 'abort':
            try:trace('ready_hold_release_ambiguous',rid=req.rid,
                      attempt_id=req.cache_request_handle.attempt_id,reason='abort_token_missing')
            except BaseException:pass
        return False
    callback=getattr(cache,'release_ready_hold_generation',None)
    if not callable(callback):
        _safe_trace('ready_hold_release_ambiguous',rid=req.rid,
              attempt_id=req.cache_request_handle.attempt_id,
              token=token,reason='unsupported_cache_wrapper')
        if getattr(req,'_ready_hold_generation',None)==token:
            req._ready_hold_generation=None
        return False
    # Clear only after callback returns; invalid native receipt must invalidate
    # the run and remain available for diagnosis.
    result=callback(req.cache_request_handle,token,reason)
    if native_admission_ok is not None:
        _safe_trace('ready_hold_admission_outcome', rid=req.rid,
              attempt_id=req.cache_request_handle.attempt_id,
              operation_id=token[0],generation=token[1],
              fulfilled_storage_tokens=fulfilled_tokens,
              native_admission_ok=native_admission_ok,
              released_matching_hold=result is True,
              note='request accounting; not proof that a specific page was consumed')
    if getattr(req,'_ready_hold_generation',None)==token:
        req._ready_hold_generation=None
    return result


def install_quiescence_observer():
    """Add a fail-closed hold receipt count to scheduler-thread snapshots.

    The caller must validate that the patched native cache and this helper are
    the frozen effective sources. A missing hook is unknown, even in off mode.
    """
    import rev15_observability as obs
    original=obs.snapshot
    if getattr(original,'_ready_hold_wrapped',False):
        raise RuntimeError('duplicate ready hold snapshot wrapper')
    def snapshot(tree,mode):
        row=original(tree,mode)
        try:
            if getattr(tree,'_ready_hold_hooks_installed',False) is not True:
                raise RuntimeError('ready hold cache hook absent')
            state=getattr(tree,'_ready_holds',None)
            if state is not None and not isinstance(state,ReadyHolds):
                raise RuntimeError('unknown ready hold manager')
            if not _enabled() and state is not None and state.holds:
                raise RuntimeError('hold receipt present in off mode')
            count=len(state.holds) if state is not None else 0
            component={'known':True,'applicable':True,'count':count}
        except Exception:
            component={'known':False,'applicable':True,'count':None}
        row['components']['ready_holds_active']=component
        return row
    snapshot._ready_hold_wrapped=True
    obs.snapshot=snapshot
