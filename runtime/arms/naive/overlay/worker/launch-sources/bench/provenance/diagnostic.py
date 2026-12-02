"""Bounded native backup provenance observer. No scheduling or cache mutation.

Explicitly installed after the a3 backend; scheduler-thread TLS bridges actual
native events, never guesses node identity across a radix split. Missing hashes,
ambiguous state and overflow remain UNKNOWN. Output contains digests, not text.
"""
import functools
import hashlib
import json
import os
import threading
import time
from collections import Counter

_LOCAL=threading.local()
_LOCK=threading.Lock()
_INSTALLED=False
_NODE_LIMIT=32
_TOKEN_LIMIT=131072
_COUNTS={'snapshot_actions':0,'snapshot_overflow':0,'observation_errors':0,'event_errors':0}
_REASON_COUNTS=Counter()
_REASON_LIMIT={'raw_pool_capacity':256,'conflict':64,'other':32}


def emit(event,**fields):
    path=os.environ.get('OSDI_PROVENANCE_TRACE')
    if not path:return
    try:
        data=(json.dumps({'event':event,'pid':os.getpid(),'wall_ns':time.time_ns(),
                          'monotonic_ns':time.monotonic_ns(),**fields},
                         sort_keys=True,allow_nan=False)+'\n').encode()
        with _LOCK:
            fd=os.open(path,os.O_WRONLY|os.O_APPEND|os.O_CREAT,0o644)
            try:
                if os.write(fd,data)!=len(data):raise OSError('short provenance write')
            finally:os.close(fd)
    except BaseException:
        _COUNTS['event_errors']+=1


def safe(event,fn):
    try:emit(event,**fn())
    except BaseException as exc:
        _COUNTS['observation_errors']+=1
        emit('provenance_observation_error',where=event,error=type(exc).__name__)


def digest(x):return hashlib.sha256(str(x).encode('utf8')).hexdigest()


def snapshot_node(tree,node):
    """Read the production conflict ABI, without mutating or emitting tokens."""
    core=tree.tree_core;page=tree.page_size
    result={'node':int(node),'known':False,'identity':'UNKNOWN','hash_source':'UNKNOWN',
            'absolute_endpoint_tokens':None}
    try:
        binding=core._binding;getter=binding.rev15_conflict_node
        cursor=node;parts=[];namespace=None;seen=set();token_count=0
        while cursor is not None:
            if cursor in seen or len(seen)>=64:raise ValueError('ancestor cycle or depth cap')
            seen.add(cursor);parent,tokens,extra,salt,bigram,pending=getter(cursor)
            if type(bigram) is not bool or bigram:raise ValueError('bigram unsupported')
            if parent is not None:
                current=(extra,salt)
                if namespace is not None and namespace!=current:raise ValueError('namespace mismatch')
                namespace=current;token_count+=len(tokens)
                if token_count>_TOKEN_LIMIT:raise ValueError('token cap')
                parts.append(tuple(tokens))
            cursor=parent
        if namespace is None:raise ValueError('root namespace unavailable')
        tokens=[x for part in reversed(parts) for x in part]
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.mem_cache.utils import get_storage_hash_str
        key=RadixKey(tokens,extra_key=namespace[0],cache_salt=namespace[1],is_bigram=False).page_aligned(page)
        if not len(key):raise ValueError('no complete page')
        hashes=get_storage_hash_str(key,page_size=page)
        if not isinstance(hashes,list) or not hashes:raise ValueError('hash reconstruction empty')
        own=core.get_hash_values(node)
        if own and own[-1]!=hashes[-1]:raise ValueError('native/reconstructed endpoint mismatch')
        result.update(known=True,identity='hash_endpoint_not_generation',
            absolute_endpoint_tokens=len(key),logical_page_count=len(hashes),
            endpoint_digest=digest(hashes[-1]),first_page_digest=digest(hashes[0]),
            hash_source='production_reconstructed_native_checked' if own else 'production_reconstructed_unverified',
            expected_rev18_comparison='required')
        try:result['full_device_evicted']=bool(core.is_full_device_evicted(node))
        except BaseException:result['full_device_evicted']=None
        try:result['backuped']=bool(core.is_backuped(node))
        except BaseException:result['backuped']=None
        try:
            from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
            result['full_host_only']=core.component_has_host_value_only(node,ComponentType.FULL)
            result['mamba_host_only']=core.component_has_host_value_only(node,ComponentType.MAMBA)
        except BaseException:result['full_host_only']=result['mamba_host_only']=None
    except BaseException as exc:
        result['error']=type(exc).__name__
    return result


def snapshot_action(tree,nodes,reason):
    result={'nodes_count':len(nodes),'nodes':[int(n) for n in nodes[:_NODE_LIMIT]],
            'nodes_truncated':len(nodes)>_NODE_LIMIT,'snapshots':[],
            'snapshot_status':'UNKNOWN'}
    if tree.tp_world_size!=1 or tree.pp_size!=1 or tree.buffer_pipeline is not None:
        result['snapshot_status']='UNSUPPORTED_TOPOLOGY';return result
    category='raw_pool_capacity' if reason=='raw_pool_capacity' else ('conflict' if 'conflict' in str(reason) or 'dependency' in str(reason) else 'other')
    result['snapshot_category']=category
    if _REASON_COUNTS[category]>=_REASON_LIMIT[category]:
        _COUNTS['snapshot_overflow']+=1;result['snapshot_status']='OVERFLOW';return result
    _REASON_COUNTS[category]+=1;_COUNTS['snapshot_actions']+=1
    result['snapshots']=[snapshot_node(tree,n) for n in nodes[:_NODE_LIMIT]]
    try:
        backup=tree.cache_controller.l2_transfer_engine.rev9_backup
        snap=backup.pool.snapshot(persistent_leases=(backup._index_lease,))
        result['raw_pool']={k:snap.get(k) for k in ('capacity_bytes','used_bytes','free_bytes','largest_free_block','free_blocks','reservation_rejections')}
        result['raw_pool_note']='post-decision concurrent non-atomic snapshot'
    except BaseException:result['raw_pool']=None
    result['snapshot_status']='PARTIAL' if result['nodes_truncated'] else 'OBSERVED'
    return result


def install():
    global _INSTALLED
    if _INSTALLED:raise RuntimeError('provenance already installed')
    if os.environ.get('REV15_MODE')!='GG' or not os.environ.get('OSDI_PROVENANCE_TRACE'):
        raise RuntimeError('provenance requires explicit GG trace')
    import rev15_admission as admission
    import rev15_pipeline as pipeline
    import rev9_async_host as v9
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as Tree
    old_admission_trace=admission.trace;old_v9_trace=v9.trace
    old_chain=Tree._execute_and_commit_kv_backup;old_claim=admission.Admission.claim_transfers
    old_submit=pipeline.Rev15Backup.submit;old_get=v9.Restore.get

    @functools.wraps(old_admission_trace)
    def admission_trace(*args,**kwargs):
        try:
            ctx=getattr(_LOCAL,'action',None);event=args[0] if args else kwargs.get('event')
            if ctx is not None and event in ('rev15_admission_declined','rev15_admission_reserved','rev15_admission_local_deferred'):
                ctx['events'].append({'event':event,**{k:kwargs.get(k) for k in ('reason','intent_id','bytes','frames','node')}})
        except BaseException:_COUNTS['observation_errors']+=1
        return old_admission_trace(*args,**kwargs)

    @functools.wraps(old_v9_trace)
    def v9_trace(*args,**kwargs):
        try:
            event=kwargs.get('event');submit=getattr(_LOCAL,'submit',None);restore=getattr(_LOCAL,'restore',None)
            if event=='rev9_backup_submitted' and submit is not None:submit['sequences'].append(kwargs.get('sequence'))
            if event in ('rev15_restore_deferred','rev15_restore_bypass','rev15_restore_prepare_queued') and restore is not None:
                restore['events'].append({'event':event,'reason':kwargs.get('reason'),'bytes':kwargs.get('bytes')})
        except BaseException:_COUNTS['observation_errors']+=1
        return old_v9_trace(*args,**kwargs)

    @functools.wraps(old_chain)
    def chain(tree,action,*args,**kwargs):
        prior=getattr(_LOCAL,'action',None);ctx={'events':[]};_LOCAL.action=ctx;start=time.monotonic_ns()
        try:result=old_chain(tree,action,*args,**kwargs)
        finally:_LOCAL.action=prior
        native_duration=time.monotonic_ns()-start
        def record():
            observed_start=time.monotonic_ns()
            nodes=list(action.node_ids);failed=(result==0 or any(e['event'] in ('rev15_admission_declined','rev15_admission_local_deferred') for e in ctx['events']))
            failure_reason=next((e.get('reason') for e in ctx['events'] if e['event'] in ('rev15_admission_declined','rev15_admission_local_deferred')),None)
            data=snapshot_action(tree,nodes,failure_reason) if failed else {'nodes_count':len(nodes),'nodes':[int(n) for n in nodes[:_NODE_LIMIT]],'nodes_truncated':len(nodes)>_NODE_LIMIT,'snapshot_status':'not_requested'}
            try:
                import rev17_metrics
                rid=getattr(rev17_metrics._LOCAL,'rid',None)
            except BaseException:rid=None
            data.update(rid=rid,admission_events=ctx['events'],native_result=result,
                        native_action_elapsed_ns=native_duration,
                        observation_elapsed_ns=time.monotonic_ns()-observed_start)
            return data
        safe('provenance_backup_action',record)
        return result

    @functools.wraps(old_claim)
    def claim(obj,engine,transfers):
        result=old_claim(obj,engine,transfers)
        try:
            ctx=getattr(_LOCAL,'submit',None)
            if ctx is not None:
                owners=Counter((v.intent_id,int(v.node_id),v.component) for v in result[0].values())
                ctx['claims'].append([{'intent_id':x,'node_id':y,'component':z,'frames':n} for (x,y,z),n in owners.items()])
        except BaseException:_COUNTS['observation_errors']+=1
        return result

    @functools.wraps(old_submit)
    def submit(obj,engine,transfers):
        prior=getattr(_LOCAL,'submit',None);ctx={'claims':[],'sequences':[]};_LOCAL.submit=ctx
        try:result=old_submit(obj,engine,transfers)
        finally:_LOCAL.submit=prior
        safe('provenance_ticket_binding',lambda:{'sequence':ctx['sequences'][0] if len(ctx['sequences'])==1 else None,
             'owners':ctx['claims'][0] if len(ctx['claims'])==1 else [],
             'identity_status':'EXACT_SAME_SUBMIT_STACK' if len(ctx['sequences'])==len(ctx['claims'])==1 else 'UNKNOWN'})
        return result

    @functools.wraps(old_get)
    def restore(obj,tree,req,anchor):
        prior=getattr(_LOCAL,'restore',None);handle=getattr(req,'cache_request_handle',None)
        ctx={'events':[],'prior_cause':'UNKNOWN','prior_notready_kind':'UNKNOWN'}
        try:
            candidates=[t for key,t in obj.pending.items() if key[0]==req.rid and key[1]==anchor and len(key)>3 and key[3]==handle]
            if len(candidates)==1 and candidates[0].future.done():
                exc=candidates[0].future.exception()
                if exc is not None and type(exc).__name__ in ('NotReady','QueueFull'):
                    ctx['prior_cause']=type(exc).__name__
                    if ctx['prior_cause']=='NotReady':
                        known={'entire ticket not raw ready':'TICKET_NOT_CAPTURED',
                               'requested GG frame is not sealed':'ENCODED_NOT_SEALED',
                               'frame ownership unknown or pending':'FRAME_OWNERSHIP_UNKNOWN',
                               'unknown capture representation':'UNKNOWN_REPRESENTATION'}
                        ctx['prior_notready_kind']=known.get(str(exc),'UNKNOWN')
        except BaseException:_COUNTS['observation_errors']+=1
        _LOCAL.restore=ctx
        try:result=old_get(obj,tree,req,anchor)
        finally:_LOCAL.restore=prior
        if ctx['events']:
            safe('provenance_restore_decision',lambda:{'rid':str(req.rid),'attempt_id':getattr(handle,'attempt_id',None),
                 'anchor':int(anchor),'events':ctx['events'],'prior_future_cause':ctx['prior_cause'],
                 'prior_notready_kind':ctx['prior_notready_kind']})
        return result

    admission.trace=admission_trace;v9.trace=v9_trace
    Tree._execute_and_commit_kv_backup=chain;admission.Admission.claim_transfers=claim
    pipeline.Rev15Backup.submit=submit;v9.Restore.get=restore
    _INSTALLED=True
    emit('provenance_installed',version=1,scope='GG TP1 cache',snapshot_action_limit=_REASON_LIMIT,node_limit=_NODE_LIMIT)
