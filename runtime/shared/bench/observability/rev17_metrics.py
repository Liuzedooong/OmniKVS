"""Small, read-only Rev17 target-identity and storage lifecycle telemetry.

Emits no prompt text/token IDs and makes no changes to cache state. All short
requests use the same hooks. Missing node, key or observation is unknown, not a
cache miss. REV17_TRACE must name an experiment-owned file before startup.
"""
import functools
import hashlib
import inspect
import json
import os
import re
import threading
import time

_LOCAL=threading.local()
_LOCK=threading.Lock()
_INSTALLED=False


def _emit(event, **data):
    record={'event':event,'time_unix_ns':time.time_ns(),'monotonic_ns':time.monotonic_ns(),
            'pid':os.getpid(),**data}
    payload=(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n').encode()
    fd=os.open(os.environ['REV17_TRACE'],os.O_CREAT|os.O_WRONLY|os.O_APPEND,0o644)
    try:
        with _LOCK:
            if os.write(fd,payload)!=len(payload):raise OSError('short telemetry write')
    finally:os.close(fd)


def _safe(event, fn):
    # Observation failures cannot modify scheduler/storage outcomes. A missing
    # or error event causes the offline strict verifier to fail closed.
    try: _emit(event,**fn())
    except Exception as exc:
        try:_emit('rev17_observation_error',observation=event,error=repr(exc))
        except Exception:pass


def _hash(value):return hashlib.sha256(str(value).encode('utf-8')).hexdigest()


def _keys(values):
    return [_hash(x) for x in values] if values is not None else None


def _node(core,node):
    if node is None:return {'node':None,'known':False}
    result={'node':int(node),'known':True}
    for name,fn in (('root',core.is_root),('full_device_evicted',core.is_full_device_evicted),
                    ('backuped',core.is_backuped),('ancestor_hash_digests',core.get_prefix_hash_values),
                    ('own_hash_digests',core.get_hash_values)):
        try:
            value=fn(node)
            result[name]=_keys(value) if name.endswith('hash_digests') else value
        except Exception as exc:
            result[name]=None;result[name+'_error']=type(exc).__name__
    return result


def _op(operation):
    handle=getattr(operation,'handle',None)
    return {'rid':getattr(handle,'rid',None), 'attempt_id':getattr(handle,'attempt_id',None),
            'operation_id':getattr(operation,'id',None)}


def _transfers(items):
    return [{'component':str(x.name),'key_digests':_keys(x.keys),
             'nodes_to_load':[int(n) for n in (x.nodes_to_load or ())],
             'indices_from_pool':str(x.indices_from_pool) if x.indices_from_pool is not None else None}
            for x in (items or [])]


def _physical(key):
    value=str(key); match=re.match(r'^([0-9a-f]{64})',value)
    kind=('temporal' if value.endswith('_mamba_temporal') else 'conv' if '_mamba_conv_' in value else
          'k' if value.endswith('_k') else 'v' if value.endswith('_v') else 'other')
    return {'physical_key_digest':_hash(value),'logical_key_digest':_hash(match.group(1)) if match else None,
            'component':kind}


def _require(fn,names):
    params=inspect.signature(fn).parameters
    if any(name not in params for name in names):
        raise RuntimeError('Rev17 hook signature drift: '+fn.__qualname__+' '+str(inspect.signature(fn)))


def install():
    global _INSTALLED
    if _INSTALLED:return
    if not os.environ.get('REV17_TRACE'):raise RuntimeError('REV17_TRACE is required')
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as Tree
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import HybridCacheController as Controller
    from sglang.srt.mem_cache.storage.nixl.hicache_nixl import HiCacheNixl
    from sglang.srt.mem_cache.utils import get_storage_hash_str

    def logical_hashes(key,page_size):
        return _keys(get_storage_hash_str(key.page_aligned(page_size),page_size=page_size))
    hooks=[(Tree,'insert',('self','params')),(Tree,'match_prefix',('self','params')),
        (Tree,'cache_unfinished_req',('self','req')),(Tree,'insert_req',('self','req','up_to')),
        (Tree,'_evict_device_next_node',('self','component_type','tracker')),
        (Tree,'_evict_device_leaf',('self','node_id','tracker')),(Tree,'_demote',('self','node_id','tracker')),
        (Controller,'write_storage',('self','host_indices','token_ids','hash_value','prefix_keys')),
        (Controller,'_storage_hit_query',('self','operation')),(Controller,'_page_transfer',('self','operation')),
        (Controller,'_page_backup',('self','operation')),
        (HiCacheNixl,'_batch_xfer',('self','keys','key_strs','host_buffers','direction'))]
    for cls,name,params in hooks:_require(getattr(cls,name),params)
    old_insert=Tree.insert;old_match=Tree.match_prefix
    def bind_req(old):
        @functools.wraps(old)
        def wrapped(tree,req,*args,**kwargs):
            prior=getattr(_LOCAL,'rid',None);_LOCAL.rid=getattr(req,'rid',None)
            try:return old(tree,req,*args,**kwargs)
            finally:_LOCAL.rid=prior
        return wrapped
    Tree.cache_unfinished_req=bind_req(Tree.cache_unfinished_req)
    Tree.insert_req=bind_req(Tree.insert_req)

    @functools.wraps(old_insert)
    def insert(tree,params,*args,**kwargs):
        result=old_insert(tree,params,*args,**kwargs);rid=getattr(_LOCAL,'rid',None)
        if rid:
            _safe('rev17_req_insert',lambda:{'rid':str(rid),'input_key_tokens':len(params.key),
                'insert_prefix_len':result.prefix_len,'total_len':result.total_len,
                'logical_page_key_digests':logical_hashes(params.key,tree.page_size),
                'last_device':_node(tree.tree_core,result.last_device_node),
                'rotation_tail_declined':bool(result.rotation_tail_declined)})
        return result
    Tree.insert=insert

    @functools.wraps(old_match)
    def match(tree,params,*args,**kwargs):
        result=old_match(tree,params,*args,**kwargs);req=getattr(params,'req',None)
        if req is not None and getattr(req,'rid',None):
            _safe('rev17_req_match',lambda:{'rid':str(req.rid),'attempt_id':getattr(getattr(req,'cache_request_handle',None),'attempt_id',None),
                'key_tokens':len(params.key),'device_tokens':len(result.device_indices),
                'logical_page_key_digests':logical_hashes(params.key,tree.page_size),
                'full_kv_hit_length':result.full_kv_hit_length,'host_hit_length':result.host_hit_length,
                'mamba_host_hit_length':result.mamba_host_hit_length,
                'last_device':_node(tree.tree_core,result.last_device_node),
                'last_host':_node(tree.tree_core,result.last_host_node),'best_match':_node(tree.tree_core,result.best_match_node)})
        return result
    Tree.match_prefix=match

    for name in ('_evict_device_leaf','_demote'):
        original=getattr(Tree,name)
        def make_victim(fn,method):
            @functools.wraps(fn)
            def wrapped(tree,node_id,*args,**kwargs):
                try:before=_node(tree.tree_core,node_id)
                except Exception as exc:before={'node':str(node_id),'known':False,'error':type(exc).__name__}
                result=fn(tree,node_id,*args,**kwargs)
                _safe('rev17_device_victim',lambda:{'method':method,'before':before,'after':_node(tree.tree_core,node_id)})
                return result
            return wrapped
        setattr(Tree,name,make_victim(original,name))
    old_next=Tree._evict_device_next_node
    @functools.wraps(old_next)
    def next_victim(tree,component_type,tracker,*args,**kwargs):
        result=old_next(tree,component_type,tracker,*args,**kwargs)
        if result[0] is not None:
            _safe('rev17_device_victim_next',lambda:{'component':str(component_type),'made_progress':bool(result[1]),
                                                     'after':_node(tree.tree_core,result[0])})
        return result
    Tree._evict_device_next_node=next_victim

    old_write=Controller.write_storage
    @functools.wraps(old_write)
    def write(controller,host_indices,token_ids,hash_value=None,prefix_keys=None,*args,**kwargs):
        result=old_write(controller,host_indices,token_ids,hash_value,prefix_keys,*args,**kwargs)
        extra=kwargs.get('extra_pools',args[0] if args else None)
        _safe('rev17_storage_submit',lambda:{'operation_id':result,'token_count':len(token_ids),
                'kv_key_digests':_keys(hash_value),'prefix_key_digests':_keys(prefix_keys),'sidecars':_transfers(extra)})
        return result
    Controller.write_storage=write

    for method in ('_storage_hit_query','_page_transfer','_page_backup'):
        original=getattr(Controller,method)
        def make_operation(fn,name):
            @functools.wraps(fn)
            def wrapped(controller,operation,*args,**kwargs):
                prior=getattr(_LOCAL,'storage_op',None);_LOCAL.storage_op=_op(operation)
                try:
                    result=fn(controller,operation,*args,**kwargs)
                    _safe('rev17_storage_'+name.lstrip('_'),lambda:{**_op(operation),
                        'all_hash_digests':_keys(getattr(operation,'all_hash_values',None)),
                        'kv_key_digests':_keys(getattr(operation,'hash_value',None)),
                        'completed_tokens':getattr(operation,'completed_tokens',None),
                        'query_hit_tokens':result[1] if name=='_storage_hit_query' and isinstance(result,tuple) else None,
                        'sidecars':_transfers(getattr(operation,'pool_transfers',None))})
                    return result
                finally:_LOCAL.storage_op=prior
            return wrapped
        setattr(Controller,method,make_operation(original,method))

    old_xfer=HiCacheNixl._batch_xfer
    @functools.wraps(old_xfer)
    def xfer(storage,keys,key_strs,host_buffers,direction,*args,**kwargs):
        result=old_xfer(storage,keys,key_strs,host_buffers,direction,*args,**kwargs)
        _safe('rev17_physical_io',lambda:{**(getattr(_LOCAL,'storage_op',None) or {}),
              'direction':direction,'logical_key_digests':_keys(keys),
              'physical_keys':[_physical(k) for k in key_strs],
              'buffer_bytes':[int(size) for _,size in host_buffers],
              'result_count':len(result),'all_succeeded':all(result),'success_flags':[bool(x) for x in result]})
        return result
    HiCacheNixl._batch_xfer=xfer
    _emit('rev17_metrics_installed',version=1,mode=os.environ.get('REV15_MODE'),hook_count=len(hooks))
    _INSTALLED=True
