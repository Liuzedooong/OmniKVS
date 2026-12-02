"""QA-only post-reset observation; does not change reset/clear outcome."""
import functools
import json
import os
import sys
import time


def _emit(path, row):
    data=(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n').encode()
    fd=os.open(path,os.O_WRONLY|os.O_APPEND|os.O_CREAT,0o644)
    try:
        offset=0
        while offset<len(data):
            n=os.write(fd,data[offset:])
            if n<=0:raise OSError('short reset trace write')
            offset+=n
    finally:os.close(fd)


def _safe_emit(path,row):
    try:_emit(path,row)
    except Exception as exc:
        # Missing/partial evidence makes the QA audit fail closed, but an
        # observer must never turn a successful native reset into failure.
        try:print('QA reset observation write failed: '+repr(exc),file=sys.stderr,flush=True)
        except Exception:pass



def _snapshot(tree):
    core=tree.tree_core
    sizes=tree.total_size();root_handle=core.root_node_handle(None)
    group=tree.cache_controller.mem_pool_host
    pools=[]
    for entry in group.entries:
        pool=entry.host_pool
        pools.append({'name':str(getattr(entry.name,'value',entry.name)),
                      'available':int(pool.available_size()),'capacity':int(pool.logical_size)})
    maps=('ongoing_write_through','ongoing_load_back','ongoing_prefetch','ongoing_backup',
          'prefetch_loaded_tokens_by_reqid','prefetch_loaded_storage_start_by_reqid',
          '_storage_prefetch_hit_remaining_by_reqid')
    pending={k:len(getattr(tree,k)) for k in maps}
    cache_entries=len(tree.storage_existence_cache)
    # This scheduler process's currently open FILE descriptors only; a
    # clean result does not prove absence of hidden native-plugin state.
    handles=[]
    for fd in os.listdir('/proc/self/fd'):
        try:target=os.readlink('/proc/self/fd/'+fd)
        except FileNotFoundError:continue
        if target.startswith('/ssd/cache/'):handles.append(target)
    return {'tree_total_size':[int(x) for x in sizes], 'tree_root_handle':str(root_handle),
            'host_pools':pools, 'pending':pending,'storage_existence_entries':cache_entries,
            'open_cache_files':handles,
            'scope':'scheduler-visible tree/host/FILE descriptors; NIXL plugin internals not enumerable'}


def install(scheduler_cls=None, tree_cls=None):
    if scheduler_cls is None:
        from sglang.srt.managers.scheduler import Scheduler as scheduler_cls
    if tree_cls is None:
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as tree_cls
    path=os.environ['OSDI_QA_RESET_TRACE']
    if getattr(scheduler_cls,'_osdi_qa_reset_installed',False):return
    old_flush=scheduler_cls.flush_cache;old_clear=tree_cls.clear_storage_backend
    @functools.wraps(old_flush)
    def flush(self,*args,**kwargs):
        try: before=str(self.tree_cache.tree_core.root_node_handle(None))
        except Exception: before=None
        result=old_flush(self,*args,**kwargs)
        row={'event':'qa_flush_observed','wall_ns':time.time_ns(),'pid':os.getpid(),'result':result}
        try:
            row['snapshot']=_snapshot(self.tree_cache)
            row['root_handle_before']=before
            row['root_handle_changed']=before is not None and before!=row['snapshot']['tree_root_handle']
        except Exception as exc:row['observation_error']=repr(exc)
        _safe_emit(path,row)
        return result
    @functools.wraps(old_clear)
    def clear(self,*args,**kwargs):
        result=old_clear(self,*args,**kwargs)
        row={'event':'qa_storage_clear_observed','wall_ns':time.time_ns(),'pid':os.getpid(),'result':result}
        try:row['snapshot']=_snapshot(self)
        except Exception as exc:row['observation_error']=repr(exc)
        _safe_emit(path,row)
        return result
    scheduler_cls.flush_cache=flush;tree_cls.clear_storage_backend=clear
    scheduler_cls._osdi_qa_reset_installed=True
