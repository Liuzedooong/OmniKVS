"""Experimental TP1 CG capture/seal lifecycle adapter; no implicit install.

Only use with a backend whose merged final ACK exposes capture_future and does
not complete its final ACK until every host frame is sealed. See install().
The global consumer gates deliberately favor correctness over concurrency.
"""
from dataclasses import dataclass, field
import os
import time


@dataclass
class CaptureState:
    finish_event: object
    host_pins: dict = field(default_factory=dict)
    node: object = None
    sequence: object = None
    eviction_observed: bool = False
    eviction_inspect_failed: bool = False


class Coordinator:
    """Mutated only by the scheduler thread; workers never touch cache state."""
    def __init__(self, tree, emit=lambda **kw: None):
        self.tree=tree
        self.emit=emit
        self.early={}
        self.blocked={}
        self.io_deferred=False
        self.coverage_rejected=set()

    @staticmethod
    def _seal_activity(finish):
        probe=getattr(finish,'seal_activity_snapshot',None)
        if not callable(probe):return None
        try:
            result=probe()
            return result if isinstance(result,dict) else None
        except Exception:
            return None  # absence of evidence is never counted as overlap

    def _pin_nodes(self, ids):
        pins={}
        try:
            for node in dict.fromkeys(ids):
                pin=self.tree.inc_host_lock_ref(node).to_dec_params()
                if getattr(pin,'node_id',None)!=node:
                    raise RuntimeError('Rev13 host receipt anchor mismatch')
                pins[node]=pin
        except BaseException:
            for node,pin in reversed(list(pins.items())):
                self.tree.dec_host_lock_ref(node,pin)
            raise
        return pins

    def _verify_coverage(self, entries, details):
        """Prove captured pool slots belong to the exact nodes we will pin.

        Full KV uses token indices; Mamba temporal and conv use the same host
        slot. The storage backup spec is read-only metadata; unknown shapes,
        missing hashes/specs or unsupported sidecars conservatively decline.
        """
        dest=details.get('destination_indices')
        if not isinstance(dest,dict) or set(dest)!={'kv','mamba'}:
            return False,'missing_destination_indices'
        if any(not isinstance(dest[k],list) or any(type(x) is not int or x<0 for x in dest[k]) for k in ('kv','mamba')):
            return False,'invalid_destination_indices'
        if not dest['kv'] and not dest['mamba']:
            return False,'empty_destination_indices'
        covered={'kv':set(),'mamba':set()}
        def indices(tensor):
            if tensor is None or getattr(tensor,'is_cuda',True) or getattr(tensor,'ndim',None)!=1:
                raise ValueError('invalid host indices')
            xs=tensor.tolist()
            if any(type(x) is not int or x<0 for x in xs):raise ValueError('invalid host slot')
            return xs
        try:
            nodes={n for _,item in entries for n in (list(item.publish_node_ids)+[item.node_id])}
            for node in nodes:
                spec=self.tree.tree_core.build_storage_backup_spec(node,False)
                if spec is None:return False,'missing_native_host_spec'
                covered['kv'].update(indices(spec.host_value))
                for transfers in spec.comp_xfers.values():
                    for transfer in transfers:
                        kind=getattr(transfer.name,'value',transfer.name)
                        if kind!='mamba':return False,'unsupported_aux_pool'
                        covered['mamba'].update(indices(transfer.host_indices))
        except Exception:
            return False,'unreadable_native_host_spec'
        if any(not set(dest[k])<=covered[k] for k in ('kv','mamba')):
            return False,'destination_not_owned_by_pinned_nodes'
        return True,None

    def poll(self):
        cc=self.tree.cache_controller
        for ack_id,live in tuple(self.early.items()):
            future=getattr(live.finish_event,'ticket',None)
            if future is None or future.done() or live.eviction_observed or live.eviction_inspect_failed:continue
            try:evicted=self.tree.tree_core.is_full_device_evicted(live.node)
            except Exception as exc:
                live.eviction_inspect_failed=True
                self.emit(event='rev13_pending_eviction_inspection_failed',ack_id=ack_id,
                          sequence=live.sequence,error=type(exc).__name__)
            else:
                if evicted:
                    live.eviction_observed=True
                    self.emit(event='rev13_pending_device_evicted',ack_id=ack_id,node=live.node,
                              sequence=live.sequence,final_seal_done=future.done())
        restore=getattr(getattr(cc,'l2_transfer_engine',None),'rev9_restore',None)
        busy=bool(getattr(self.tree,'ongoing_prefetch',None) or getattr(self.tree,'ongoing_backup',None) or
                  getattr(self.tree,'ongoing_load_back',None) or getattr(cc,'load_queue',None) or getattr(cc,'ack_load_queue',None) or
                  (restore and (restore.pending or restore.active or restore.inflight)))
        if busy:
            if not self.io_deferred:self.emit(event='rev13_capture_release_deferred',reason='preexisting_storage_or_loadback')
            self.io_deferred=True
            return
        if self.io_deferred:self.emit(event='rev13_capture_release_deferred_end')
        self.io_deferred=False
        for ack in tuple(cc.ack_write_queue):
            finish=ack.finish_event
            captured=getattr(finish,'capture_future',None)
            if captured is None or not captured.done():
                continue
            # A failed capture is a failed backup, never a reason to unpin.
            details=captured.result()
            if not isinstance(details,dict) or type(details.get('sequence')) is not int:
                raise RuntimeError('Rev13 capture_future lacks ticket sequence')
            final_future=getattr(finish,'ticket',None)
            if final_future is None or not callable(getattr(final_future,'done',None)):
                raise RuntimeError('Rev13 final ACK lacks inspectable seal future')
            if finish.query():
                continue  # native final ACK already ready; no early handoff needed
            ids=list(ack.node_ids)
            if not ids or len(set(ids)) != len(ids):
                raise RuntimeError('Rev13 malformed merged ACK ids')
            if all(i in self.early for i in ids):
                continue
            if any(i in self.early for i in ids):
                # A previous pass can stop when the final seal completes.
                if finish.query():continue
                raise RuntimeError('Rev13 partially transitioned merged ACK')
            entries=[]; all_nodes=[]
            for ack_id in ids:
                item=self.tree.ongoing_write_through.get(ack_id)
                if item is None or item.lock_params is None:
                    raise RuntimeError('Rev13 missing pending device receipt')
                if getattr(item.lock_params,'node_id',None)!=item.node_id:
                    raise RuntimeError('Rev13 device receipt anchor mismatch')
                entries.append((ack_id,item))
                all_nodes.extend(item.publish_node_ids)
                all_nodes.append(item.node_id)
            coverage_started=time.perf_counter()
            valid,reason=self._verify_coverage(entries,details)
            coverage_ms=(time.perf_counter()-coverage_started)*1000
            if not valid:
                if id(finish) not in self.coverage_rejected:
                    self.coverage_rejected.add(id(finish))
                    self.emit(event='rev13_capture_coverage_rejected',sequence=details['sequence'],reason=reason,coverage_ms=coverage_ms)
                continue
            self.emit(event='rev13_capture_coverage_verified',sequence=details['sequence'],
                      merged_ack_ids=ids,coverage_ms=coverage_ms,kv_indices=len(set(details['destination_indices']['kv'])),
                      mamba_indices=len(set(details['destination_indices']['mamba'])))
            # Acquire all host receipts before dropping any device receipt.
            prepared={}
            try:
                for ack_id,item in entries:
                    relevant=set(item.publish_node_ids)|{item.node_id}
                    prepared[ack_id]=self._pin_nodes(sorted(relevant))
            except BaseException:
                for pins in prepared.values():
                    for node,pin in pins.items():self.tree.dec_host_lock_ref(node,pin)
                raise
            # Recheck after metadata inspection and pins: seal may have completed
            # or failed in that interval. Untouched native receipts stay intact.
            for index,(ack_id,item) in enumerate(entries):
                try:
                    sealed=finish.query()  # raises on failed seal
                except BaseException:
                    for remaining,_ in entries[index:]:
                        for node,pin in prepared[remaining].items():self.tree.dec_host_lock_ref(node,pin)
                    raise
                if sealed:
                    for remaining,_ in entries[index:]:
                        for node,pin in prepared[remaining].items():self.tree.dec_host_lock_ref(node,pin)
                    self.emit(event='rev13_release_skipped_seal_finished',sequence=details['sequence'],
                              remaining_acks=ids[index:])
                    break
                # Gate and receipt removal happen on the scheduler thread.
                self.early[ack_id]=CaptureState(finish,prepared[ack_id],item.node_id,details['sequence'])
                self.tree.ongoing_write_through[ack_id]=item._replace(lock_params=None)
                before_activity=self._seal_activity(finish)
                before_done=final_future.done();before_ns=time.monotonic_ns()
                self.tree.dec_lock_ref(item.node_id,item.lock_params)
                after_ns=time.monotonic_ns();after_done=final_future.done()
                after_activity=self._seal_activity(finish)
                write_start=getattr(getattr(cc,'l2_transfer_engine',None),'rev9_write_pins',{}).get(ack_id)
                source_pin_ms=(time.perf_counter()-write_start)*1000 if write_start is not None else None
                overlap=bool(before_activity and after_activity and
                    before_activity.get('sequence')==after_activity.get('sequence')==details['sequence'] and
                    before_activity.get('active_kind')==after_activity.get('active_kind')=='encode_many' and
                    before_activity.get('active_job_id') is not None and
                    before_activity.get('active_job_id')==after_activity.get('active_job_id'))
                self.emit(event='rev13_device_receipt_released_after_capture',ack_id=ack_id,
                          node=item.node_id,sequence=details['sequence'],merged_nodes=len(ids),merged_ack_ids=ids,
                          source_pin_elapsed_ms=source_pin_ms,
                          host_pin_count=len(self.early[ack_id].host_pins),
                          release_begin_monotonic_ns=before_ns,release_end_monotonic_ns=after_ns,
                          final_seal_done_before_release=before_done,final_seal_done_after_release=after_done,
                          observed_release_before_final_seal=(not after_done),
                          seal_activity_before=before_activity,seal_activity_after=after_activity,
                          observed_cpu_encoding_overlap=overlap)

    def on_split(self, ack_id):
        state=self.early.get(ack_id)
        if state is None:return
        item=self.tree.ongoing_write_through.get(ack_id)
        if item is None:raise RuntimeError('Rev13 split lost pending ACK')
        missing=[n for n in item.publish_node_ids if n not in state.host_pins]
        state.host_pins.update(self._pin_nodes(missing))
        self.emit(event='rev13_pending_split_pinned',ack_id=ack_id,new_host_pins=len(missing))

    def before_final(self, ack_id):
        state=self.early.get(ack_id)
        if state is not None and not state.finish_event.query():
            raise RuntimeError('Rev13 attempted final ACK before seal completion')

    def after_final(self, ack_id):
        state=self.early.get(ack_id)
        if state is None:return
        for node,pin in state.host_pins.items():
            self.tree.dec_host_lock_ref(node,pin)
        del self.early[ack_id]
        self.emit(event='rev13_host_receipts_released_after_final_ack',ack_id=ack_id,
                  host_pin_count=len(state.host_pins))

    def wait_for_seals(self,operation):
        """Conservative synchronous fence for SSD reads/publication."""
        start=time.monotonic(); waits=0;seen=set()
        for state in tuple(self.early.values()):
            finish=state.finish_event
            if id(finish) in seen:continue
            seen.add(id(finish))
            if not finish.query():
                waits+=1;finish.synchronize() # propagates failed seal; never issues ACK
        if waits:
            self.emit(event='rev13_ssd_seal_wait',operation=operation,tickets=waits,
                      wait_ms=(time.monotonic()-start)*1000)

    def gate(self, request, operation):
        if self.early:
            key=getattr(request,'rid',None) if request is not None else None
            self.blocked.setdefault(key,time.monotonic())
            self.emit(event='rev13_restore_gate_blocked',rid=key,operation=operation,
                      pending_acks=len(self.early))
            return True
        key=getattr(request,'rid',None) if request is not None else None
        since=self.blocked.pop(key,None)
        if since is not None:
            self.emit(event='rev13_restore_gate_reopened',rid=key,operation=operation,
                      elapsed_ms=(time.monotonic()-since)*1000)
        return False

    def abort(self,handle):
        key=getattr(handle,'rid',None)
        since=self.blocked.pop(key,None)
        if since is not None:
            self.emit(event='rev13_restore_gate_cancelled',rid=key,
                      elapsed_ms=(time.monotonic()-since)*1000)


def install():
    """Opt-in after frozen Rev9 and Rev13 capture pipeline installation.

    REV13_CG_RELEASE=1 enables the adapter; caller must install the same raw
    capture/seal pipeline in both release-off and release-on comparison arms.
    An ACK without capture_future is never early released. Unsupported cache
    configurations fail closed at first scheduler poll.
    """
    if os.environ.get('REV13_CG_RELEASE')!='1':
        raise RuntimeError('explicit REV13_CG_RELEASE=1 required')
    if os.environ.get('REV9_CODEC')!='CG':
        raise RuntimeError('Rev13 device release supports CG only')
    import torch
    from rev3_host_compressed_pool import trace
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.runtime_context import get_disagg
    from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore
    C=UnifiedRadixCache
    if getattr(C,'_rev13_cg_release_installed',False):raise RuntimeError('Rev13 already installed')
    old_check=C.check_hicache_events;old_final=C._finish_write_through_ack
    old_split=C._replace_pending_write_through_node;old_init=C.init_load_back;old_load=C.load_back
    old_reset=C.reset;old_abort=C.release_aborted_request
    old_ssd={name:getattr(C,name) for name in ('prefetch_from_storage','write_backup_storage','check_prefetch_progress','_handle_prefetch_result')}

    def state(tree):
        obj=getattr(tree,'_rev13_cg_release',None)
        if obj is not None:return obj
        if (get_disagg().disaggregation_mode!='null' or getattr(tree,'tp_world_size',None)!=1 or getattr(tree,'pp_size',None)!=1 or
            tree.buffer_pipeline is not None or tree.linker is not None or
            not isinstance(tree.tree_core,RustUnifiedTreeCore) or tree.cache_controller.write_policy!='write_through'):
            raise RuntimeError('Rev13 requires non-disaggregated TP1/PP1 Rust cache-mode write_through without linker')
        for group in (getattr(tree,'attn_cp_group',None),getattr(tree,'attn_tp_group',None)):
            if group is not None and torch.distributed.get_world_size(group=group)!=1:
                raise RuntimeError('Rev13 requires single-rank attention groups')
        obj=Coordinator(tree,trace);tree._rev13_cg_release=obj
        trace(event='rev13_cg_release_runtime_enabled',mode='CG',tp_size=1)
        return obj

    def check(tree):
        state(tree).poll()
        return old_check(tree)

    def finish(tree,ack_id):
        obj=state(tree);obj.before_final(ack_id)
        result=old_final(tree,ack_id)
        obj.after_final(ack_id)
        return result

    def split(tree,ack_id,old_node_id,new_node_ids):
        result=old_split(tree,ack_id,old_node_id,new_node_ids)
        state(tree).on_split(ack_id)
        return result

    def init_load(tree,params):
        if state(tree).gate(getattr(params,'req',None),'init_load_back'):return None
        return old_init(tree,params)

    def load(tree,node_id,mem_quota=None,req=None):
        if state(tree).gate(req,'load_back'):return False
        return old_load(tree,node_id,mem_quota,req=req)

    def ssd_wrapper(name):
        def guarded(tree,*args,**kwargs):
            state(tree).wait_for_seals(name)
            return old_ssd[name](tree,*args,**kwargs)
        return guarded

    def prefetch(tree,request,*args,**kwargs):
        obj=state(tree)
        if obj.early and tree.enable_storage:
            storage_end=kwargs.get('storage_hit_end',args[7] if len(args)>7 else None)
            retries=getattr(tree,'storage_prefetch_retries',None)
            if retries is not None:retries.poll_miss(request.rid,storage_end)
            trace(event='rev13_storage_prefetch_skipped',rid=getattr(request,'rid',None),
                  reason='unsealed_host_pending',pending_acks=len(obj.early),retry_registered=retries is not None)
            return None
        return old_ssd['prefetch_from_storage'](tree,request,*args,**kwargs)

    def prefetch_progress(tree,request):
        obj=state(tree)
        if obj.early and request in tree.ongoing_prefetch:
            trace(event='rev13_prefetch_progress_deferred',rid=getattr(request,'rid',None),
                  reason='unsealed_host_pending',pending_acks=len(obj.early))
            return False
        return old_ssd['check_prefetch_progress'](tree,request)

    def reset(tree):
        obj=getattr(tree,'_rev13_cg_release',None)
        if obj and obj.early:raise RuntimeError('Rev13 reset requires all final backup ACKs')
        return old_reset(tree)

    def abort(tree,handle):
        obj=getattr(tree,'_rev13_cg_release',None)
        if obj:obj.abort(handle)
        return old_abort(tree,handle)

    C.check_hicache_events=check;C._finish_write_through_ack=finish
    C._replace_pending_write_through_node=split;C.init_load_back=init_load;C.load_back=load
    C.reset=reset;C.release_aborted_request=abort
    for name in ('write_backup_storage','_handle_prefetch_result'):setattr(C,name,ssd_wrapper(name))
    C.prefetch_from_storage=prefetch;C.check_prefetch_progress=prefetch_progress
    C._rev13_cg_release_installed=True
    trace(event='rev13_cg_release_installed',mode='CG',api='capture_future/final_ack',
          safety='global_restore_gate_skip_new_prefetch_and_seal_barrier_for_ssd_write_or_existing_prefetch')


if __name__ == '__main__':
    # CPU-only safety checks of receipt state transitions. They do not prove
    # native Rust eviction, scheduler integration, DMA or CUDA correctness.
    import concurrent.futures
    from collections import namedtuple
    from types import SimpleNamespace
    from unittest.mock import patch
    import sys
    import unittest

    Entry=namedtuple('Entry','node_id lock_params publish_node_ids')

    class _AckEvent:
        def __init__(self):
            self.capture_future=concurrent.futures.Future()
            self.ticket=concurrent.futures.Future()
        def query(self):
            if not self.ticket.done():return False
            self.ticket.result();return True
        def synchronize(self):return self.ticket.result()

    class _Tensor:
        is_cuda=False;ndim=1
        def __init__(self,x):self.x=x
        def tolist(self):return self.x

    class _Tree:
        def __init__(self):
            self.device={1:1,2:1};self.host={};self.events=[]
            self.tree_core=SimpleNamespace(build_storage_backup_spec=lambda node,flag:SimpleNamespace(host_value=_Tensor([node]),comp_xfers={}),is_full_device_evicted=lambda node:False)
            self.ongoing_write_through={i:Entry(i,SimpleNamespace(node_id=i),[i]) for i in (1,2)}
            self.ongoing_prefetch={};self.ongoing_backup={};self.ongoing_load_back={}
            self.cache_controller=SimpleNamespace(ack_write_queue=[],load_queue=[],l2_transfer_engine=SimpleNamespace())
        def inc_host_lock_ref(self,node):
            self.host[node]=self.host.get(node,0)+1
            return SimpleNamespace(to_dec_params=lambda:SimpleNamespace(node_id=node))
        def dec_host_lock_ref(self,node,receipt):
            assert receipt.node_id==node and self.host[node]>0
            self.host[node]-=1
        def dec_lock_ref(self,node,receipt):
            assert receipt.node_id==node and all(self.host.get(i,0)>0 for i in (1,2))
            assert self.device[node]>0
            self.device[node]-=1

    class Rev13Safety(unittest.TestCase):
        def setUp(self):
            self.tree=_Tree();self.ev=_AckEvent();self.log=[]
            self.ack=SimpleNamespace(finish_event=self.ev,node_ids=[1,2])
            self.tree.cache_controller.ack_write_queue=[self.ack]
            self.c=Coordinator(self.tree,lambda **e:self.log.append(e))
        def captured(self):self.ev.capture_future.set_result({'sequence':4,'destination_indices':{'kv':[1,2],'mamba':[]}})
        def test_merged_capture_owns_both_before_release(self):
            self.c.poll();self.assertEqual(self.tree.device,{1:1,2:1})
            self.captured();self.c.poll();self.assertEqual(self.tree.device,{1:0,2:0})
            self.assertEqual(self.tree.host,{1:1,2:1});self.assertEqual(set(self.c.early),{1,2})
            self.assertTrue(all(e.lock_params is None for e in self.tree.ongoing_write_through.values()))
            self.c.poll();self.assertEqual(self.tree.device,{1:0,2:0})
            events=[x for x in self.log if x['event']=='rev13_device_receipt_released_after_capture']
            self.assertEqual(len(events),2);self.assertTrue(all(e['observed_release_before_final_seal'] for e in events))
        def test_install_routes_guards_without_blocking_unrelated_progress(self):
            log=[]
            class Rust:pass
            class Cache:
                def check_hicache_events(self):return 'checked'
                def _finish_write_through_ack(self,ack_id):return 'finished'
                def _replace_pending_write_through_node(self,*args):return 'split'
                def init_load_back(self,params):return 'load'
                def load_back(self,node_id,mem_quota=None,req=None):return 'load'
                def reset(self):return 'reset'
                def release_aborted_request(self,handle):return 'abort'
                def prefetch_from_storage(self,request,*args,**kwargs):return 'prefetch'
                def check_prefetch_progress(self,request):return True
                def _handle_prefetch_result(self,operation):return 'inserted'
                def write_backup_storage(self,node):return 'wrote'
            retry=[]
            tree=Cache();tree.tp_world_size=1;tree.pp_size=1;tree.buffer_pipeline=None;tree.linker=None
            tree.tree_core=Rust();tree.ongoing_prefetch={};tree.ongoing_backup={};tree.ongoing_load_back={}
            tree.attn_cp_group=None;tree.attn_tp_group=None;tree.ongoing_write_through={};tree.enable_storage=True
            tree.cache_controller=SimpleNamespace(write_policy='write_through',ack_write_queue=[],load_queue=[],ack_load_queue=[],l2_transfer_engine=SimpleNamespace())
            tree.storage_prefetch_retries=SimpleNamespace(poll_miss=lambda rid,end:retry.append((rid,end)))
            modules={'torch':SimpleNamespace(distributed=SimpleNamespace(get_world_size=lambda **kw:1)),
                'rev3_host_compressed_pool':SimpleNamespace(trace=lambda **e:log.append(e)),
                'sglang.srt.mem_cache.unified_radix_cache':SimpleNamespace(UnifiedRadixCache=Cache),
                'sglang.srt.mem_cache.rust_tree_core.adapter':SimpleNamespace(RustUnifiedTreeCore=Rust),
                'sglang.srt.runtime_context':SimpleNamespace(get_disagg=lambda:SimpleNamespace(disaggregation_mode='null'))}
            with patch.dict(sys.modules,modules),patch.dict(os.environ,{'REV13_CG_RELEASE':'1','REV9_CODEC':'CG'}):
                install();self.assertEqual(tree.check_hicache_events(),'checked')
                obj=tree._rev13_cg_release;finish=_AckEvent();obj.early[3]=CaptureState(finish,{})
                req=SimpleNamespace(rid='r');self.assertIsNone(tree.init_load_back(SimpleNamespace(req=req)))
                self.assertFalse(tree.load_back(3,req=req))
                self.assertTrue(tree.check_prefetch_progress('not-active'))
                self.assertIsNone(tree.prefetch_from_storage(req,1,[1,2],storage_hit_end=8))
                self.assertEqual(retry,[('r',8)])
                with self.assertRaisesRegex(RuntimeError,'final backup ACKs'):tree.reset()
                finish.ticket.set_result(None)
                self.assertEqual(tree.write_backup_storage(1),'wrote')
                self.assertTrue(any(e['event']=='rev13_restore_gate_blocked' for e in log))
                self.assertTrue(any(e['event']=='rev13_storage_prefetch_skipped' for e in log))

        def test_cpu_overlap_requires_same_active_encode_job(self):
            self.captured()
            self.ev.seal_activity_snapshot=lambda:{'sequence':4,'active_job_id':9,'active_kind':'encode_many'}
            self.c.poll()
            releases=[e for e in self.log if e['event']=='rev13_device_receipt_released_after_capture']
            self.assertTrue(all(e['observed_cpu_encoding_overlap'] for e in releases))
        def test_ack_load_queue_defers(self):
            self.captured();self.tree.cache_controller.ack_load_queue=[object()]
            self.c.poll();self.assertEqual(self.tree.device,{1:1,2:1})
            self.tree.cache_controller.ack_load_queue.clear();self.c.poll()
            self.assertEqual(self.tree.device,{1:0,2:0})
        def test_failure_or_not_captured_never_releases(self):
            self.ev.capture_future.set_exception(ValueError('D2H'))
            with self.assertRaises(ValueError):self.c.poll()
            self.assertEqual(self.tree.device,{1:1,2:1});self.assertFalse(self.c.early)
        def test_host_pin_failure_rolls_back_before_device_release(self):
            original=self.tree.inc_host_lock_ref
            def fail(node):
                if node==2:raise RuntimeError('pin')
                return original(node)
            self.tree.inc_host_lock_ref=fail;self.captured()
            with self.assertRaises(RuntimeError):self.c.poll()
            self.assertEqual(self.tree.host[1],0);self.assertEqual(self.tree.device,{1:1,2:1})
            self.assertFalse(self.c.early)
        def test_split_host_pin_and_final_once(self):
            self.captured();self.c.poll()
            self.tree.ongoing_write_through[1]=self.tree.ongoing_write_through[1]._replace(publish_node_ids=[3,1])
            self.c.on_split(1);self.assertEqual(self.tree.host[3],1)
            with self.assertRaisesRegex(RuntimeError,'before seal'):self.c.before_final(1)
            self.ev.ticket.set_result(None)
            for n in (1,2):self.c.before_final(n);self.c.after_final(n)
            self.assertEqual(self.tree.host,{1:0,2:0,3:0});self.assertFalse(self.c.early)
            self.c.after_final(1);self.assertEqual(self.tree.host[1],0)
        def test_global_consumer_gate_and_cancel(self):
            self.captured();self.c.poll();req=SimpleNamespace(rid='x')
            self.assertTrue(self.c.gate(req,'init_load_back'))
            self.c.abort(req);self.assertFalse(self.c.blocked)
            self.ev.ticket.set_result(None)
            self.c.after_final(1);self.c.after_final(2)
            self.assertFalse(self.c.gate(req,'init_load_back'))
        def test_existing_ssd_or_loadback_defers_early_release(self):
            self.captured();self.tree.ongoing_prefetch={'x':1};self.c.poll()
            self.assertEqual(self.tree.device,{1:1,2:1})
            self.tree.ongoing_prefetch.clear();self.c.poll();self.assertEqual(self.tree.device,{1:0,2:0})
        def test_bad_final_or_missing_receipt_never_fakes_ack(self):
            self.captured();self.c.poll();self.ev.ticket.set_exception(ValueError('CRC'))
            with self.assertRaises(ValueError):self.c.before_final(1)
            self.assertEqual(self.tree.host,{1:1,2:1});self.assertEqual(set(self.c.early),{1,2})
        def test_seal_completes_during_pin_no_early_release(self):
            self.captured();original=self.tree.inc_host_lock_ref
            def pin(node):
                result=original(node)
                if node==2:self.ev.ticket.set_result(None)
                return result
            self.tree.inc_host_lock_ref=pin;self.c.poll()
            self.assertEqual(self.tree.device,{1:1,2:1});self.assertEqual(self.tree.host,{1:0,2:0})
            self.assertFalse(self.c.early);self.assertTrue(all(e.lock_params is not None for e in self.tree.ongoing_write_through.values()))
        def test_seal_failure_during_pin_no_early_release(self):
            self.captured();original=self.tree.inc_host_lock_ref
            def pin(node):
                result=original(node)
                if node==2:self.ev.ticket.set_exception(ValueError('seal'))
                return result
            self.tree.inc_host_lock_ref=pin
            with self.assertRaises(ValueError):self.c.poll()
            self.assertEqual(self.tree.device,{1:1,2:1});self.assertEqual(self.tree.host,{1:0,2:0})
            self.assertFalse(self.c.early)
        def test_seal_completes_between_receipts_preserves_remaining(self):
            self.captured();original=self.tree.dec_lock_ref
            def release(node,receipt):
                original(node,receipt)
                if node==1:self.ev.ticket.set_result(None)
            self.tree.dec_lock_ref=release;self.c.poll()
            self.assertEqual(self.tree.device,{1:0,2:1});self.assertEqual(set(self.c.early),{1})
            self.assertIsNone(self.tree.ongoing_write_through[1].lock_params)
            self.assertIsNotNone(self.tree.ongoing_write_through[2].lock_params)
            self.assertEqual(self.tree.host,{1:1,2:0})
        def test_incomplete_coverage_must_not_release(self):
            self.ev.capture_future.set_result({'sequence':4,'destination_indices':{'kv':[1,2,3],'mamba':[]}})
            self.c.poll();self.assertEqual(self.tree.device,{1:1,2:1});self.assertFalse(self.c.early)
            self.assertTrue(any(x.get('reason')=='destination_not_owned_by_pinned_nodes' for x in self.log))
        def test_missing_capture_interface_never_early_releases(self):
            self.tree.cache_controller.ack_write_queue=[SimpleNamespace(finish_event=object(),node_ids=[1])]
            self.c.poll();self.assertEqual(self.tree.device,{1:1,2:1})

    unittest.main()
