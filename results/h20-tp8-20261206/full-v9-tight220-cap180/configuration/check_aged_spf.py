"""Actual Full-v9 queue mutation, TP8 native loop and edge CPU contracts."""
import ast
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from enum import Enum,auto
from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import sys
import threading
import time
import types


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m


def functions(text,names,scope,filename,methods=False):
    tree=ast.parse(text);nodes=[n for n in (ast.walk(tree) if methods else tree.body) if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes}==set(names)
    body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),*nodes]
    exec(compile(ast.fix_missing_locations(ast.Module(body=body,type_ignores=[])),filename,'exec'),scope)


def run(source):
    S=Path(source);L=S/'runtime/arms/full/overlay/worker/launch-sources';checks=[]
    def check(name,condition):assert condition,name;checks.append('Full-v9: '+name)
    sys.path[:0]=[str(S),str(S/'backend-study/fa3-flashinfer'),str(L)]
    reference=load('_v9_reference_cpu',S/'backend-study/fa3-flashinfer/patch_worker.py')
    v2=load('full_v2_patches',S/'full_v2_patches.py');v9=load('_v9_patch_cpu',S/'full_v9_patches.py')
    path=S/'runtime/arms/full/overlay/env/sglang/lib/python3.12/site-packages/sglang/srt/managers/scheduler.py'
    inherited=v2.patch_scheduler(reference.patch_full_scheduler(path.read_text()));effective=v9.patch_scheduler(inherited)
    aged=load('full_v9_aged_spf',L/'full_v9_aged_spf.py')
    saved={}
    def module(name,**values):
        saved.setdefault(name,sys.modules.get(name));m=types.ModuleType(name);m.__dict__.update(values);sys.modules[name]=m;return m
    class Mode:NULL='null';PREFILL='prefill';DECODE='decode'
    scope=dict(DisaggregationMode=Mode)
    functions(effective,{'_add_request_to_queue'},scope,str(path),methods=True)
    actual_enqueue=scope['_add_request_to_queue']
    Handle=namedtuple('Handle','rid attempt_id')
    class Request(types.SimpleNamespace):
        __hash__=object.__hash__
        __eq__=object.__eq__
    def req(name,size=90000,left=256):
        r=Request(rid=name,cache_request_handle=Handle(name,0),origin_input_ids=range(size),
            full_untruncated_fill_ids=range(size),output_ids=[],prefix_indices=[],host_hit_length=0,
            sampling_params=types.SimpleNamespace(max_new_tokens=left,ignore_eos=True),
            kv=types.SimpleNamespace(holds_mamba=False),token_indices_to_pool=None,beam_group=None,session=None,
            time_stats=types.SimpleNamespace(set_wait_queue_entry_time=lambda:None),retracted_stain=False,
            finished=lambda:False,_osdi_ceiling_growth_bill={})
        r.init_next_round_input=lambda tree:None
        return r
    def scheduler(timing=None):
        if timing is None:
            def native_enqueue(s,r,retracted=False):r._osdi_timing_state=dict(issued=False,noop_epochs=None)
            timing=types.SimpleNamespace(enqueue=native_enqueue)
        return types.SimpleNamespace(waiting_queue=[],disaggregation_mode=Mode.NULL,processed_tokens_counter=0,
            _set_or_validate_priority=lambda r:True,_abort_on_queued_limit=lambda r:False,
            _release_aborted_request=lambda r:None,_osdi_prefetch_timing=timing)
    def append(s,r,retracted=False):actual_enqueue(s,r,retracted)
    prior_alpha=os.environ.get('OSDI_AGED_SPF_ALPHA');os.environ['OSDI_AGED_SPF_ALPHA']='2048'
    try:
        s=scheduler();a=req('generic-a',96000);b=req('generic-b',25000);append(s,a);append(s,b)
        check('actual first enqueue assigns replicated logical sequence and shorter prompt moves first',
            (a._osdi_enqueue_seq,b._osdi_enqueue_seq,s._osdi_enqueue_seq)==(1,2,2) and s.waiting_queue==[b,a])
        s=scheduler();a=req('tie-old',4096);b=req('tie-new',2048);append(s,a);append(s,b)
        check('equal effective lengths retain arrival-sequence tiebreak',s.waiting_queue==[a,b])
        s=scheduler();old=req('aged-old',96000);append(s,old)
        arrivals=[]
        for i in range(35):
            x=req('generic-arrival-'+str(i),25000);arrivals.append(x);append(s,x)
        check('35-arrival age overtakes latest25000 prompt but is not a universal queue-head guarantee',
            96000-2048*35==24320 and 0<s.waiting_queue.index(old)<s.waiting_queue.index(arrivals[-1]))
        s=scheduler();a=req('armed-a',90000);b=req('armed-b',85000);c=req('noop-c',80000)
        append(s,a);append(s,b);append(s,c)
        a._osdi_timing_state=dict(issued=True,noop_epochs=None)
        b._osdi_timing_state=dict(issued=True,noop_epochs=None)
        c._osdi_timing_state=dict(issued=True,noop_epochs=(0,0))
        pinned_before=[r for r in s.waiting_queue if r in [a,b]]
        short=req('small',1000);append(s,short)
        check('issued non-noop Tier0 stays pinned in existing relative order and no-op may move',
            s.waiting_queue[:2]==pinned_before and s.waiting_queue[2] is short)
        old_seq=c._osdi_enqueue_seq;s.waiting_queue.remove(c);aged.reorder(s);append(s,c,True)
        check('actual retraction preserves old sequence and joins stable Tier0',
            c._osdi_enqueue_seq==old_seq and s._osdi_enqueue_seq==4 and s.waiting_queue[:3]==[*pinned_before,c])
        os.environ['OSDI_AGED_SPF_ALPHA']='0';z=scheduler();za=req('zero-a',4096);zb=req('zero-b',2048);append(z,za);append(z,zb)
        check('alpha environment changes actual ordering rather than a logged label',z._osdi_aged_spf_stats['alpha']==0 and z.waiting_queue==[zb,za])
        os.environ['OSDI_AGED_SPF_ALPHA']='2048'
        replicas=[scheduler() for _ in range(8)]
        for rank,s in enumerate(replicas):
            for i,size in enumerate([96000,48000,25000,70000,12000]):append(s,req('generic-'+str(i),size))
            s.waiting_queue[1]._osdi_timing_state=dict(issued=True,noop_epochs=None)
            # Rank-local cache state is deliberately different and never read.
            s.tree_cache=types.SimpleNamespace(ongoing_prefetch=dict.fromkeys(range(rank)))
            append(s,req('next',11000))
        check('eight simulated ranks produce identical sequence with different local cache ownership',
            len({tuple(r._osdi_enqueue_seq for r in s.waiting_queue) for s in replicas})==1)
        def collective_calls(text):
            return [ast.dump(n.func) for n in ast.walk(ast.parse(text)) if isinstance(n,ast.Call) and
                    ((isinstance(n.func,ast.Name) and n.func.id in {'tp2_unanimous','tp2_uniform'}) or
                     (isinstance(n.func,ast.Attribute) and n.func.attr in {'unanimous','uniform','all_reduce','all_gather'}))]
        helper_tree=ast.parse((L/'full_v9_aged_spf.py').read_text())
        check('actual v9 patch introduces zero collective calls and helper has no RID/session or output sink',
            collective_calls(inherited)==collective_calls(effective) and not collective_calls((L/'full_v9_aged_spf.py').read_text())
            and not any(isinstance(n,ast.Attribute) and n.attr in {'rid','session','emit','write','info','debug'} for n in ast.walk(helper_tree))
            and not any(isinstance(n,ast.Name) and n.id in {'print','_trace','logger'} for n in ast.walk(helper_tree)))
        original_timing=S.with_name('source-h20-v12-full-v7')/'runtime/arms/full/overlay/worker/launch-sources/bench/prefetch_timing/prefetch_timing.py'
        timing_text=(L/'bench/prefetch_timing/prefetch_timing.py').read_text()
        # Original source sibling has a different remote naming convention.
        if not original_timing.exists():original_timing=S.with_name(S.name.replace('v14-full-v9','v12-full-v7'))/'runtime/arms/full/overlay/worker/launch-sources/bench/prefetch_timing/prefetch_timing.py'
        count=lambda text:sum(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in {'_trace','_write_trace'} for n in ast.walk(ast.parse(text)))
        check('summary adds no trace call and only augments existing low-frequency census',count(timing_text)==count(original_timing.read_text()) and 'aged_spf=_aged_spf_snapshot()' in timing_text)
        # The actual admission dequeue block runs reorder only when membership changes.
        method=next(n for n in ast.walk(ast.parse(effective)) if isinstance(n,ast.FunctionDef) and n.name=='_get_new_batch_prefill_raw')
        at=next(i for i,n in enumerate(method.body) if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='prior_waiting_count' for x in n.targets))
        wrapper=ast.parse('def actual_remove(self,can_run_set):\n pass\n').body[0];wrapper.body=method.body[at:at+3]
        local={};exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper],type_ignores=[])),str(path),'exec'),local)
        s=scheduler();a=req('remove-a');append(s,a);before=s._osdi_aged_spf_stats['reorder_calls']
        local['actual_remove'](s,set())
        unchanged=s._osdi_aged_spf_stats['reorder_calls']==before
        # Native Req uses identity hash; fixture removal uses the equivalent set membership protocol.
        class IdentitySet:
            def __contains__(self,x):return x is a
        local['actual_remove'](s,IdentitySet())
        check('actual dequeue hook skips unchanged membership and reorders after removal',unchanged and not s.waiting_queue and s._osdi_aged_spf_stats['reorder_calls']==before+1)

        class Votes:
            def __init__(self):self.barrier=threading.Barrier(8,timeout=10);self.rows={};self.lock=threading.Lock()
            def gather(self,tree,site,identity,value):
                seq=getattr(tree,'_seq',0);tree._seq=seq+1
                with self.lock:self.rows.setdefault(seq,{})[tree.rank]=(site,repr(identity),int(value))
                self.barrier.wait();rows=list(self.rows[seq].values())
                assert len(rows)==8 and len({x[:2] for x in rows})==1
                return min(x[2] for x in rows),max(x[2] for x in rows)
        tp=module('tp2_storage',active=lambda tree=None:True)
        functions((L/'tp2-storage/helper/tp2_storage.py').read_text(),{'unanimous','uniform','request_identity'},tp.__dict__,'actual tp2_storage')
        timing=load('_v9_timing_cpu',L/'bench/prefetch_timing/prefetch_timing.py');timing._trace=lambda *a,**kw:None
        class Result(Enum):CONTINUE=auto();NO_TOKEN=auto();OTHER=auto()
        start=next(i for i,n in enumerate(method.body) if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='tp2_bypass' for x in n.targets))
        end=next(i for i,n in enumerate(method.body) if isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name) and n.target.id=='can_run_list')
        loop=ast.parse('def actual_sweep(self,running_batch,adder,_osdi_chunked_active=False):\n pass\n').body[0];loop.body=method.body[start:end]
        edge_at=next(i for i,n in enumerate(method.body) if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='previous' for x in n.targets))
        edge=ast.parse('def actual_edge(self,running_batch):\n pass\n').body[0];edge.body=method.body[edge_at:edge_at+2]
        scope=dict(time=time,AddReqResult=Result,mamba_allocator=None,buffer_pipeline=None,DisaggregationMode=Mode)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[loop,edge],type_ignores=[])),str(path),'exec'),scope)
        module('ceiling_guard',GRAPH_ROWS=8,BACKFILL_NS=16000000000,ledger=lambda:(),head_shadow_steps=lambda *a:0)
        module('observe_weka',admission=lambda *a:None);module('async_admission',LONG='no-fixture');module('continuation',cap_first=lambda *a:None)
        module('full_v5_policy',deferred_admission_wait=lambda *a:False);load('full_v2_runtime',L/'full_v2_runtime.py')
        env_prior=os.environ.get('OSDI_TP2_ONE_BLOCKED_HEAD_BYPASS');os.environ['OSDI_TP2_ONE_BLOCKED_HEAD_BYPASS']='1'
        def group(async_head=False):
            votes=Votes();tp._votes=votes.gather;group=[]
            for rank in range(8):
                tree=types.SimpleNamespace(rank=rank,ongoing_prefetch={},storage_prefetch_retries=None,
                    prefetch_loaded_tokens_by_reqid={},page_size=256,buffer_pipeline=None,
                    cache_controller=types.SimpleNamespace(l2_transfer_engine=None))
                p=timing.Timing('late',policy='fcfs',priority=False,tp=8,pp=1,disagg='null',storage=True,buffer_pipeline=None,hold_mode='off',pool_mode='on')
                s=scheduler(p);s.tree_cache=tree;s.issued=[];s.native_admissions=[];s._prefetch_kvcache=lambda r,s=s:s.issued.append(r.rid)
                s._osdi_continue_result=Result.CONTINUE;s.chunked_req=None
                for i in range(6):append(s,req('q'+str(i)))
                s.running_batch=types.SimpleNamespace(reqs=[req('running',256)],batch_is_full=False,is_empty=lambda:False)
                s.enable_lora=False;s.enable_priority_preemption=False;s.enable_hicache_storage=True;s.enable_lmcache=False
                s.enable_hierarchical_cache=True;s.enable_unified_cache_external_linker=False;s.req_to_token_pool=types.SimpleNamespace()
                s.token_to_kv_pool_allocator=types.SimpleNamespace(size=393216,page_size=256,available_size=lambda:40000)
                s.new_token_ratio_tracker=types.SimpleNamespace(current=.098);s.truncation_align_size=None
                s.get_num_allocatable_reqs=lambda *a,**kw:64;s._prefetch_after_device_hit_loss=lambda r:False;s._osdi_tp2_native_capacity=lambda:('fixed',)
                tree.check_prefetch_progress=lambda h:not(async_head and h.rid=='q0');tree.pop_prefetch_loaded_span=lambda h:(0,0)
                adder=types.SimpleNamespace(new_chunked_req=None,can_run_list=[],rem_total_tokens=40000,
                    rem_input_tokens=16384,rem_chunk_tokens=4096,rem_mamba_slots=197,budget_state=lambda:Result.CONTINUE)
                def add(r,s=s,**kw):s.native_admissions.append(r.rid);return Result.NO_TOKEN
                adder.add_one_req=add;group.append((p,s,adder,tree))
            return group
        def parallel(group,fn):
            with ThreadPoolExecutor(max_workers=8) as ex:return list(ex.map(lambda row:fn(*row),group))
        try:
            g=group();parallel(g,lambda p,s,a,t:scope['actual_sweep'](s,s.running_batch,a))
            check('actual W2 break never queries deeper requests and hard sweep is set without soft wait',
                all(s.issued==['q0','q1'] and s.native_admissions==['q0'] and s.running_batch.batch_is_full and s._osdi_hard_sweep is not None for p,s,a,t in g))
            prior=[(t._seq,s._osdi_aged_spf_stats['reorder_calls']) for p,s,a,t in g]
            parallel(g,lambda p,s,a,t:scope['actual_edge'](s,s.running_batch))
            check('unchanged hard-sweep edge adds neither collective nor queue reorder',prior==[(t._seq,s._osdi_aged_spf_stats['reorder_calls']) for p,s,a,t in g])
            for p,s,a,t in g:append(s,req('new-short',1000))
            parallel(g,lambda p,s,a,t:scope['actual_edge'](s,s.running_batch))
            check('new short request changes head and existing TP edge reopens hard sweep',
                all(s.waiting_queue[0].rid=='new-short' and not s.running_batch.batch_is_full and s._osdi_hard_sweep is None for p,s,a,t in g))
            g=group(async_head=True);parallel(g,lambda p,s,a,t:scope['actual_sweep'](s,s.running_batch,a))
            check('actual async head remains a real soft wait while deeper window is not visited',all(not s.running_batch.batch_is_full and s.issued==['q0','q1'] for p,s,a,t in g))
        finally:
            if env_prior is None:os.environ.pop('OSDI_TP2_ONE_BLOCKED_HEAD_BYPASS',None)
            else:os.environ['OSDI_TP2_ONE_BLOCKED_HEAD_BYPASS']=env_prior
        return dict(checks=checks,check_count=len(checks),CPU_only=True,TP_ranks=8,
            effective_scheduler_sha256=sha256(effective.encode()).hexdigest(),summary=aged.snapshot(),
            limits='Actual queue/loop code with simulated transports; no measured wall-clock waiting guarantee, no GPU numerical or performance claim.')
    finally:
        if prior_alpha is None:os.environ.pop('OSDI_AGED_SPF_ALPHA',None)
        else:os.environ['OSDI_AGED_SPF_ALPHA']=prior_alpha
        for name,old in saved.items():
            if old is None:sys.modules.pop(name,None)
            else:sys.modules[name]=old
