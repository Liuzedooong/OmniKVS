"""CPU checks of actual Full-v8 timing, assembled scheduler and shadow code."""
import ast
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from enum import Enum, auto
from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import sys
import threading
import time
import types


def load(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
    return mod


def functions(text, names, scope, filename, methods=False):
    parsed=ast.parse(text)
    nodes=[n for n in (ast.walk(parsed) if methods else parsed.body) if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes}==set(names)
    future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future,*nodes],type_ignores=[])),filename,'exec'),scope)


def run(source):
    S=Path(source);launch=S/'runtime/arms/full/overlay/worker/launch-sources'
    checks=[]
    def check(name,value):
        assert value,name
        checks.append('Full-v8 scheduling: '+name)
    saved={}
    def module(name, **kw):
        if name not in saved:saved[name]=sys.modules.get(name)
        m=types.ModuleType(name);m.__dict__.update(kw);sys.modules[name]=m
        return m
    class Votes:
        def __init__(self):self.barrier=threading.Barrier(8,timeout=10);self.rows={};self.lock=threading.Lock()
        def gather(self,tree,site,identity,value):
            seq=getattr(tree,'_seq',0);tree._seq=seq+1
            with self.lock:self.rows.setdefault(seq,{})[tree.rank]=(site,repr(identity),int(value))
            self.barrier.wait();rows=list(self.rows[seq].values())
            assert len(rows)==8 and len({x[:2] for x in rows})==1
            return min(x[2] for x in rows),max(x[2] for x in rows)
    tp=module('tp2_storage',active=lambda tree=None:True)
    functions((launch/'tp2-storage/helper/tp2_storage.py').read_text(),{'unanimous','uniform','request_identity'},tp.__dict__,'actual tp2_storage')
    timing=load('_full_v8_actual_timing',launch/'bench/prefetch_timing/prefetch_timing.py')
    timing._trace=lambda *a,**kw:None
    module('prefetch_timing',gpu_fit=timing.gpu_fit)
    class Result(Enum):CONTINUE=auto();NO_TOKEN=auto();OTHER=auto()
    Handle=namedtuple('Handle','rid attempt_id')
    def req(rid,prompt=20000,left=256,ignore=True):
        r=types.SimpleNamespace(rid=rid,cache_request_handle=Handle(rid,0),origin_input_ids=range(prompt),
            full_untruncated_fill_ids=range(prompt),output_ids=[],prefix_indices=[],host_hit_length=0,
            sampling_params=types.SimpleNamespace(max_new_tokens=left,ignore_eos=ignore),
            kv=types.SimpleNamespace(holds_mamba=False,kv_committed_len=prompt),token_indices_to_pool=None,
            beam_group=None,session=None,finished=lambda:False,_osdi_ceiling_growth_bill={})
        r.init_next_round_input=lambda tree:None
        return r
    actual_budget={}
    policy=S/'runtime/arms/full/overlay/env/sglang/lib/python3.12/site-packages/sglang/srt/managers/schedule_policy.py'
    functions(policy.read_text(),{'ceil_paged_tokens','_deterministic_output_tokens','_swa_new_tokens'},actual_budget,str(policy),methods=True)
    actual_budget['CLIP_MAX_NEW_TOKENS']=4096
    def group(*,live=False,free=100000):
        votes=Votes();tp._votes=votes.gather;out=[]
        for rank in range(8):
            tree=types.SimpleNamespace(rank=rank,ongoing_prefetch={},storage_prefetch_retries=None,
                prefetch_loaded_tokens_by_reqid={},page_size=256,buffer_pipeline=None,
                cache_controller=types.SimpleNamespace(l2_transfer_engine=None))
            p=timing.Timing('late',policy='fcfs',priority=False,tp=8,pp=1,disagg='null',storage=True,
                buffer_pipeline=None,hold_mode='off',pool_mode='on')
            adder=types.SimpleNamespace(page_size=256,rem_total_tokens=free,per_req_token_overhead=256,
                new_chunked_req=None,can_run_list=[],rem_input_tokens=16384,rem_chunk_tokens=4096,
                rem_mamba_slots=197,budget_state=lambda:Result.CONTINUE)
            for name,fn in actual_budget.items():
                if callable(fn):setattr(adder,name,types.MethodType(fn,adder))
            scheduler=types.SimpleNamespace(tree_cache=tree,issued=[],_osdi_prefetch_timing=p,
                _osdi_continue_result=Result.CONTINUE,waiting_queue=[],running_batch=types.SimpleNamespace(reqs=[]),chunked_req=None)
            def issue(r,s=scheduler,t=tree):
                s.issued.append(r.rid)
                if live:t.ongoing_prefetch[r.cache_request_handle]=types.SimpleNamespace(operation=types.SimpleNamespace(id=r.rid))
            scheduler._prefetch_kvcache=issue
            out.append((p,scheduler,adder,tree))
        return out
    def parallel(group,fn):
        with ThreadPoolExecutor(max_workers=8) as ex:return list(ex.map(lambda row:fn(*row),group))
    try:
        g=group();rs=[req('near') for _ in g]
        for (p,s,a,t),r in zip(g,rs):s.waiting_queue=[r]
        check('window defaults to4 and position3 issues',all(p.window==4 for p,s,a,t in g) and
            parallel(g,lambda p,s,a,t:p.candidate(s,s.waiting_queue[0],3,a,0,False))==[True]*8)
        for p,s,a,t in g:t._osdi_tp_storage_write_epoch=1
        parallel(g,lambda p,s,a,t:p.candidate(s,s.waiting_queue[0],3,a,0,False))
        check('position3 noop epoch rearm remains TP8 uniform',all(len(s.issued)==2 for p,s,a,t in g))
        g=group();rs=[req('large',90000) for _ in g]
        for (p,s,a,t),r in zip(g,rs):s.waiting_queue=[r]
        g[7][2].rem_total_tokens=10000
        check('single-rank GPU shortfall skips outside request with zero query/issued/Host mutation',
            parallel(g,lambda p,s,a,t:p.candidate(s,s.waiting_queue[0],4,a,0,False,backfill=True))==[False]*8
            and all(not s.issued and not p.state(s.waiting_queue[0])['issued'] and not t.ongoing_prefetch
                    and not p.candidate_waits(s.waiting_queue[0]) for p,s,a,t in g))
        g=group()
        for p,s,a,t in g:s.waiting_queue=[req('chunk')]
        check('chunked execution forbids outside prefetch without a soft wait',
            parallel(g,lambda p,s,a,t:p.candidate(s,s.waiting_queue[0],4,a,0,True,backfill=True))==[False]*8
            and all(not s.issued and not p.candidate_waits(s.waiting_queue[0]) for p,s,a,t in g))
        g=group(live=True)
        for p,s,a,t in g:s.waiting_queue=[req('a'),req('b'),req('c')]
        for pos in [0,1]:assert parallel(g,lambda p,s,a,t:p.candidate(s,s.waiting_queue[pos],4+pos,a,0,False,backfill=True))==[True]*8
        check('outside active prefetch count stops exactly at two without soft wait',
            parallel(g,lambda p,s,a,t:p.candidate(s,s.waiting_queue[2],6,a,0,False,backfill=True))==[False]*8
            and all(len(p._outside)==2 and len(s.issued)==2 and not p.candidate_waits(s.waiting_queue[2]) for p,s,a,t in g))
        for p,s,a,t in g:t.ongoing_prefetch.pop(s.waiting_queue[0].cache_request_handle)
        check('native owner release admits one fitting outside request and keeps at most two',
            parallel(g,lambda p,s,a,t:p.candidate(s,s.waiting_queue[2],6,a,0,False,backfill=True))==[True]*8
            and all(len(p._outside)==2 and len(t.ongoing_prefetch)==2 for p,s,a,t in g))

        # Reproduce the actual ordered assembly patches for scheduler and guard.
        sys.path.insert(0,str(S/'backend-study/fa3-flashinfer'))
        sys.path.insert(0,str(S))
        reference=load('_full_v8_cpu_reference',S/'backend-study/fa3-flashinfer/patch_worker.py')
        h20=load('_full_v8_cpu_h20',S/'h20_tuning.py')
        v2=load('full_v2_patches',S/'full_v2_patches.py');v8=load('_full_v8_cpu_patch',S/'full_v8_patches.py')
        base_ceiling=v2.patch_ceiling(h20.patch_ceiling_guard(reference.patch_full_ceiling_guard((launch/'ceiling_guard.py').read_text())))
        effective_ceiling=v8.patch_ceiling(base_ceiling)
        old_scope={};new_scope={}
        functions(base_ceiling,{'head_shadow_steps'},old_scope,'actual inherited shadow')
        functions(effective_ceiling,{'head_shadow_steps'},new_scope,'actual deterministic shadow')
        head=req('head',1024,513);peer=req('peer',2048,513)
        batch=types.SimpleNamespace(reqs=[peer],is_empty=lambda:False);allocator=types.SimpleNamespace(size=4096,page_size=256)
        check('shadow head and peer include fixed remaining output pages',
            old_scope['head_shadow_steps'](head,batch,allocator,.098)==0 and new_scope['head_shadow_steps'](head,batch,allocator,.098)==513)
        head.sampling_params.ignore_eos=peer.sampling_params.ignore_eos=False
        check('ordinary EOS shadow remains exactly the inherited function result',
            old_scope['head_shadow_steps'](head,batch,allocator,.098)==new_scope['head_shadow_steps'](head,batch,allocator,.098))
        sched_path=S/'runtime/arms/full/overlay/env/sglang/lib/python3.12/site-packages/sglang/srt/managers/scheduler.py'
        effective=v8.patch_scheduler(v2.patch_scheduler(reference.patch_full_scheduler(sched_path.read_text())))
        node=next(n for n in ast.walk(ast.parse(effective)) if isinstance(n,ast.FunctionDef) and n.name=='_get_new_batch_prefill_raw')
        start=next(i for i,n in enumerate(node.body) if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='tp2_bypass' for x in n.targets))
        end=next(i for i,n in enumerate(node.body) if isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name) and n.target.id=='can_run_list')
        wrapper=ast.parse('def actual_sweep(self,running_batch,adder,_osdi_chunked_active=False):\n    pass\n').body[0]
        wrapper.body=node.body[start:end]
        scope=dict(time=time,AddReqResult=Result,mamba_allocator=None,buffer_pipeline=None,
            DisaggregationMode=types.SimpleNamespace(PREFILL='prefill'))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper],type_ignores=[])),str(sched_path),'exec'),scope)
        ceiling=module('ceiling_guard',GRAPH_ROWS=8,BACKFILL_NS=16000000000,ledger=lambda:(),
            head_shadow_steps=new_scope['head_shadow_steps'],can_backfill=lambda *a,**kw:True)
        module('observe_weka',admission=lambda *a:None);module('async_admission',LONG='no-fixture')
        module('continuation',cap_first=lambda *a:None)
        load('full_v2_runtime',launch/'full_v2_runtime.py')
        # Already independently checked v5 physical/Host ownership is outside
        # this scheduler slice; native completion is a controlled CPU input.
        module('full_v5_policy',deferred_admission_wait=lambda *a:False)
        prior_env=os.environ.get('OSDI_TP2_ONE_BLOCKED_HEAD_BYPASS');os.environ['OSDI_TP2_ONE_BLOCKED_HEAD_BYPASS']='1'
        def setup(group, *,shadow=False,async_head=False):
            for p,s,a,t in group:
                s.waiting_queue=([req('head',1024,513),req('short',256,100),req('long',256,500)] if shadow
                                 else [req('head',90000),*[req('deep'+str(i),90000) for i in range(7)]])
                now=time.monotonic_ns();head=s.waiting_queue[0]
                s._osdi_tp2_backfill_head=head.cache_request_handle;s._osdi_tp2_backfill_head_since=now-(20000000000 if shadow else 0)
                s._full_v2_head_state=dict(handle=head.cache_request_handle,since_ns=s._osdi_tp2_backfill_head_since,bypasses=0,draining=False)
                peer=req('peer',2048,513)
                b=types.SimpleNamespace(reqs=[peer],batch_is_full=False,is_empty=lambda:False)
                s.running_batch=b;s.enable_lora=False;s.disaggregation_mode='none';s.enable_priority_preemption=False
                s.enable_hicache_storage=True;s.enable_lmcache=False;s.enable_hierarchical_cache=True;s.enable_unified_cache_external_linker=False
                s.req_to_token_pool=types.SimpleNamespace();s.token_to_kv_pool_allocator=types.SimpleNamespace(size=4096,page_size=256,available_size=lambda:a.rem_total_tokens)
                s.new_token_ratio_tracker=types.SimpleNamespace(current=.098);s.truncation_align_size=None
                s.get_num_allocatable_reqs=lambda *a,**kw:64;s._prefetch_after_device_hit_loss=lambda r:False
                s._osdi_tp2_native_capacity=lambda:('cpu-fixed',);s.native_admissions=[]
                t.check_prefetch_progress=lambda handle:not (async_head and handle.rid=='head')
                t.pop_prefetch_loaded_span=lambda handle:(0,0)
                a.rem_total_tokens=1024 if shadow else 40000
                def add(r,*,s=s,a=a,**kw):
                    s.native_admissions.append(r.rid)
                    if r.rid=='short':a.can_run_list.append(r);return Result.CONTINUE
                    return Result.NO_TOKEN
                a.add_one_req=add
        try:
            g=group();setup(g)
            parallel(g,lambda p,s,a,t:scope['actual_sweep'](s,s.running_batch,a))
            check('actual no-fit sweep leaves soft wait clear and records hard sweep',
                all(s.running_batch.batch_is_full and hasattr(s,'_osdi_hard_sweep') and s.native_admissions==['head'] for p,s,a,t in g))
            g=group();setup(g,async_head=True)
            parallel(g,lambda p,s,a,t:scope['actual_sweep'](s,s.running_batch,a))
            check('actual nonbackfill loop stops at W while real asynchronous head remains soft',
                all(not s.running_batch.batch_is_full and len(s.issued)==4 for p,s,a,t in g))
            g=group();setup(g)
            for p,s,a,t in g:s.waiting_queue[4]=req('short',20000,100)
            parallel(g,lambda p,s,a,t:scope['actual_sweep'](s,s.running_batch,a))
            check('actual fitting outside request follows normal issue progress and native add path',
                all('short' in s.issued and s.native_admissions==['head','short']
                    and a.can_run_list[0].rid=='short' for p,s,a,t in g))
            g=group();setup(g,shadow=True)
            parallel(g,lambda p,s,a,t:scope['actual_sweep'](s,s.running_batch,a))
            check('actual shadow reaches short fitting follower beyond old6s fairness and rejects long follower',
                all('short' in s.native_admissions and 'long' not in s.native_admissions and a.can_run_list[0].rid=='short'
                    and s._full_v2_head_state['draining'] for p,s,a,t in g))
            ceiling.ledger=lambda:('private-a','private-b')
            g=group();setup(g)
            for p,s,a,t in g:s.running_batch.reqs=[req('peer'+str(i),256,100) for i in range(5)]
            parallel(g,lambda p,s,a,t:scope['actual_sweep'](s,s.running_batch,a))
            check('actual multiple-private guard allows five rows below GRAPH_ROWS8',all(s.native_admissions==['head'] for p,s,a,t in g))
            g=group();setup(g)
            for p,s,a,t in g:s.running_batch.reqs=[req('peer'+str(i),256,100) for i in range(8)]
            parallel(g,lambda p,s,a,t:scope['actual_sweep'](s,s.running_batch,a))
            check('actual multiple-private guard blocks at GRAPH_ROWS8',all(not s.native_admissions and not s.issued for p,s,a,t in g))
        finally:
            if prior_env is None:os.environ.pop('OSDI_TP2_ONE_BLOCKED_HEAD_BYPASS',None)
            else:os.environ['OSDI_TP2_ONE_BLOCKED_HEAD_BYPASS']=prior_env
        return dict(checks=checks,check_count=len(checks),CPU_only=True,TP_ranks=8,
            effective_scheduler_sha256=sha256(effective.encode()).hexdigest(),effective_ceiling_sha256=sha256(effective_ceiling.encode()).hexdigest(),
            actual_scheduler_slice='actual _get_new_batch_prefill_raw loop and hard-sweep statements; unrelated cache owners/allocator outcomes are CPU fixtures',
            limits='No latency, throughput, zero-head-delay or SSD-capacity claim is established by CPU scheduling checks.')
    finally:
        for name,old in saved.items():
            if old is None:sys.modules.pop(name,None)
            else:sys.modules[name]=old
