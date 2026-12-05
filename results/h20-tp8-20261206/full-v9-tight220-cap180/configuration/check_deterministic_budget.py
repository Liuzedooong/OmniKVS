"""Exercise the actual v12 PrefillAdder and pinned native PrefillBudget on CPU.

The six remaining-output counts and free=2304 form a constructed regression
fixture; the original logs do not provide them at one simultaneous tick.
"""
import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from enum import Enum, auto
from hashlib import sha256
import os
from pathlib import Path
import sys
import tarfile
import threading
import types

POLICY = 'runtime/arms/full/overlay/env/sglang/lib/python3.12/site-packages/sglang/srt/managers/schedule_policy.py'
NATIVE = 'engine/sglang/srt/mem_cache/prefill_budget.py'


def definitions(text, names, scope, filename):
    tree = ast.parse(text)
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[])), filename, 'exec'), scope)


def run(source, previous):
    source, previous = Path(source), Path(previous)
    checks = []
    def check(name, value):
        assert value, name
        checks.append('deterministic budget: ' + name)

    with tarfile.open(source/'vendor/sglang-runtime.tar.gz') as tar:
        native_text = tar.extractfile(NATIVE).read().decode()
    native = {}
    definitions(native_text, {'PrefillBudget'}, native, NATIVE)
    Budget = native['PrefillBudget']

    class Allocator:
        page_size = 256
        def __init__(self, free): self.free = free
        def available_size(self): return self.free
        def create_prefill_budget(self, tree, **kw): return Budget(self, tree, **kw)

    classes = []
    for index, folder in enumerate([previous, source]):
        mod = types.ModuleType('_full_v9_budget_cpu_' + str(index))
        sys.modules[mod.__name__] = mod
        scope = mod.__dict__
        scope.update(dataclass=dataclass, Enum=Enum, auto=auto, contextmanager=contextmanager,
            CLIP_MAX_NEW_TOKENS=4096, _use_exact_chunk_fill=lambda: True,
            page_interleave_shard_size=lambda _: 1)
        for name in ['SWATokenToKVPoolAllocator', 'DeepSeekV4HiSparseTokenToKVPoolAllocator',
                     'UnifiedMambaTokenToKVPoolAllocator', 'UnifiedMambaSWATokenToKVPoolAllocator']:
            scope[name] = type(name, (), {})
        definitions((folder/POLICY).read_text(), {'PrefillAdder', '_PrefillAdmission', 'AddReqResult'}, scope, str(folder/POLICY))
        classes.append((scope['PrefillAdder'], scope['AddReqResult']))

    def request(remaining, *, emitted=0, ignore=True, prompt=257, prefix=0):
        req = types.SimpleNamespace(rid='cpu-generic', sampling_params=types.SimpleNamespace(max_new_tokens=remaining+emitted, ignore_eos=ignore),
            output_ids=range(emitted), full_untruncated_fill_ids=range(prompt), prefix_indices=range(prefix),
            origin_input_ids=range(prompt), host_hit_length=0, swa_host_hit_length=0, last_node=0, best_match_node=0,
            cache_request_handle=types.SimpleNamespace(rid='cpu-generic', attempt_id=0),
            kv=types.SimpleNamespace(holds_mamba=False), retracted_stain=False, needs_host_load_back=lambda: False)
        def set_range(start, end): req.extend_range=types.SimpleNamespace(start=start, end=end, length=end-start)
        req.set_extend_range=set_range
        return req

    def adder(index, running=(), free=2304, chunk=4096):
        allocator=Allocator(free)
        tree=types.SimpleNamespace(disable=False, supports_mamba=lambda: True, full_evictable_size=lambda: 0,
            token_to_kv_pool_allocator=allocator)
        obj=classes[index][0](256, tree, allocator, types.SimpleNamespace(reqs=list(running), batch_size=lambda:len(running)),
            .098, 16384, chunk)
        obj._lock_node=lambda _:nullcontext()
        obj._check_prefill_tile_budget=lambda _:None
        obj._kv_shard_reserve_scratch=lambda **_:True
        obj._req_inc_lock_ref=lambda _:None
        obj._account_prefill_cache_admission=lambda *args:None
        return obj

    # External cache/TP transports are inert; all capacity selection and debit
    # methods above are the real source methods, including __init__ and add_one_req.
    old_modules={}
    def module(name, **values):
        old_modules[name]=sys.modules.get(name)
        m=types.ModuleType(name);m.__dict__.update(values);sys.modules[name]=m
        return m
    module('ordinary_private_choice', note=lambda *a:None, finish=lambda *a,**kw:None)
    module('full_tp', matching_request=lambda *a:None, admission_status=lambda r,a,*rest:a,
        post_commit=lambda r,a,*rest:a, request=lambda r:('cpu',0), agreed=lambda site,identity,value:value)
    module('missing_suffix.execution', PARTIAL_NATIVE_PAGES=False, try_admission=lambda *a:None)
    module('partial_native')
    module('resident', ACTIVE=None)
    module('frontier.admission', try_after_denial=lambda self,req,total,gap,kw,Result,*rest:Result.NO_TOKEN)
    module('observe_native_capacity', prefill_budget=lambda *a:None)
    chunk_module=module('tp2_chunk_backpressure', admit=lambda a,r,extent:extent)
    try:
        remaining=[565,446,222,46,70,315]
        running=[request(n) for n in remaining]
        before, after=adder(0,running),adder(1,running)
        check('actual constructor replaces 163.072 predicted tokens with 2560 per-request page tokens',
            sum(remaining)==1664 and abs(before.memory_budget.total_offset-163.072)<1e-10 and after.memory_budget.total_offset==2560)
        check('actual normal-radix admission accepts the old overcommit and rejects it with full page demand',
            before.add_one_req(request(70),False,None)==classes[0][1].CONTINUE
            and len(before.can_run_list)==1
            and after.add_one_req(request(70),False,None)==classes[1][1].NO_TOKEN
            and not after.can_run_list)
        pages=[after._get_running_request_total_token_offset(request(n)) for n in [0,1,255,256,257,4097]]
        check('each request rounds independently and deterministic outputs are not clipped at 4096', pages==[0,256,256,256,512,4352])

        # Free=1024 distinguishes exact candidate page accounting (512+256+256)
        # from the old raw 257+70+256=583 estimate, using the actual call chain.
        old,new=adder(0,free=1024),adder(1,free=1024)
        check('candidate input and output pages are charged before normal-radix selection',
            old.add_one_req(request(70),False,None)==classes[0][1].CONTINUE
            and new.add_one_req(request(70),False,None)==classes[1][1].NO_TOKEN)
        new=adder(1,free=16384,chunk=256);r=request(257,prompt=513)
        new.add_one_req(r,False,None)
        check('first partial chunk retains complete deterministic output reservation',
            new.new_chunked_req is r and r.extend_range.length==256 and new.memory_budget.total_offset==1024)
        for prompt,expected_extent,expected_return in [(513,256,True),(129,129,False)]:
            new=adder(1,free=4096,chunk=256);r=request(257,prompt=prompt)
            result=new.add_chunked_req(r)
            check('actual continuation retains output pages for '+('partial' if expected_return else 'final')+' chunk',
                (result is r)==expected_return and r.extend_range.length==expected_extent and new.memory_budget.total_offset==1024)
        new=adder(1,running);r=request(70);called=[]
        chunk_module.admit=lambda a,r,extent:(called.append(extent) or extent)
        check('exhausted total budget sends zero through TP negotiation before parking',
            new.add_chunked_req(r) is r and called==[0] and new._osdi_tp2_chunk_parked and not new.can_run_list)
        chunk_module.admit=lambda a,r,extent:extent

        # Compare the complete actual old/new methods, never an EOS mirror.
        ordinary_results=[]
        for free,chunk,prompt,left,emitted in [(2304,4096,257,70,0),(8192,256,513,257,11),
                                             (20000,4096,257,5000,20),(2304,256,129,70,0)]:
            outcomes=[]
            for i in [0,1]:
                runs=[request(n,ignore=False) for n in remaining]
                obj=adder(i,runs,free,chunk);r=request(left,emitted=emitted,ignore=False,prompt=prompt)
                first=obj.add_one_req(r,False,None)
                admission=(first.name,len(obj.can_run_list),obj.memory_budget.total_offset,obj.memory_budget.current_offset,
                    getattr(getattr(r,'extend_range',None),'length',None))
                obj=adder(i,runs,free,chunk);r=request(left,emitted=emitted,ignore=False,prompt=prompt)
                result=obj.add_chunked_req(r)
                outcomes.append((admission,result is r,len(obj.can_run_list),obj.memory_budget.total_offset,obj.memory_budget.current_offset,r.extend_range.length))
            ordinary_results.append(outcomes[0]==outcomes[1])
        check('ordinary EOS actual admission, clipping, constructor and continuation match frozen v11 exactly',all(ordinary_results))

        # Execute the unchanged real TP continuation negotiation with eight CPU
        # ranks and asymmetric capacity; the transport only gathers actual votes.
        barrier=threading.Barrier(8,timeout=10);votes={};lock=threading.Lock()
        def gather(tree,site,identity,value):
            seq=getattr(tree,'seq',0);tree.seq=seq+1
            with lock:votes.setdefault(seq,{})[tree.rank]=(site,repr(identity),value)
            barrier.wait();rows=list(votes[seq].values())
            assert len(rows)==8 and len({row[:2] for row in rows})==1
            return min(row[2] for row in rows),max(row[2] for row in rows)
        tp=module('tp2_storage',active=lambda tree:True,_votes=gather)
        definitions((source/'runtime/arms/full/overlay/worker/launch-sources/tp2-storage/helper/tp2_storage.py').read_text(),
            {'unanimous','request_identity'},tp.__dict__,'actual tp2_storage.py')
        module('sglang.srt.mem_cache.allocator.paged',PagedTokenToKVPoolAllocator=Allocator)
        module('sglang.srt.mem_cache.allocation',evict_from_tree_cache=lambda *a:None)
        module('sglang.srt.mem_cache.prefill_budget',PrefillBudget=Budget)
        scope={'tp':tp}
        definitions((source/'runtime/shared/worker/launch-sources/tp2_chunk_backpressure.py').read_text(),{'admit'},scope,'actual tp2_chunk_backpressure.py')
        chunk_module.admit=scope['admit']
        group=[]
        for rank in range(8):
            obj=adder(1,running,2304 if rank==0 else 8192);obj.tree_cache.rank=rank
            group.append((obj,request(70)))
        with ThreadPoolExecutor(max_workers=8) as ex:
            results=list(ex.map(lambda pair:pair[0].add_chunked_req(pair[1]),group))
        check('actual TP8 continuation uniformly parks asymmetric zero-page extent without rank divergence',
            all(result is r and obj._osdi_tp2_chunk_parked and not obj.can_run_list for (obj,r),result in zip(group,results)))
    finally:
        for name,old in old_modules.items():
            if old is None:sys.modules.pop(name,None)
            else:sys.modules[name]=old
    return dict(checks=checks,fixture=dict(remaining_outputs=remaining,sum_remaining=1664,new_token_ratio=.098,
        free_native=2304,old_running_reservation=163.072,new_running_reservation=2560,
        same_tick_replay=False),previous_source=str(previous),previous_policy_sha256=sha256((previous/POLICY).read_bytes()).hexdigest(),
        actual_native_budget_sha256=sha256(native_text.encode()).hexdigest(),
        limits='CPU capacity regression only; no GPU retraction/performance/concurrency/SSD prediction is established.')
