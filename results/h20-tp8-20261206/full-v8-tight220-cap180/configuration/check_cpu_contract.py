"""Full-v8 focused CPU contracts: actual functions, eight simulated TP ranks.

This verifies control flow with deterministic CPU votes, not model numerics or
physical CUDA/NCCL behavior. No torch, GPU, network or local receipt is needed.
"""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import types

sys.dont_write_bytecode = True
P = argparse.ArgumentParser(description=__doc__)
P.add_argument('--source', type=Path, required=True)
P.add_argument('--output', type=Path, required=True)
P.add_argument('--previous-source', type=Path)
A = P.parse_args()
S = A.source.resolve()
LAUNCH = S / 'runtime/arms/full/overlay/worker/launch-sources'
SCHED = S / 'runtime/arms/full/overlay/env/sglang/lib/python3.12/site-packages/sglang/srt/managers/scheduler.py'
checks = []


def check(name, value):
    assert value, name
    checks.append(name)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def actual(path, names, scope, methods=False):
    tree = ast.parse(path.read_text())
    nodes = [n for n in (ast.walk(tree) if methods else tree.body)
             if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future]+nodes, type_ignores=[])), str(path), 'exec'), scope)


class Votes:
    """Real uniform/unanimous functions use an 8-rank CPU collective transport."""
    def __init__(self):
        self.barrier = threading.Barrier(8, timeout=10)
        self.rows = {}
        self.lock = threading.Lock()

    def gather(self, tree, site, identity, value):
        seq = getattr(tree, '_cpu_sequence', 0)
        tree._cpu_sequence = seq + 1
        with self.lock:
            self.rows.setdefault(seq, {})[tree.rank] = (site, json.dumps(identity, sort_keys=True), int(value))
        self.barrier.wait()
        rows = list(self.rows[seq].values())
        assert len(rows) == 8
        if len({row[:2] for row in rows}) != 1:
            raise RuntimeError('TP logical identity disagreement')
        return min(row[2] for row in rows), max(row[2] for row in rows)


tp = types.ModuleType('tp2_storage')
tp.SIZE = 8
tp.active = lambda tree=None: True
namespace = dict(active=tp.active)
actual(LAUNCH/'tp2-storage/helper/tp2_storage.py', {'uniform', 'unanimous', 'request_identity'}, namespace)
tp.uniform, tp.unanimous, tp.request_identity = [namespace[k] for k in ('uniform', 'unanimous', 'request_identity')]
sys.modules['tp2_storage'] = tp
sys.path.insert(0, str(LAUNCH))
trace_io = load('full_v4_trace_io', LAUNCH/'full_v4_trace_io.py')
timing = load('prefetch_timing', LAUNCH/'bench/prefetch_timing/prefetch_timing.py')
v5 = load('full_v5_policy', LAUNCH/'full_v5_policy.py')
events = []
timing._trace = lambda event, **kw: events.append(dict(event=event, **kw))


@dataclass(frozen=True)
class Handle:
    rid: str
    attempt_id: int = 0


def req(rid='cpu'):
    return types.SimpleNamespace(rid=rid, cache_request_handle=Handle(rid),
        finished=lambda: False, prefix_indices=list(range(256)), host_hit_length=256,
        storage_prefetch_last_match_len=None)


def group():
    votes = Votes()
    namespace['_votes'] = votes.gather
    out = []
    for rank in range(8):
        t = types.SimpleNamespace(rank=rank, ongoing_prefetch={}, storage_prefetch_retries=None,
            prefetch_loaded_tokens_by_reqid={}, _osdi_tp_storage_write_epoch=0, _osdi_host_release_epoch=0,
            cache_controller=types.SimpleNamespace(mem_pool_host=types.SimpleNamespace(size=100*256), prefetch_tokens_occupied=0),
            page_size=256, _osdi_deferred_hits={})
        r = req()
        s = types.SimpleNamespace(tree_cache=t, waiting_queue=[r], issued=[],
            _osdi_continue_result='continue', running_batch=types.SimpleNamespace(reqs=[]), chunked_req=None)
        s._prefetch_kvcache = lambda r, s=s: s.issued.append(r.rid)
        t._full_v4_scheduler = s
        p = timing.Timing('late', policy='fcfs', priority=False, tp=8, pp=1,
            disagg='null', storage=True, buffer_pipeline=None, hold_mode='off', pool_mode='on')
        s._osdi_prefetch_timing = p
        a = types.SimpleNamespace(budget_state=lambda:'continue', can_run_list=[],
            rem_input_tokens=16384, rem_chunk_tokens=4096, rem_mamba_slots=1)
        out.append((p,s,r,a,t))
    return out


def run(g, fn):
    with ThreadPoolExecutor(max_workers=8) as ex:
        return list(ex.map(lambda x:fn(*x), g))


g = group()
run(g, lambda p,s,r,a,t:p.enqueue(s,r))
check('TP8 late enqueue does not issue L3', all(not s.issued for p,s,r,a,t in g))
check('deep queue position4 nonbackfill is skipped without issued pollution',
    run(g,lambda p,s,r,a,t:p.candidate(s,r,4,a,0,False,backfill=False)) == [False]*8
    and all(not p.state(r)['issued'] and not s.issued for p,s,r,a,t in g))
check('deep queue skip preserves existing Device/Host match',
    all(r.prefix_indices == list(range(256)) and r.host_hit_length == 256 for p,s,r,a,t in g))
check('frontier position1 issues one real native call per rank',
    run(g,lambda p,s,r,a,t:p.candidate(s,r,1,a,0,False)) == [True]*8
    and all(s.issued == ['cpu'] for p,s,r,a,t in g))
check('no-op epoch tuple is common after eight-rank vote',
    all(p.state(r)['noop_epochs'] == (0,0) for p,s,r,a,t in g))
run(g,lambda p,s,r,a,t:p.candidate(s,r,1,a,0,False))
check('unchanged epochs do not repeat the no-op query', all(len(s.issued)==1 for p,s,r,a,t in g))
g[0][4]._osdi_tp_storage_write_epoch = 1
run(g,lambda p,s,r,a,t:p.candidate(s,r,0,a,0,False))
check('one rank epoch change cannot rearm any rank', all(len(s.issued)==1 for p,s,r,a,t in g))
for p,s,r,a,t in g:t._osdi_tp_storage_write_epoch=1
run(g,lambda p,s,r,a,t:p.candidate(s,r,0,a,0,False))
check('all rank write epoch changes rearm once at head', all(len(s.issued)==2 and p.state(r)['noop_epochs']==(1,0) for p,s,r,a,t in g))
for p,s,r,a,t in g:t._osdi_host_release_epoch=1
run(g,lambda p,s,r,a,t:p.candidate(s,r,0,a,0,False))
check('Host release epoch independently rearms all ranks', all(len(s.issued)==3 and p.state(r)['noop_epochs']==(1,1) for p,s,r,a,t in g))
check('rearm and issue outcome carry queue and epoch evidence',
    sum(e['event']=='timing_noop_rearmed' for e in events)==16 and
    all(e['position']<2 for e in events if e['event']=='timing_candidate_outcome'))

g = group()
g[7][3].budget_state=lambda:'no_token'
check('single unready rank rejects frontier budget on every rank',
    run(g,lambda p,s,r,a,t:p.candidate(s,r,1,a,0,False))==[False]*8
    and all(not s.issued for p,s,r,a,t in g))
g = group()
g[0][4].ongoing_prefetch[Handle('cpu')]=object()
run(g,lambda p,s,r,a,t:p.candidate(s,r,0,a,0,False))
check('asymmetric native visibility never forks future noop collectives',
    all(p.state(r)['noop_epochs'] is None for p,s,r,a,t in g))
g = group()
g[7][2].cache_request_handle=Handle('other');g[7][2].rid='other'
try:run(g,lambda p,s,r,a,t:p.candidate(s,r,0,a,0,False))
except RuntimeError as e:check('different eight-rank request identity is rejected', 'identity disagreement' in str(e))
else:raise AssertionError('different identities accepted')

# Actual scheduler prefix matching runs before its L3 query, including no-op.
scope = {'get_memory':lambda:types.SimpleNamespace(hicache_host_memory_mode='cache')}
actual(SCHED, {'_prefetch_kvcache'}, scope, methods=True)
g = group()
for p,s,r,a,t in g:
    s.enable_hicache_storage=True;s.enable_lmcache=False
    s._prefetch_kvcache=types.MethodType(scope['_prefetch_kvcache'],s)
    t.is_root=lambda n:False;t.is_backuped=lambda n:False
    r.last_host_node=1;r.last_node=1;r.full_untruncated_fill_ids=list(range(1024))
    r.extra_key=None;r.cache_salt=None;r.match_calls=[]
    r.init_next_round_input=lambda tree, r=r, **kw:r.match_calls.append(kw)
run(g,lambda p,s,r,a,t:p.candidate(s,r,0,a,0,False))
check('actual native no-op preserves Device/Host matches and performs no Mamba COW',
    all(r.prefix_indices==list(range(256)) and r.host_hit_length==256 and
        r.storage_prefetch_last_match_len==512 and r.match_calls==[{'cow_mamba':False}]
        for p,s,r,a,t in g))

g=group()
for p,s,r,a,t in g:
    tail=req('tail');s.waiting_queue.append(tail)
    t.cache_controller.prefetch_tokens_occupied=256
    t._ready_holds=types.SimpleNamespace(holds={})
    allowed,detail,_=v5.prefetch_reservation(t,tail.cache_request_handle,38*256)
    check('rank%d nonhead39percent aligned boundary accepted'%t.rank,allowed and detail['limit_tokens']==39*256)
    allowed,_,_=v5.prefetch_reservation(t,tail.cache_request_handle,39*256)
    assert not allowed
    allowed,detail,_=v5.prefetch_reservation(t,r.cache_request_handle,64*256)
    assert allowed and detail['percent']==65 and detail['limit_tokens']==65*256
    assert not v5.prefetch_reservation(t,r.cache_request_handle,65*256)[0]
check('late queue head65 and follower39 upper boundaries remain exact on TP8',True)
for p,s,r,a,t in g:
    t.cache_controller.prefetch_tokens_occupied=0
    allowed,detail,_=v5.prefetch_reservation(t,r.cache_request_handle,90*256)
    assert allowed and detail['empty_progress_exception']
    t._ready_holds.holds={Handle('held'):types.SimpleNamespace(loaded_tokens=256)}
    assert not v5.prefetch_reservation(t,r.cache_request_handle,90*256)[0]
check('empty reservation permits one native progress span, held bytes disable exception',True)

# Actual v5 admission hook remains TP-uniform under late timing.
g=group()
for p,s,r,a,t in g:
    t._osdi_deferred_hits[r.rid]=(4096,0,True)
    s._retry_storage_prefetch=lambda r,end:None
    later=req('later');s.waiting_queue.append(later)
    t._ready_holds=types.SimpleNamespace(holds={later.cache_request_handle:types.SimpleNamespace(loaded_tokens=256)})
check('deferred head with no forward releaser escapes natively under late',
    run(g,lambda p,s,r,a,t:v5.deferred_admission_wait(s,r))==[False]*8
    and all(not t._osdi_deferred_hits and r.storage_prefetch_last_match_len==512 for p,s,r,a,t in g))
g=group()
for p,s,r,a,t in g:
    t._osdi_deferred_hits[r.rid]=(4096,0,True)
    s._retry_storage_prefetch=lambda r,end:None
g[0][1].running_batch.reqs=[req('running')]
check('one real native forward releaser makes all eight ranks wait',
    run(g,lambda p,s,r,a,t:v5.deferred_admission_wait(s,r))==[True]*8)
for p,s,r,a,t in g:
    s.running_batch.reqs=[];t._osdi_host_release_epoch=1
    s._retry_storage_prefetch=lambda r,end,t=t:t.ongoing_prefetch.update({r.cache_request_handle:object()})
check('released late head waits on its newly owned native operation',
    run(g,lambda p,s,r,a,t:v5.deferred_admission_wait(s,r))==[True]*8
    and all(r.cache_request_handle in t.ongoing_prefetch for p,s,r,a,t in g))

# B is deliberately disabled: the current actual helper rejects TP8 ownership.
holdscope={'_enabled':lambda:True,'ReadyHolds':lambda tree:object()}
holdpath=S/'runtime/shared/bench/ready_hold/ready_hold.py'
actual(holdpath, {'_manager'}, holdscope)
try:holdscope['_manager'](types.SimpleNamespace(tp_world_size=8,pp_size=1,host_memory_mode='cache',buffer_pipeline=None),create=True)
except RuntimeError as e:check('optional ready hold has actual TP1 topology restriction; mode stays off','TP1' in str(e))
else:raise AssertionError('TP8 ready hold unexpectedly supported')
env=json.loads((S/'runtime/arms/full/environment.json').read_text())
check('Full activation late with ReadyHold off',env['OSDI_PREFETCH_TIMING']=='late' and env['READY_HOLD_MODE']=='off')

reuse=json.loads((Path(__file__).parent/'UNCHANGED_FUNCTIONS.json').read_text())
for rel,expected in reuse['file_sha256'].items():
    check('unchanged preserved source '+rel,sha256((S/rel).read_bytes()).hexdigest()==expected)
check('no Torch or CUDA imported',not any(k=='torch' or k.startswith('torch.') for k in sys.modules))
from check_deterministic_budget import run as deterministic_contract, POLICY
previous=A.previous_source or S.with_name(S.name.replace('v13-full-v8','v11-full-v6').replace('20261206','20261205'))
deterministic=deterministic_contract(S,previous)
checks.extend(deterministic['checks'])
from check_scheduler_v8 import run as scheduler_contract
scheduling=scheduler_contract(S)
checks.extend(scheduling['checks'])
result=dict(scheduling=scheduling, deterministic_budget=deterministic, schema='full_v8_focused_CPU_v1',passed=True,check_count=len(checks),checks=checks,
    CPU_only=True,GPU_runs=0,tp_ranks=8,actual_functions=True,source_directory=str(S),
    source_files={str(p.relative_to(S)):sha256(p.read_bytes()).hexdigest() for p in [S/'assemble.py',S/'runtime/arms/full/environment.json',LAUNCH/'bench/prefetch_timing/prefetch_timing.py',S/'backend_integration.py',S/'full_v8_patches.py',S/POLICY,S/'vendor/sglang-runtime.tar.gz']},
    unchanged_function_reuse= dict(manifest_sha256=sha256((Path(__file__).parent/'UNCHANGED_FUNCTIONS.json').read_bytes()).hexdigest(),**reuse),
    optional_ready_hold=dict(enabled=False,reason='actual helper TP1/PP1 restriction; no new TP8 lock protocol'),
    limits=['CPU uses real control functions with simulated eight-rank vote transport; does not establish NCCL/CUDA or model numerical correctness.',
            'Prior numerical/Boundary/rolling/ACK/census contracts reused only for explicitly unchanged source hashes; v12 has a new archive identity.'])
A.output.parent.mkdir(parents=True,exist_ok=True)
A.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(passed=True,checks=len(checks),output=str(A.output))))
