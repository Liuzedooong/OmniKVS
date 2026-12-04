"""Full-v3 CPU contracts: actual materialization/functions; never imports Torch."""
import argparse
import ast
from collections import Counter
from concurrent.futures import Future
from dataclasses import dataclass
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import types

sys.dont_write_bytecode = True
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parent.parent / 'source-h20-v08-full-v3')
parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'CPU_CONTRACT.json')
args = parser.parse_args()
SOURCE = args.source.resolve()
sys.path.insert(0, str(SOURCE))
checks = []


def check(name, value):
    if not value:
        raise AssertionError(name)
    checks.append(name)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def actual_functions(path, names, scope):
    nodes = [n for n in ast.parse(path.read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name in names]
    check('actual AST function set ' + ','.join(sorted(names)), {n.name for n in nodes} == set(names))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)


@dataclass(frozen=True)
class Handle:
    rid: str
    attempt_id: int = 0


def request(rid='cpu-contract', *, output=100, produced=0, anchor=7, finished=False):
    return types.SimpleNamespace(rid=rid, cache_request_handle=Handle(rid),
        sampling_params=types.SimpleNamespace(max_new_tokens=output), output_ids=list(range(produced)),
        prefix_indices=[1], best_match_node=anchor, last_node=1, host_hit_length=256,
        finished=lambda: finished)


temp = tempfile.TemporaryDirectory(prefix='full-v3-cpu-')
materialized = Path(temp.name) / 'full'
from assemble import materialize, release_signature
from osdi_tp8_geometry import profile_geometry
profile = json.loads((SOURCE / 'config/h20.json').read_text())
_, env = materialize(materialized, 'full', profile,
                     profile_geometry().budget(profile, arm='full'), list(range(64)), 30000)
WORK = materialized / 'work'
LAUNCH = WORK / 'worker/launch-sources'
runtime = load('full_v2_runtime', LAUNCH / 'full_v2_runtime.py')
check('Full assembly exports 6.0s and 256 tokens',
      env['OSDI_ROLLING_MAX_EXTRA_S'] == '6.0' and env['OSDI_ROLLING_MAX_OUTPUT_TOKENS'] == '256')
for key in ('OSDI_ROLLING_MAX_EXTRA_S', 'OSDI_ROLLING_MAX_OUTPUT_TOKENS'):
    os.environ.pop(key, None)
shape = types.SimpleNamespace(missing=256)
prices = {'mapped_extra_s_per_token': 6.0 / (256 * 256)}
fit, detail = runtime.rolling_fit(request(output=256), shape, 88064, prices)
check('defaults accept exactly 256 tokens at exactly 6s', fit and detail['max_extra_s'] == 6.0 and detail['max_remaining_output_tokens'] == 256)
check('defaults reject 257 remaining tokens', not runtime.rolling_fit(request(output=257), shape, 88064, prices)[0])
check('defaults reject cost just over 6s', not runtime.rolling_fit(request(output=256), shape, 88064, {'mapped_extra_s_per_token': prices['mapped_extra_s_per_token'] + 1e-6})[0])
check('remaining count uses live output length', runtime.rolling_fit(request(output=400, produced=144), shape, 88064, prices)[0])
check('unknown prices do not fabricate eligibility', not runtime.rolling_fit(request(), shape, 88064, None)[0])
check('physical slab calculation remains 88064 tokens', runtime.physical_slab_cap(384 * 2**20, 409600, 256) == 88064)
check('v2 fairness and hold bounds remain unchanged', env['OSDI_HOLD_S'] == env['OSDI_MAX_HOLD_S'] == '12' and env['OSDI_HEAD_MAX_WAIT_S'] == '18' and env['OSDI_HEAD_MAX_BYPASSES'] == '3')
for key in ('OSDI_HEAD_MAX_WAIT_S', 'OSDI_HEAD_MAX_BYPASSES'):
    os.environ[key] = env[key]

# Exercise the actual execution functions with allocator/release spies. Full
# TP agreement is the real full_tp.agreed implementation with an 8-rank CPU vote.
os.environ['OSDI_FULL_HISTORY_TP_SIZE'] = '8'
tp = load('full_tp', LAUNCH / 'full_tp.py')
votes = []
def gather(site, scope, local):
    votes.append((site, scope, local))
    return (local,) * 8
tp.gather = gather
schedule_policy = types.ModuleType('sglang.srt.managers.schedule_policy')
schedule_policy.CLIP_MAX_NEW_TOKENS = 4096
sys.modules[schedule_policy.__name__] = schedule_policy
cache_base = types.ModuleType('sglang.srt.mem_cache.base_prefix_cache')
cache_base.EvictParams = object
sys.modules[cache_base.__name__] = cache_base
execution_path = WORK / 'analysis/osdi-natural-agent-critical-path-20261124/missing_suffix/execution.py'
rows = []
resident = types.SimpleNamespace(ACTIVE={}, FA_WORK='owned', write=lambda event, **fields: rows.append(dict(event=event, **fields)))
capacity_calls = []
def forbidden_reclaim(*a, **k):
    raise AssertionError('unexpected reclaim')
scope = dict(math=math, time=time, PAGE=256, PARTIAL_NATIVE_PAGES=0, resident=resident,
    partial_native=types.SimpleNamespace(reclaim_for_capacity=forbidden_reclaim),
    _stage_retry_enabled=False, PENDING={},
    OBSERVED_WAITING_QUEUE=types.SimpleNamespace(sample=lambda *a: None), record_peak=lambda batch: None)
actual_functions(execution_path, {'packed', 'drop', 'after_batch', 'try_promote'}, scope)

def fixture(remaining, *, finished=(), next_decode=1, available=32512, missing=32256, ratio=.098):
    reqs = [request(str(i), output=r, finished=i in finished) for i, r in enumerate(remaining)]
    observation = types.SimpleNamespace(conversion=lambda req, reason, **kw: rows.append(dict(reason=reason, **kw)), decode_batch=lambda n: None)
    obj = dict(id=reqs[0].rid, owner=0, status='compressed', shape=types.SimpleNamespace(missing=missing), observation=observation, decode_steps=0)
    reqs[0]._osdi_host_resident = obj
    def free():
        capacity_calls.append('available')
        return available
    scheduler = types.SimpleNamespace(chunked_req=None, waiting_queue=[],
        running_batch=types.SimpleNamespace(reqs=reqs, new_tokens_required_next_decode=lambda: next_decode),
        new_token_ratio_tracker=types.SimpleNamespace(current=ratio),
        token_to_kv_pool_allocator=types.SimpleNamespace(available_size=free, alloc=forbidden_reclaim),
        tree_cache=types.SimpleNamespace(full_evictable_size=lambda: 0))
    return scheduler, reqs[0], obj

s, r, obj = fixture([600, 400, 300, 250, 249, 238])
scope['try_promote'](s, r, obj)
check('2037 remaining tokens across six requests reserve 4096, not 256', rows[-1]['growth_reserve_tokens'] == 4096)
check('insufficient free pages stop before reclaim or allocation', rows[-1]['reason'] == 'native_pages_even_with_victims_insufficient')
s, r, obj = fixture([600, 1, 0, 900000], finished=(3,), available=0)
scope['try_promote'](s, r, obj)
check('finished request is excluded from page and active-count reserve', rows[-1]['growth_reserve_tokens'] == 1792)
s, r, obj = fixture([600, 0, 0, 0, 0], available=0)
scope['try_promote'](s, r, obj)
check('at least two pages per active request in the total reserve', rows[-1]['growth_reserve_tokens'] == 5 * 2 * 256)
s, r, obj = fixture([600, 1], next_decode=8192, available=0)
scope['try_promote'](s, r, obj)
check('larger original next-decode reserve is preserved', rows[-1]['growth_reserve_tokens'] == 8192)

for left in (0, 1, 256, 384):
    s, r, obj = fixture([left], available=10**9)
    capacity_calls.clear()
    scope['try_promote'](s, r, obj)
    check('direct promotion of short rolling stops before allocator/reclaim: ' + str(left), not capacity_calls and rows[-1]['reason'] == 'short_rolling_natural_release')
s, r, obj = fixture([256])
release_calls = []
obj['release'] = lambda: release_calls.append('released')
resident.ACTIVE = {0: obj}
batch = types.SimpleNamespace(reqs=[r], forward_mode=types.SimpleNamespace(is_decode=lambda: True))
original_promote = scope['try_promote']
scope['try_promote'] = forbidden_reclaim
for _ in range(4):
    scope['after_batch'](s, batch)
check('short rolling executes decode callbacks without calling try_promote', obj['decode_steps'] == 4 and obj['full_v3_finish_private'])
check('short-owner choice is agreed once across eight ranks', sum(v[0] == 'full_v3_short_rolling_finish' for v in votes) == 1)
check('private lease remains owned until natural finish', resident.ACTIVE[0] is obj and not release_calls)
r.finished = lambda: True
scope['after_batch'](s, batch)
check('finished request cannot begin another decode/promotion', obj['decode_steps'] == 4)
host = types.ModuleType('host_execution')
host.drop, host.packed = scope['drop'], scope['packed']
sys.modules['host_execution'] = host
cache_path = WORK / 'env/sglang/lib/python3.12/site-packages/sglang/srt/mem_cache/unified_radix_cache.py'
on_release = next(n for n in ast.walk(ast.parse(cache_path.read_text())) if isinstance(n, ast.FunctionDef) and n.name == 'on_release')
on_release.decorator_list = []
cleanup_calls = []
release_scope = {'Req': object}
exec(compile(ast.Module(body=[on_release], type_ignores=[]), str(cache_path), 'exec'), release_scope)
tree = types.SimpleNamespace(_components_tuple=[types.SimpleNamespace(cleanup_after_caching_req=lambda req, **kw: cleanup_calls.append(kw))])
release_scope['on_release'](tree, r, inserted=False)
scope['drop'](r)
check('actual cache on_release invokes drop exactly once and clears private owner', release_calls == ['released'] and not resident.ACTIVE and obj['status'] == 'released' and r._osdi_host_resident is None)
check('actual cache release still cleans its components', cleanup_calls == [{'is_finished': True}])
check('natural release emits its original terminal evidence', rows[-1]['event'] == 'missing_suffix_released' and not rows[-1]['published'])
scope['try_promote'] = original_promote
s, r, obj = fixture([256]); resident.ACTIVE = {0: obj}
tp.gather = lambda site, identity, local: (local,) * 7 + (not local,)
try:
    scope['after_batch'](s, types.SimpleNamespace(reqs=[r], forward_mode=batch.forward_mode))
except RuntimeError as exc:
    check('TP decision mismatch stops before any divergent promotion', 'disagrees' in str(exc) and obj['decode_steps'] == 0)
else:
    raise AssertionError('TP disagreement was not detected')
tp.gather = gather

# Execute the actual materialized get/reap/release methods with controlled
# futures, pins and frame storage. No stand-in implementation of those methods.
v9_path = WORK / "rev15/backend-a3/experimental/rev9_async_host.py"
v15_path = WORK / "rev15/backend-a3/experimental/rev15_restore.py"
v9_ast = ast.parse(v9_path.read_text()); v15_ast = ast.parse(v15_path.read_text())
native_ast = next(n for n in v9_ast.body if isinstance(n, ast.ClassDef) and n.name == "Restore")
candidate_ast = next(n for n in ast.walk(v15_ast) if isinstance(n, ast.ClassDef) and n.name == "Restore")


class NotReady(RuntimeError): pass
class QueueFull(RuntimeError): pass
class PermanentRestoreOversize(RuntimeError): pass


class Plan:
    def __init__(self): self.started=False;self.done=False;self.cancels=0;self.completions=0
    def cancel_before_dma(self):
        if self.started:raise RuntimeError("DMA still active")
        self.done=True;self.cancels+=1
    def complete_dma(self,event):
        assert event.query()
        self.done=True;self.completions+=1


class Prepared(dict):
    def __init__(self):
        super().__init__();self.plan=Plan();self.finalized=0
        self.guard=types.SimpleNamespace(finalize=self.finalize)
    def finalize(self):self.finalized+=1


@dataclass
class Preparation:
    key: tuple
    anchor: int
    pin: object
    future: object
    bytes: int
    touched_at: float


events=[]
def emit(**row):events.append(row)
worker_stub = types.ModuleType("rev15_cpu_workers");worker_stub.QueueFull=QueueFull
sys.modules[worker_stub.__name__]=worker_stub
namespace=dict(time=time,trace=emit,MODE="GG",NotReady=NotReady,QueueFull=QueueFull,
    PermanentRestoreOversize=PermanentRestoreOversize,_Prepared=Prepared,
    config=types.SimpleNamespace(mode="GG"),gpu_credit_bytes=1000,oversize_waves=True,window_bytes=128,
    v9=types.SimpleNamespace(Preparation=Preparation,RESTORE_CREDITS=4,trace=emit))
native_methods=[n for n in native_ast.body if isinstance(n,ast.FunctionDef) and n.name in {"reap","release"}]
candidate_methods=[n for n in candidate_ast.body if isinstance(n,ast.FunctionDef) and n.name in {"get","reap","release"}]
classes=[ast.ClassDef(name="Native",bases=[],keywords=[],body=native_methods,decorator_list=[]),
         ast.ClassDef(name="Candidate",bases=[ast.Name(id="Native",ctx=ast.Load())],keywords=[],body=candidate_methods,decorator_list=[])]
exec(compile(ast.fix_missing_locations(ast.Module(body=classes,type_ignores=[])),"actual_restore_methods","exec"),namespace)


class Executor:
    def __init__(self):self.jobs=[]
    def submit(self,fn,*args,**kwargs):
        future=Future();self.jobs.append((future,args,kwargs));return future


def fixture(reqs, size=300):
    restore=namespace["Candidate"]()
    restore.pending={};restore.active={};restore.inflight=[];restore._rev15_plans=[]
    restore.used=restore.peak=0;restore.executor=Executor();restore.prepare=lambda *a,**k:None
    restore.frames={"frame0":(None,types.SimpleNamespace(code=1,raw_bytes=size,host=[types.SimpleNamespace(numel=lambda:size)]),0)}
    restore.collect=lambda tree,anchor:dict(restore.frames)
    pins=[];released=[]
    def pin(anchor):
        token=(anchor,len(pins));pins.append(token)
        return types.SimpleNamespace(to_dec_params=lambda:token)
    tree=types.SimpleNamespace(inc_host_lock_ref=pin,dec_host_lock_ref=lambda anchor,token:released.append(token),
          cache_controller=types.SimpleNamespace(l2_transfer_engine=types.SimpleNamespace(rev9_restore=restore)))
    scheduler=types.SimpleNamespace(tree_cache=tree,waiting_queue=reqs,chunked_req=None)
    runtime.sync_waiters(scheduler)
    return restore,tree,scheduler,pins,released


r=request();restore,tree,scheduler,pins,released=fixture([r])
ticket,status=restore.get(tree,r,r.best_match_node)
check("new restore reserves original credit and starts one job", status==1 and restore.used==300 and len(restore.executor.jobs)==1)
prepared=Prepared();ticket.future.set_result(prepared);ticket.touched_at-=60
restore.reap(tree)
check("valid waiting ticket survives60s without another CRC or pin release", restore.pending[ticket.key] is ticket and len(restore.executor.jobs)==1 and not released and not prepared.plan.done)
check("completed pending retains Host plan but parks GPU credit", ticket.bytes==0 and restore.used==0)
same,status=restore.get(tree,r,r.best_match_node)
check("reuse reacquires original credit before status0", same is ticket and status==0 and restore.used==300 and len(restore.executor.jobs)==1)
restore.reap(tree);restore.get(tree,r,r.best_match_node)
check("repeated scheduler turns do not repeat preparation", len(restore.executor.jobs)==1)
scheduler.waiting_queue=[];runtime.sync_waiters(scheduler);restore.reap(tree)
check("leaving waiting queue releases plan and native pin exactly once", not restore.pending and restore.used==0 and len(released)==1 and prepared.plan.cancels==1)
restore.reap(tree);check("later reap cannot double release",len(released)==1)

r=request();restore,tree,scheduler,pins,released=fixture([r])
ticket,_=restore.get(tree,r,7);scheduler.waiting_queue=[];runtime.sync_waiters(scheduler);restore.reap(tree)
check("running verification retains pin/credit after queue departure",ticket.key in restore.pending and not released and restore.used==300)
ticket.future.set_result(Prepared());restore.reap(tree)
check("departed verification releases only after real future completion",not restore.pending and len(released)==1 and restore.used==0)

r=request();restore,tree,scheduler,pins,released=fixture([r])
old,_=restore.get(tree,r,7);old.future.set_result(Prepared())
restore.frames={"new_frame":next(iter(restore.frames.values()))}
new,_=restore.get(tree,r,7)
check("fresh frame identity retires old ticket and starts a new exact job",new is not old and old.key not in restore.pending and len(released)==1 and len(restore.executor.jobs)==2)
new.future.set_result(Prepared());r.prefix_indices=[1,2];restore.reap(tree)
check("waiting prefix changes are not kept alive blindly",not restore.pending and len(released)==2)

r=request();restore,tree,scheduler,pins,released=fixture([r])
ticket,_=restore.get(tree,r,7);ticket.future.set_exception(RuntimeError("actual CRC error"));restore.reap(tree)
try:restore.get(tree,r,7)
except RuntimeError as exc:check("real CRC failure remains fatal",str(exc)=="actual CRC error")
else:raise AssertionError("CRC failure was hidden")
ticket.touched_at=float("-inf");restore.reap(tree)
check("explicit cancellation still releases failed completed ticket",not restore.pending and restore.used==0 and len(released)==1)

reqs=[request(str(i),anchor=i+10) for i in range(5)]
restore,tree,scheduler,pins,released=fixture(reqs,size=100)
tickets=[restore.get(tree,r,r.best_match_node)[0] for r in reqs[:4]]
check("four real reserved tickets still block fifth",restore.get(tree,reqs[4],14)==(None,1) and restore.used==400)
for ticket in tickets:ticket.future.set_result(Prepared())
restore.reap(tree)
check("four completed parked tickets release only GPU reservations",restore.used==0 and len(restore.pending)==4 and not released)
fifth,_=restore.get(tree,reqs[4],14)
check("parked valid Host jobs no longer exhaust GPU ticket credit",fifth is not None and restore.used==100 and len(restore.pending)==5)
restore.used=950
check("parked ticket cannot bypass byte cap on reacquire",restore.get(tree,reqs[0],10)[1]==1 and tickets[0].bytes==0 and restore.used==950)

r=request();restore,tree,scheduler,pins,released=fixture([r])
ticket,_=restore.get(tree,r,7);prepared=Prepared();ticket.future.set_result(prepared)
restore.pending.pop(ticket.key);restore.active[ticket.key]=ticket
restore.reap(tree)
check("active restore is never parked",ticket.bytes==300 and restore.used==300 and not released)
restore.active.clear();prepared.plan.started=True
done=types.SimpleNamespace(ready=False,query=lambda:done.ready,elapsed_time=lambda end:1.0)
completion=types.SimpleNamespace(start_event=done,finish_event=done)
restore.inflight=[(completion,[],[ticket],{})];restore._rev15_plans=[(done,[prepared])]
restore.reap(tree)
check("inflight DMA pin survives incomplete completion event",restore.used==300 and not released and not prepared.plan.done)
done.ready=True;restore.reap(tree)
check("actual H2D completion closes plan before releasing pin/credit",restore.used==0 and len(released)==1 and prepared.plan.completions==1 and not restore.inflight)




s=types.SimpleNamespace();head=request("head");runtime.head_state(s,head,0)
check("head allows bounded backfill before18s",runtime.head_allows_backfill(s,head,17_999_999_999))
check("head expires at18s",not runtime.head_allows_backfill(s,head,18_000_000_000))
head_events=[];send=lambda *args,**kw:head_events.append((args,kw))
runtime.record_head_drain(s,head,send,18_000_000_000);runtime.record_head_drain(s,head,send,19_000_000_000)
check("drain is latched and emitted once per head attempt",len(head_events)==1 and not runtime.head_allows_backfill(s,head,20_000_000_000))
head2=request("head2");runtime.head_state(s,head2,21_000_000_000)
check("a different exact head resets fairness budget",runtime.head_allows_backfill(s,head2,21_000_000_001))
for i in range(3):runtime.record_backfill(s,head2,request(str(i)),None,21_000_000_002+i)
check("three actually admitted bypasses stop further backfill",not runtime.head_allows_backfill(s,head2,21_000_000_006))
sched=(WORK/"env/sglang/lib/python3.12/site-packages/sglang/srt/managers/scheduler.py").read_text()
check("scheduler keeps ACK/capacity wakeup for draining head",'not head_allows_backfill(self, tp2_head, time.monotonic_ns()))' in sched and 'full_v2_head_backfill_budget' in sched)




# Exercise the actual timing writer and Timing.emit: only two diagnostic
# classes may coalesce. Repetition summaries restore their exact counts.
tp_storage = types.ModuleType('tp2_storage')
sys.modules['tp2_storage'] = tp_storage
timing_path = LAUNCH / 'bench/prefetch_timing/prefetch_timing.py'
timing = load('full_v3_cpu_prefetch_timing', timing_path)
trace_path = Path(temp.name) / 'prefetch-timing.jsonl'
os.environ['OSDI_PREFETCH_TIMING_TRACE'] = str(trace_path)
clock = types.SimpleNamespace(value=2_000_000_000)
timing.time = types.SimpleNamespace(monotonic_ns=lambda: clock.value, time_ns=lambda: clock.value + 1000)
r = request('trace-reader')
fields = dict(queue_head='head-A', verdict='OTHER', position=0, free_native=256, committed=False)
for scan in range(20):
    timing.Timing.emit(r, 'timing_adder_break', **fields)
    timing.Timing.emit(r, 'timing_head_bypass_opportunity', queue_head='head-A', follower='follower-A', position=0, verdict='OTHER', scan=scan)
    clock.value += 1_000_000
for field, value in [('free_native', 512), ('verdict', 'NO_TOKEN'), ('queue_head', 'head-B'), ('committed', True)]:
    fields[field] = value
    timing.Timing.emit(r, 'timing_adder_break', **fields)
for follower in ('follower-B', 'follower-C', 'follower-B'):
    timing.Timing.emit(r, 'timing_head_bypass_opportunity', queue_head='head-B', follower=follower, position=0, verdict='OTHER', scan=30)
for _ in range(2):
    timing.Timing.emit(r, 'timing_adder_break', **fields, error='actual failure')
    timing.Timing.emit(r, 'full_v2_drain_for_head', waited_s=18, admitted_bypasses=3)
    timing.Timing.emit(r, 'timing_backfill_admitted', queue_head='head-B', scan=31)
clock.value += 2_000_000_000
timing.Timing.emit(r, 'timing_adder_break', **fields)
timing.Timing.emit(r, 'timing_adder_break', **fields)
timing.flush_tick_trace(final=True, reason='CPU_contract')
written = [json.loads(line) for line in trace_path.read_text().splitlines()]
census = [row for row in written if row['event'] == 'timing_tick_census'][-1]
raw_counts = Counter(row['event'] for row in written)
reported = Counter()
for row in written:
    if row['event'] == 'timing_tick_repeats':
        reported[row['source_event']] += row['suppressed_count']
check('repeated tick diagnostics are compressed', sum(reported.values()) == 39 and raw_counts['timing_adder_break'] == 8 and raw_counts['timing_head_bypass_opportunity'] == 4)
check('all capacity/verdict/head/commit state changes retain raw rows', all(any(row.get(key) == value and row['event'] == 'timing_adder_break' for row in written) for key, value in [('free_native', 512), ('verdict', 'NO_TOKEN'), ('queue_head', 'head-B'), ('committed', True)]))
check('follower A-B-C-B transitions are not lost', [row['follower'] for row in written if row['event'] == 'timing_head_bypass_opportunity'] == ['follower-A', 'follower-B', 'follower-C', 'follower-B'])
check('errors and required drain/admission rows are never deduplicated', sum(row.get('error') == 'actual failure' for row in written) == 2 and raw_counts['full_v2_drain_for_head'] == raw_counts['timing_backfill_admitted'] == 2)
check('census accounts exactly for raw plus suppressed rows', all(census['observed_counts'][event] == raw_counts[event] + reported[event] for event in census['covered_events']))
check('complete census proves zero pending only after explicit flush', census['complete'] and census['pending_suppressed'] == census['write_errors'] == 0 and census['reported_suppressed_counts'] == census['suppressed_counts'])
check('heartbeat emits coverage before final process exit', any(row['event'] == 'timing_tick_census' and not row['complete'] for row in written))
# The production atexit callback must not append after the CPU fixture is removed.
import atexit
atexit.unregister(timing.flush_tick_trace)
os.environ.pop('OSDI_PREFETCH_TIMING_TRACE', None)
check('CPU contract never imports Torch', 'torch' not in sys.modules)
manifest = json.loads((materialized / 'mounts.json').read_text())
helper = json.loads(env['OSDI_PREFETCH_TIMING_MANIFEST'])
check('actual runtime selects and reseals the changed timing helper', helper['helper_target'] == '/work/worker/launch-sources/bench/prefetch_timing/prefetch_timing.py' and helper['helper_sha256'] == sha256(timing_path.read_bytes()).hexdigest())
check('materialized execution is the changed analysis module', manifest['effective']['analysis/osdi-natural-agent-critical-path-20261124/missing_suffix/execution.py'] == sha256(execution_path.read_bytes()).hexdigest())
result = dict(status='passed', passed=True, check_count=len(checks), checks=checks,
    source_directory=str(SOURCE), source_release_signature=release_signature(),
    cpu_only=True, torch_imported=False, GPU_runs=0,
    rolling_limits=dict(max_extra_s=6.0, max_output_tokens=256, natural_release_threshold_tokens=384),
    scope='necessary actual-function CPU contracts; GPU correctness/performance remain measured by the authorized formal run',
    timing_census=census, materialized_backend_patches_sha256=sha256((materialized / 'backend-patches.json').read_bytes()).hexdigest())
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(result, indent=2) + '\n')
temp.cleanup()
print(json.dumps(dict(status=result['status'], check_count=len(checks), output=str(args.output.resolve())), indent=2))
