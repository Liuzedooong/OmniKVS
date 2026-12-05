"""Full-v5 CPU contracts: actual materialization/functions; never imports Torch."""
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
parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parent.parent / 'source-h20-v10-full-v5')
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
    nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in names]
    check('actual AST function set ' + ','.join(sorted(names)), {n.name for n in nodes} == set(names))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)

@dataclass(frozen=True)
class Handle:
    rid: str
    attempt_id: int = 0

def request(rid='cpu-contract', *, output=100, produced=0, anchor=7, finished=False):
    return types.SimpleNamespace(rid=rid, cache_request_handle=Handle(rid), sampling_params=types.SimpleNamespace(max_new_tokens=output), output_ids=list(range(produced)), prefix_indices=[1], best_match_node=anchor, last_node=1, host_hit_length=256, full_untruncated_fill_ids=list(range(1024)), finished=lambda: finished)
temp = tempfile.TemporaryDirectory(prefix='full-v5-cpu-')
materialized = Path(temp.name) / 'full'
from assemble import materialize, release_signature
from osdi_tp8_geometry import profile_geometry
profile = json.loads((SOURCE / 'config/h20.json').read_text())
_, env = materialize(materialized, 'full', profile, profile_geometry().budget(profile, arm='full'), list(range(64)), 30000)
WORK = materialized / 'work'
LAUNCH = WORK / 'worker/launch-sources'
sys.path.insert(0, str(LAUNCH))
runtime = load('full_v2_runtime', LAUNCH / 'full_v2_runtime.py')
check('Full assembly exports 6.0s and 256 tokens', env['OSDI_ROLLING_MAX_EXTRA_S'] == '6.0' and env['OSDI_ROLLING_MAX_OUTPUT_TOKENS'] == '256')
for key in ('OSDI_ROLLING_MAX_EXTRA_S', 'OSDI_ROLLING_MAX_OUTPUT_TOKENS'):
    os.environ.pop(key, None)
shape = types.SimpleNamespace(missing=256)
prices = {'mapped_extra_s_per_token': 6.0 / (256 * 256)}
fit, detail = runtime.rolling_fit(request(output=256), shape, 88064, prices, running_bs=0)
check('defaults accept exactly 256 tokens at exactly 6s', fit and detail['max_extra_s'] == 6.0 and (detail['max_remaining_output_tokens'] == 256))
check('defaults reject 257 remaining tokens', not runtime.rolling_fit(request(output=257), shape, 88064, prices, running_bs=0)[0])
check('defaults reject cost just over 6s', not runtime.rolling_fit(request(output=256), shape, 88064, {'mapped_extra_s_per_token': prices['mapped_extra_s_per_token'] + 1e-06}, running_bs=0)[0])
check('remaining count uses live output length', runtime.rolling_fit(request(output=400, produced=144), shape, 88064, prices, running_bs=0)[0])
check('unknown prices do not fabricate eligibility', not runtime.rolling_fit(request(), shape, 88064, None, running_bs=0)[0])
check('physical slab calculation remains 88064 tokens', runtime.physical_slab_cap(384 * 2 ** 20, 409600, 256) == 88064)
check('hold remains12 while fairness is6s/1bypass', env['OSDI_HOLD_S'] == env['OSDI_MAX_HOLD_S'] == '12' and env['OSDI_HEAD_MAX_WAIT_S'] == '6' and (env['OSDI_HEAD_MAX_BYPASSES'] == '1'))
for key in ('OSDI_HEAD_MAX_WAIT_S', 'OSDI_HEAD_MAX_BYPASSES'):
    os.environ[key] = env[key]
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
scope = dict(math=math, time=time, PAGE=256, PARTIAL_NATIVE_PAGES=0, resident=resident, partial_native=types.SimpleNamespace(reclaim_for_capacity=forbidden_reclaim), _stage_retry_enabled=False, PENDING={}, OBSERVED_WAITING_QUEUE=types.SimpleNamespace(sample=lambda *a: None), record_peak=lambda batch: None)
actual_functions(execution_path, {'packed', 'drop', 'after_batch', 'try_promote'}, scope)

def fixture(remaining, *, finished=(), next_decode=1, available=32512, missing=32256, ratio=0.098):
    reqs = [request(str(i), output=r, finished=i in finished) for i, r in enumerate(remaining)]
    observation = types.SimpleNamespace(conversion=lambda req, reason, **kw: rows.append(dict(reason=reason, **kw)), decode_batch=lambda n: None)
    obj = dict(id=reqs[0].rid, owner=0, status='compressed', shape=types.SimpleNamespace(missing=missing), observation=observation, decode_steps=0)
    reqs[0]._osdi_host_resident = obj

    def free():
        capacity_calls.append('available')
        return available
    scheduler = types.SimpleNamespace(chunked_req=None, waiting_queue=[], running_batch=types.SimpleNamespace(reqs=reqs, new_tokens_required_next_decode=lambda: next_decode), new_token_ratio_tracker=types.SimpleNamespace(current=ratio), token_to_kv_pool_allocator=types.SimpleNamespace(available_size=free, alloc=forbidden_reclaim), tree_cache=types.SimpleNamespace(full_evictable_size=lambda: 0))
    return (scheduler, reqs[0], obj)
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
    s, r, obj = fixture([left], available=10 ** 9)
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
check('short-owner choice is agreed once across eight ranks', sum((v[0] == 'full_v3_short_rolling_finish' for v in votes)) == 1)
check('private lease remains owned until natural finish', resident.ACTIVE[0] is obj and (not release_calls))
r.finished = lambda: True
scope['after_batch'](s, batch)
check('finished request cannot begin another decode/promotion', obj['decode_steps'] == 4)
host = types.ModuleType('host_execution')
host.drop, host.packed = (scope['drop'], scope['packed'])
sys.modules['host_execution'] = host
cache_path = WORK / 'env/sglang/lib/python3.12/site-packages/sglang/srt/mem_cache/unified_radix_cache.py'
on_release = next((n for n in ast.walk(ast.parse(cache_path.read_text())) if isinstance(n, ast.FunctionDef) and n.name == 'on_release'))
on_release.decorator_list = []
cleanup_calls = []
release_scope = {'Req': object}
exec(compile(ast.Module(body=[on_release], type_ignores=[]), str(cache_path), 'exec'), release_scope)
tree = types.SimpleNamespace(_components_tuple=[types.SimpleNamespace(cleanup_after_caching_req=lambda req, **kw: cleanup_calls.append(kw))])
release_scope['on_release'](tree, r, inserted=False)
scope['drop'](r)
check('actual cache on_release invokes drop exactly once and clears private owner', release_calls == ['released'] and (not resident.ACTIVE) and (obj['status'] == 'released') and (r._osdi_host_resident is None))
check('actual cache release still cleans its components', cleanup_calls == [{'is_finished': True}])
check('natural release emits its original terminal evidence', rows[-1]['event'] == 'missing_suffix_released' and (not rows[-1]['published']))
scope['try_promote'] = original_promote
s, r, obj = fixture([256])
resident.ACTIVE = {0: obj}
tp.gather = lambda site, identity, local: (local,) * 7 + (not local,)
try:
    scope['after_batch'](s, types.SimpleNamespace(reqs=[r], forward_mode=batch.forward_mode))
except RuntimeError as exc:
    check('TP decision mismatch stops before any divergent promotion', 'disagrees' in str(exc) and obj['decode_steps'] == 0)
else:
    raise AssertionError('TP disagreement was not detected')
tp.gather = gather
v9_path = WORK / 'rev15/backend-a3/experimental/rev9_async_host.py'
v15_path = WORK / 'rev15/backend-a3/experimental/rev15_restore.py'
v9_ast = ast.parse(v9_path.read_text())
v15_ast = ast.parse(v15_path.read_text())
native_ast = next((n for n in v9_ast.body if isinstance(n, ast.ClassDef) and n.name == 'Restore'))
candidate_ast = next((n for n in ast.walk(v15_ast) if isinstance(n, ast.ClassDef) and n.name == 'Restore'))

class NotReady(RuntimeError):
    pass

class QueueFull(RuntimeError):
    pass

class PermanentRestoreOversize(RuntimeError):
    pass

class Plan:

    def __init__(self):
        self.started = False
        self.done = False
        self.cancels = 0
        self.completions = 0

    def cancel_before_dma(self):
        if self.started:
            raise RuntimeError('DMA still active')
        self.done = True
        self.cancels += 1

    def complete_dma(self, event):
        assert event.query()
        self.done = True
        self.completions += 1

class Prepared(dict):

    def __init__(self):
        super().__init__()
        self.plan = Plan()
        self.finalized = 0
        self.guard = types.SimpleNamespace(finalize=self.finalize)

    def finalize(self):
        self.finalized += 1

@dataclass
class Preparation:
    key: tuple
    anchor: int
    pin: object
    future: object
    bytes: int
    touched_at: float
events = []

def emit(**row):
    events.append(row)
worker_stub = types.ModuleType('rev15_cpu_workers')
worker_stub.QueueFull = QueueFull
sys.modules[worker_stub.__name__] = worker_stub
namespace = dict(time=time, trace=emit, MODE='GG', NotReady=NotReady, QueueFull=QueueFull, PermanentRestoreOversize=PermanentRestoreOversize, _Prepared=Prepared, config=types.SimpleNamespace(mode='GG'), gpu_credit_bytes=1000, oversize_waves=True, window_bytes=128, v9=types.SimpleNamespace(Preparation=Preparation, RESTORE_CREDITS=4, trace=emit))
native_methods = [n for n in native_ast.body if isinstance(n, ast.FunctionDef) and n.name in {'reap', 'release'}]
candidate_methods = [n for n in candidate_ast.body if isinstance(n, ast.FunctionDef) and n.name in {'get', 'reap', 'release'}]
classes = [ast.ClassDef(name='Native', bases=[], keywords=[], body=native_methods, decorator_list=[]), ast.ClassDef(name='Candidate', bases=[ast.Name(id='Native', ctx=ast.Load())], keywords=[], body=candidate_methods, decorator_list=[])]
exec(compile(ast.fix_missing_locations(ast.Module(body=classes, type_ignores=[])), 'actual_restore_methods', 'exec'), namespace)

class Executor:

    def __init__(self):
        self.jobs = []

    def submit(self, fn, *args, **kwargs):
        future = Future()
        self.jobs.append((future, args, kwargs))
        return future

def fixture(reqs, size=300):
    restore = namespace['Candidate']()
    restore.pending = {}
    restore.active = {}
    restore.inflight = []
    restore._rev15_plans = []
    restore.used = restore.peak = 0
    restore.executor = Executor()
    restore.prepare = lambda *a, **k: None
    restore.frames = {'frame0': (None, types.SimpleNamespace(code=1, raw_bytes=size, host=[types.SimpleNamespace(numel=lambda: size)]), 0)}
    restore.collect = lambda tree, anchor: dict(restore.frames)
    pins = []
    released = []

    def pin(anchor):
        token = (anchor, len(pins))
        pins.append(token)
        return types.SimpleNamespace(to_dec_params=lambda: token)
    tree = types.SimpleNamespace(inc_host_lock_ref=pin, dec_host_lock_ref=lambda anchor, token: released.append(token), cache_controller=types.SimpleNamespace(l2_transfer_engine=types.SimpleNamespace(rev9_restore=restore)))
    scheduler = types.SimpleNamespace(tree_cache=tree, waiting_queue=reqs, chunked_req=None)
    runtime.sync_waiters(scheduler)
    return (restore, tree, scheduler, pins, released)
r = request()
restore, tree, scheduler, pins, released = fixture([r])
ticket, status = restore.get(tree, r, r.best_match_node)
check('new restore reserves original credit and starts one job', status == 1 and restore.used == 300 and (len(restore.executor.jobs) == 1))
prepared = Prepared()
ticket.future.set_result(prepared)
ticket.touched_at -= 60
restore.reap(tree)
check('valid waiting ticket survives60s without another CRC or pin release', restore.pending[ticket.key] is ticket and len(restore.executor.jobs) == 1 and (not released) and (not prepared.plan.done))
check('completed pending retains Host plan but parks GPU credit', ticket.bytes == 0 and restore.used == 0)
same, status = restore.get(tree, r, r.best_match_node)
check('reuse reacquires original credit before status0', same is ticket and status == 0 and (restore.used == 300) and (len(restore.executor.jobs) == 1))
restore.reap(tree)
restore.get(tree, r, r.best_match_node)
check('repeated scheduler turns do not repeat preparation', len(restore.executor.jobs) == 1)
scheduler.waiting_queue = []
runtime.sync_waiters(scheduler)
restore.reap(tree)
check('leaving waiting queue releases plan and native pin exactly once', not restore.pending and restore.used == 0 and (len(released) == 1) and (prepared.plan.cancels == 1))
restore.reap(tree)
check('later reap cannot double release', len(released) == 1)
r = request()
restore, tree, scheduler, pins, released = fixture([r])
ticket, _ = restore.get(tree, r, 7)
scheduler.waiting_queue = []
runtime.sync_waiters(scheduler)
restore.reap(tree)
check('running verification retains pin/credit after queue departure', ticket.key in restore.pending and (not released) and (restore.used == 300))
ticket.future.set_result(Prepared())
restore.reap(tree)
check('departed verification releases only after real future completion', not restore.pending and len(released) == 1 and (restore.used == 0))
r = request()
restore, tree, scheduler, pins, released = fixture([r])
old, _ = restore.get(tree, r, 7)
old.future.set_result(Prepared())
restore.frames = {'new_frame': next(iter(restore.frames.values()))}
new, _ = restore.get(tree, r, 7)
check('fresh frame identity retires old ticket and starts a new exact job', new is not old and old.key not in restore.pending and (len(released) == 1) and (len(restore.executor.jobs) == 2))
new.future.set_result(Prepared())
r.prefix_indices = [1, 2]
restore.reap(tree)
check('waiting prefix changes are not kept alive blindly', not restore.pending and len(released) == 2)
r = request()
restore, tree, scheduler, pins, released = fixture([r])
ticket, _ = restore.get(tree, r, 7)
ticket.future.set_exception(RuntimeError('actual CRC error'))
restore.reap(tree)
try:
    restore.get(tree, r, 7)
except RuntimeError as exc:
    check('real CRC failure remains fatal', str(exc) == 'actual CRC error')
else:
    raise AssertionError('CRC failure was hidden')
ticket.touched_at = float('-inf')
restore.reap(tree)
check('explicit cancellation still releases failed completed ticket', not restore.pending and restore.used == 0 and (len(released) == 1))
reqs = [request(str(i), anchor=i + 10) for i in range(5)]
restore, tree, scheduler, pins, released = fixture(reqs, size=100)
tickets = [restore.get(tree, r, r.best_match_node)[0] for r in reqs[:4]]
check('four real reserved tickets still block fifth', restore.get(tree, reqs[4], 14) == (None, 1) and restore.used == 400)
for ticket in tickets:
    ticket.future.set_result(Prepared())
restore.reap(tree)
check('four completed parked tickets release only GPU reservations', restore.used == 0 and len(restore.pending) == 4 and (not released))
fifth, _ = restore.get(tree, reqs[4], 14)
check('parked valid Host jobs no longer exhaust GPU ticket credit', fifth is not None and restore.used == 100 and (len(restore.pending) == 5))
restore.used = 950
check('parked ticket cannot bypass byte cap on reacquire', restore.get(tree, reqs[0], 10)[1] == 1 and tickets[0].bytes == 0 and (restore.used == 950))
r = request()
restore, tree, scheduler, pins, released = fixture([r])
ticket, _ = restore.get(tree, r, 7)
prepared = Prepared()
ticket.future.set_result(prepared)
restore.pending.pop(ticket.key)
restore.active[ticket.key] = ticket
restore.reap(tree)
check('active restore is never parked', ticket.bytes == 300 and restore.used == 300 and (not released))
restore.active.clear()
prepared.plan.started = True
done = types.SimpleNamespace(ready=False, query=lambda: done.ready, elapsed_time=lambda end: 1.0)
completion = types.SimpleNamespace(start_event=done, finish_event=done)
restore.inflight = [(completion, [], [ticket], {})]
restore._rev15_plans = [(done, [prepared])]
restore.reap(tree)
check('inflight DMA pin survives incomplete completion event', restore.used == 300 and (not released) and (not prepared.plan.done))
done.ready = True
restore.reap(tree)
check('actual H2D completion closes plan before releasing pin/credit', restore.used == 0 and len(released) == 1 and (prepared.plan.completions == 1) and (not restore.inflight))
s = types.SimpleNamespace(tree_cache=types.SimpleNamespace())
head = request('head')
runtime.head_state(s, head, 0)
check('head allows bounded backfill before6s', runtime.head_allows_backfill(s, head, 5999999999))
check('head expires at6s', not runtime.head_allows_backfill(s, head, 6000000000))
head_events = []
send = lambda *args, **kw: head_events.append((args, kw))
runtime.record_head_drain(s, head, send, 6000000000)
runtime.record_head_drain(s, head, send, 7000000000)
check('drain is latched and emitted once per head attempt', len(head_events) == 1 and (not runtime.head_allows_backfill(s, head, 8000000000)))
head2 = request('head2')
runtime.head_state(s, head2, 9000000000)
check('a different exact head resets fairness budget', runtime.head_allows_backfill(s, head2, 9000000001))
for i in range(1):
    runtime.record_backfill(s, head2, request(str(i)), None, 9000000002 + i)
check('one actually admitted bypass stop further backfill', not runtime.head_allows_backfill(s, head2, 9000000006))
sched = (WORK / 'env/sglang/lib/python3.12/site-packages/sglang/srt/managers/scheduler.py').read_text()
check('scheduler keeps ACK/capacity wakeup for draining head', 'not head_allows_backfill(self, tp2_head, time.monotonic_ns()))' in sched and 'full_v2_head_backfill_budget' in sched)
tp_storage = types.ModuleType('tp2_storage')
sys.modules['tp2_storage'] = tp_storage
timing_path = LAUNCH / 'bench/prefetch_timing/prefetch_timing.py'
timing = load('full_v3_cpu_prefetch_timing', timing_path)
trace_path = Path(temp.name) / 'prefetch-timing.jsonl'
os.environ['OSDI_PREFETCH_TIMING_TRACE'] = str(trace_path)
clock = types.SimpleNamespace(value=6000000000)
timing.time = types.SimpleNamespace(monotonic_ns=lambda: clock.value, time_ns=lambda: clock.value + 1000)
r = request('trace-reader')
fields = dict(queue_head='head-A', verdict='OTHER', position=0, free_native=256, committed=False)
for scan in range(20):
    timing.Timing.emit(r, 'timing_adder_break', **fields)
    timing.Timing.emit(r, 'timing_head_bypass_opportunity', queue_head='head-A', follower='follower-A', position=0, verdict='OTHER', scan=scan)
    clock.value += 1000000
for field, value in [('free_native', 512), ('verdict', 'NO_TOKEN'), ('queue_head', 'head-B'), ('committed', True)]:
    fields[field] = value
    timing.Timing.emit(r, 'timing_adder_break', **fields)
for follower in ('follower-B', 'follower-C', 'follower-B'):
    timing.Timing.emit(r, 'timing_head_bypass_opportunity', queue_head='head-B', follower=follower, position=0, verdict='OTHER', scan=30)
for _ in range(2):
    timing.Timing.emit(r, 'timing_adder_break', **fields, error='actual failure')
    timing.Timing.emit(r, 'full_v2_drain_for_head', waited_s=18, admitted_bypasses=3)
    timing.Timing.emit(r, 'timing_backfill_admitted', queue_head='head-B', scan=31)
clock.value += 2000000000
timing.Timing.emit(r, 'timing_adder_break', **fields)
timing.Timing.emit(r, 'timing_adder_break', **fields)
timing.flush_tick_trace(final=True, reason='CPU_contract')
written = [json.loads(line) for line in trace_path.read_text().splitlines()]
census = [row for row in written if row['event'] == 'timing_tick_census'][-1]
raw_counts = Counter((row['event'] for row in written))
reported = Counter()
for row in written:
    if row['event'] == 'timing_tick_repeats':
        reported[row['source_event']] += row['suppressed_count']
check('repeated tick diagnostics are compressed', sum(reported.values()) == 39 and raw_counts['timing_adder_break'] == 8 and (raw_counts['timing_head_bypass_opportunity'] == 4))
check('all capacity/verdict/head/commit state changes retain raw rows', all((any((row.get(key) == value and row['event'] == 'timing_adder_break' for row in written)) for key, value in [('free_native', 512), ('verdict', 'NO_TOKEN'), ('queue_head', 'head-B'), ('committed', True)])))
check('follower A-B-C-B transitions are not lost', [row['follower'] for row in written if row['event'] == 'timing_head_bypass_opportunity'] == ['follower-A', 'follower-B', 'follower-C', 'follower-B'])
check('errors and required drain/admission rows are never deduplicated', sum((row.get('error') == 'actual failure' for row in written)) == 2 and raw_counts['full_v2_drain_for_head'] == raw_counts['timing_backfill_admitted'] == 2)
check('census accounts exactly for raw plus suppressed rows', all((census['observed_counts'][event] == raw_counts[event] + reported[event] for event in census['covered_events'])))
check('complete census proves zero pending only after explicit flush', census['complete'] and census['pending_suppressed'] == census['write_errors'] == 0 and (census['reported_suppressed_counts'] == census['suppressed_counts']))
check('heartbeat emits coverage before final process exit', any((row['event'] == 'timing_tick_census' and (not row['complete']) for row in written)))
import atexit
atexit.unregister(timing.flush_tick_trace)
os.environ.pop('OSDI_PREFETCH_TIMING_TRACE', None)
# Full-v4 contracts, appended to the existing v3 actual-function suite.
check('Full-v5 restores early prefetch', env['OSDI_PREFETCH_TIMING'] == 'early')
for arm, expected in [('raw', 'late'), ('naive', 'early'), ('strong-gg', 'early')]:
    check('baseline prefetch unchanged: ' + arm,
          json.loads((SOURCE/'runtime/arms'/arm/'environment.json').read_text())['OSDI_PREFETCH_TIMING'] == expected)

# Graph-aware gate: use the real predicate and the real materialized caller.
graph_prices = {'mapped_extra_s_per_token': 6.0/(256*256)}
for bs in (0, 1):
    ok, bill = runtime.rolling_fit(request(output=256), types.SimpleNamespace(missing=256), 88064, graph_prices, running_bs=bs)
    check('captured graph boundary b=' + str(bs+1), ok and bill['graph_preserved'] and bill['estimated_extra_s'] == 6.0)
ok, bill = runtime.rolling_fit(request(output=256), types.SimpleNamespace(missing=256), 88064, graph_prices, running_bs=2)
check('b3 excludes full-length eager rolling', not ok and bill['reason'] == 'eager_graph_break_cost' and bill['batch_extra_s'] > 2.5)
for left, expected in [(9, True), (10, False)]:
    ok, bill = runtime.rolling_fit(request(output=left), types.SimpleNamespace(missing=10), 88064,
        {'mapped_extra_s_per_token': .001}, running_bs=2)
    check('eager amplified batch cost boundary: ' + str(left), ok is expected and math.isclose(bill['wall_extra_s'], left*.085))
os.environ['OSDI_ROLLING_MAX_BATCH_EXTRA_S'] = '4.5'
for left, expected in [(15, True), (16, False)]:
    ok, bill = runtime.rolling_fit(request(output=left), types.SimpleNamespace(missing=1), 88064,
        {'mapped_extra_s_per_token': .025}, running_bs=2)
    check('eager wall cost boundary: ' + str(left), ok is expected and math.isclose(bill['wall_extra_s'], left*.1))
os.environ.pop('OSDI_ROLLING_MAX_BATCH_EXTRA_S')
os.environ['OSDI_NATIVE_DECODE_PAGE_BATCHES'] = '1, 2, 3'
check('configured graph batch set is parsed', runtime.rolling_fit(request(output=256), types.SimpleNamespace(missing=256), 88064, graph_prices, running_bs=2)[0])
os.environ.pop('OSDI_NATIVE_DECODE_PAGE_BATCHES')
rolling_rows = []
ceiling_scope = dict(WAIT_PRICES=graph_prices, slab_rolling_max_tokens=lambda:88064,
    reject_once=lambda req, reason, emit, **detail: rolling_rows.append(dict(reason=reason, **detail)))
actual_functions(LAUNCH/'ceiling_guard.py', {'allow_rolling_shape'}, ceiling_scope)
adder = types.SimpleNamespace(running_batch=types.SimpleNamespace(reqs=[request('live'), request('done', finished=True)]))
gate_req = request('new', output=256)
check('actual rolling caller excludes finished rows before its TP vote', ceiling_scope['allow_rolling_shape'](adder, gate_req,
      types.SimpleNamespace(head=0, missing=256), lambda *a,**k:None))
check('actual running count enters original full_tp agreement', votes[-2][0] == 'full_v4_rolling_running_bs' and votes[-2][2] == 1)
tp.gather = lambda site, identity, local: (local,) * 7 + ((local + 1) if site == 'full_v4_rolling_running_bs' else local,)
try:
    ceiling_scope['allow_rolling_shape'](adder, gate_req, types.SimpleNamespace(head=0, missing=256), lambda *a,**k:None)
except RuntimeError as exc:
    check('asymmetric eight-rank running count is rejected before route selection', 'disagrees' in str(exc))
else:
    raise AssertionError('asymmetric graph batch was accepted')
tp.gather = gather

# Hot head decisions only use a real native budget result for this attempt.
def blocked_head(cached=16384):
    head = request('hot', output=100)
    head.prefix_indices = list(range(cached)); head.host_hit_length = 0
    head.full_untruncated_fill_ids = list(range(cached+512))
    head._full_v4_native_budget = ((head.cache_request_handle, len(head.prefix_indices),
        head.host_hit_length, len(head.full_untruncated_fill_ids)), False)
    restore = types.SimpleNamespace(pending={})
    tree = types.SimpleNamespace(ongoing_prefetch={}, storage_prefetch_retries=None,
        cache_controller=types.SimpleNamespace(l2_transfer_engine=types.SimpleNamespace(rev9_restore=restore)))
    scheduler = types.SimpleNamespace(tree_cache=tree)
    runtime.head_state(scheduler, head, 0)
    return scheduler, head, restore

s, head, restore = blocked_head()
check('hot head waiting only on KV forbids its first bypass immediately', not runtime.head_allows_backfill(s, head, 1) and runtime.head_state(s, head, 1)['bypasses'] == 0)
drain_events=[]
runtime.record_head_drain(s, head, lambda *a,**k:drain_events.append(k), 1)
check('zero-bypass hot drain carries its actual KV and I/O evidence', drain_events[0]['waiting_gpu_kv'] and not drain_events[0]['io_pending'] and drain_events[0]['admitted_bypasses'] == 0)
s, head, restore = blocked_head(16383)
check('cache threshold below16384 permits real I/O bubble policy', runtime.head_allows_backfill(s, head, 1))
s, head, restore = blocked_head()
head._full_v4_native_budget = (head._full_v4_native_budget[0], True)
check('a hot hit alone is not a KV denial', runtime.head_allows_backfill(s, head, 1))
s, head, restore = blocked_head()
s.tree_cache.ongoing_prefetch[head.cache_request_handle] = object()
check('genuine current-attempt SSD operation permits bounded bypass', runtime.head_allows_backfill(s, head, 1))
s.tree_cache.ongoing_prefetch.clear()
future=Future()
ticket=types.SimpleNamespace(future=future, touched_at=0, bytes=0, full_v2_match=runtime.match_signature(head))
restore.pending[('hot', 7, (), head.cache_request_handle)] = ticket
check('genuine unfinished CPU preparation permits bounded bypass', runtime.head_allows_backfill(s, head, 1))
future.set_result(object())
head.prefix_indices=[];head.full_untruncated_fill_ids=list(range(1024));ticket.full_v2_match=runtime.match_signature(head)
head._full_v4_native_budget=((head.cache_request_handle,0,0,1024),False)
for charge in (0,300):
    ticket.bytes=charge
    check('ready Host ticket forces zero bypass even without16k hit; charge=' + str(charge),
          not runtime.head_allows_backfill(s,head,1) and runtime.head_wait_detail(s,head)['ready_ticket'])
head.cache_request_handle=Handle('hot', 1)
head._full_v4_native_budget=((head.cache_request_handle,0,0,1024),False)
check('old-attempt parked ticket cannot make a new request hot', runtime.head_allows_backfill(s,head,1))
os.environ['OSDI_HEAD_MAX_BYPASSES']='0'
check('configured zero bypass is valid', not runtime.head_allows_backfill(s,head,1))
os.environ['OSDI_HEAD_MAX_BYPASSES']='1'
os.environ['OSDI_HEAD_MAX_WAIT_S']='1'
s._full_v2_head_state=None;runtime.head_state(s,head,0)
check('configured one-second wait lower boundary is valid', runtime.head_allows_backfill(s,head,999999999) and not runtime.head_allows_backfill(s,head,1000000000))
os.environ['OSDI_HEAD_MAX_WAIT_S']='6'

follower=request('generic-follower', output=512)
follower.prefix_indices=list(range(16384));follower.host_hit_length=0
follower.full_untruncated_fill_ids=list(range(49152))
check('all three follower upper bounds are inclusive', runtime.follower_fit(follower)[0])
follower.prefix_indices.pop()
check('32769 uncached follower tokens are rejected', not runtime.follower_fit(follower)[0])
follower.prefix_indices.append(0);follower.full_untruncated_fill_ids.append(0)
follower.prefix_indices.append(0)
check('49153 total follower input tokens are rejected even with cached prefix', not runtime.follower_fit(follower)[0])
follower.full_untruncated_fill_ids.pop();follower.sampling_params.max_new_tokens=513
check('513 remaining follower outputs are rejected', not runtime.follower_fit(follower)[0])
follower.output_ids=[0]
check('follower output cap uses remaining allowance', runtime.follower_fit(follower)[0])
check('follower size vote occurs after actual match and before native add_one_req',
      sched.index('req.init_next_round_input(self.tree_cache)') < sched.index('full_v4_follower_limits') < sched.index('res = adder.add_one_req('))
check('native capacity marker is in actual osdi_observe_native branch', '_full_v4_native_budget' in (WORK/'env/sglang/lib/python3.12/site-packages/sglang/srt/managers/schedule_policy.py').read_text())

# Original TP8 late frontier/backfill and inherited-ticket paths, including
# disagreement. The true unanimous/uniform functions reduce eight CPU votes.
os.environ['OSDI_TP_STORAGE_SIZE']='8'
storage = load('tp2_storage', LAUNCH/'tp2-storage/helper/tp2_storage.py')
vote_sites=[]
vote_disagree={'value':False}
def storage_votes(tree, site, identity, value):
    values=[value]*8
    if vote_disagree['value']:
        values[-1]=1-int(bool(value))
    vote_sites.append((site,identity,values))
    return min(values),max(values)
storage._votes=storage_votes
storage.rank=lambda controller=None:dict(tp_rank=0,tp_size=8)
timing.tp_storage=storage
late=timing.Timing('late', policy='fcfs',priority=False,tp=8,pp=1,disagg='null',storage=True,
                   buffer_pipeline=None,hold_mode='off',pool_mode='on')
issued=[]
late_tree=types.SimpleNamespace(tp_world_size=8,ongoing_prefetch={},storage_prefetch_retries=None)
late_scheduler=types.SimpleNamespace(tree_cache=late_tree,waiting_queue=[],_prefetch_kvcache=lambda req:issued.append(req.rid),_osdi_continue_result='continue')
late_adder=types.SimpleNamespace(budget_state=lambda:'continue',can_run_list=[],rem_input_tokens=16384,rem_chunk_tokens=4096,rem_mamba_slots=1)
lr=request('late-frontier')
late.enqueue(late_scheduler,lr)
check('late enqueue does not issue speculative tail prefetch', not issued)
check('outside two-entry frontier cannot issue without backfill', not late.candidate(late_scheduler,lr,2,late_adder,0,False) and not issued)
vote_disagree['value']=True
check('one unready rank rejects frontier issue for all eight ranks', not late.candidate(late_scheduler,lr,1,late_adder,0,False) and not issued)
vote_disagree['value']=False
check('frontier issue uses original unanimous path', late.candidate(late_scheduler,lr,1,late_adder,0,False) and issued == ['late-frontier'] and vote_sites[-1][0]=='prefetch_timing_budget')
late.candidate(late_scheduler,lr,1,late_adder,0,False)
check('repeated frontier scan does not issue twice', issued == ['late-frontier'])
br=request('late-backfill')
late.enqueue(late_scheduler,br)
check('authorized backfill beyond frontier uses original TP budget vote', late.candidate(late_scheduler,br,3,late_adder,0,False,backfill=True) and issued[-1]=='late-backfill' and vote_sites[-1][0]=='prefetch_timing_budget')
late_tree.ongoing_prefetch[lr.cache_request_handle]=types.SimpleNamespace(operation=types.SimpleNamespace(id=3))
late.enqueue(late_scheduler,lr,is_retracted=True)
check('late retraction retains existing native operation through original uniform vote', late.state(lr)['issued'] and vote_sites[-1][0]=='prefetch_timing_inherited')
vote_disagree['value']=True
try:
    late.enqueue(late_scheduler,lr,is_retracted=True)
except RuntimeError as exc:
    check('asymmetric late inherited ownership is rejected', 'asymmetric' in str(exc))
else:
    raise AssertionError('late inherited divergence accepted')
check('asymmetric follower vote returns a common false', not storage.unanimous(late_tree,'full_v4_follower_limits',('generic',0),True))
check('asymmetric hot head vote returns a common false', not storage.unanimous(late_tree,'full_v2_head_backfill_budget',('head',0),True))
vote_disagree['value']=False


# Execute the real after-probe branch, not a second version of the policy.
s,head,restore=blocked_head()
s.tree_cache.tp_world_size=8
actual_drain=[]
s._osdi_prefetch_timing=types.SimpleNamespace(emit=lambda *a,**k:actual_drain.append(k))
node=next(n for n in ast.walk(ast.parse(sched)) if isinstance(n,ast.If) and any(
    isinstance(x,ast.Constant) and x.value=='full_v4_head_after_probe_budget' for x in ast.walk(n))
    and 'timing_position == 0' in ast.unparse(n.test))
probe_scope=dict(self=s,enable_tp2_bypass=True,timing_position=0,req=head,adder=types.SimpleNamespace(can_run_list=[]),
    tp2_head=head,tp2_head_handle=head.cache_request_handle,tp2_unanimous=storage.unanimous,
    head_state=runtime.head_state,head_allows_backfill=runtime.head_allows_backfill,record_head_drain=runtime.record_head_drain)
exec(compile(ast.Module(body=[node],type_ignores=[]),'actual_after_probe','exec'),probe_scope)
check('actual first denied hot-head probe immediately latches zero-bypass drain',
      len(actual_drain)==1 and actual_drain[0]['admitted_bypasses']==0 and s._full_v2_head_state['draining'])

# Buffered output and explicit final lifecycle use the actual materialized
# emit_snapshot hook. A physical snapshot alone cannot finalize serving work.
import full_v4_trace_io as trace_io
sys.modules['prefetch_timing']=timing
os.environ['OSDI_PREFETCH_TIMING_TRACE']=str(trace_path)
timing._TICK_COMPLETE=False
clock.value=timing._TICK_LAST_FLUSH_NS+4999999999
before_size=trace_path.stat().st_size
timing.tick_trace_heartbeat()
check('tick heartbeat does not flush before five seconds',trace_path.stat().st_size==before_size)
clock.value+=1
timing.tick_trace_heartbeat()
check('tick heartbeat flushes at five seconds',trace_path.stat().st_size>before_size)
buffer_path=Path(temp.name)/'persistent-buffer.jsonl'
trace_io.append(buffer_path,b'{"n":1}\n')
buffer_key=(os.getpid(),str(buffer_path));stream=trace_io._FILES[buffer_key]
trace_io.append(buffer_path,b'{"n":2}\n')
check('append reuses one persistent buffered stream',trace_io._FILES[buffer_key] is stream and buffer_path.stat().st_size==0)
trace_io.flush(buffer_path,durable=True,close=True)
check('durable close writes all complete buffered rows',buffer_path.read_bytes()==b'{"n":1}\n{"n":2}\n' and buffer_key not in trace_io._FILES)
trace_io.append(buffer_path,b'{"n":3}\n')
check('later append reopens a closed buffer',trace_io._FILES[buffer_key] is not stream)
trace_io.flush(buffer_path,durable=True,close=True)
check('buffer reopen preserves original rows',buffer_path.read_bytes().endswith(b'{"n":3}\n'))
from evidence import DRAIN
physical=dict(event='rev15_quiescence',mode='GG',tp_rank=0,tp_size=8,pid=os.getpid(),time_unix=time.time(),
              components={name:dict(known=True,applicable=True,count=0) for name in DRAIN})
drain_scheduler=types.SimpleNamespace(waiting_queue=[],chunked_req=None,running_batch=types.SimpleNamespace(reqs=[]),last_batch=None,cur_batch=None)
drain_tree=types.SimpleNamespace(_full_v4_scheduler=drain_scheduler)
check('clean physical drain accepts only empty serving state',runtime.clean_timing_drain(drain_tree,physical))
drain_scheduler.running_batch.reqs=[request('still-decoding')]
check('pipeline quiescence during active decode cannot finalize timing',not runtime.clean_timing_drain(drain_tree,physical))
drain_scheduler.running_batch.reqs=[]
physical['components']['cpu_jobs_pending']['count']=1
check('real outstanding CPU job prevents final timing census',not runtime.clean_timing_drain(drain_tree,physical))
physical['components']['cpu_jobs_pending']['count']=0
physical['components']['ssd_prefetch_inflight']['known']=False
check('unknown physical state cannot establish final coverage',not runtime.clean_timing_drain(drain_tree,physical))
physical['components']['ssd_prefetch_inflight']['known']=True
snapshot_scope=dict(os=os,json=json,time=time,snapshot=lambda tree,mode:dict(physical))
actual_functions(WORK/'rev15/backend-a3/experimental/rev15_observability.py',{'emit_snapshot'},snapshot_scope)
os.environ['REV15_QUIESCENCE_PATH']=str(Path(temp.name)/'quiescence.jsonl')
timing.Timing.emit(request('last-before-drain'),'timing_adder_break',queue_head='head-final',verdict='NO_TOKEN')
timing.Timing.emit(request('last-before-drain'),'timing_adder_break',queue_head='head-final',verdict='NO_TOKEN')
clock.value+=1000
snapshot_scope['emit_snapshot'](drain_tree,'GG')
final_rows=[json.loads(line) for line in trace_path.read_text().splitlines()]
final_tick=final_rows[-1]
check('actual physical snapshot emits a final complete pending0 shutdown census', final_tick['event']=='timing_tick_census' and final_tick['complete'] and final_tick['reason']=='shutdown' and final_tick['pending_suppressed']==0 and final_tick['write_errors']==0)
check('final census identifies current PID last event and durable buffer commit',final_tick['pid']==os.getpid() and final_tick['trace_sequence']==timing._TRACE_SEQUENCE and final_tick['last_event_monotonic_ns']==timing._TRACE_LAST_EVENT_NS and final_tick['buffer_commit']=='flush+fsync+close')
timing.Timing.emit(request('later-activity'),'timing_enqueue',policy='late')
reopened=[json.loads(line) for line in trace_path.read_text().splitlines()][-1]
check('new activity visibly invalidates old final coverage before its buffered row',reopened['event']=='timing_tick_census' and not reopened['complete'] and reopened['reason']=='activity_resumed')
snapshot_scope['emit_snapshot'](drain_tree,'GG')
final_tick=[json.loads(line) for line in trace_path.read_text().splitlines()][-1]
check('next clean drain covers the later event with a newer final sequence',final_tick['complete'] and final_tick['trace_sequence']==timing._TRACE_SEQUENCE and final_tick['trace_sequence']>reopened['trace_sequence'])
check('scheduler graceful shutdown has an explicit non-atexit final flush', 'scheduler.release_host_resources()\n                from prefetch_timing import flush_tick_trace' in sched and 'flush_tick_trace(final=True, reason="shutdown")' in sched)
os.environ.pop('OSDI_PREFETCH_TIMING_TRACE',None)
os.environ.pop('REV15_QUIESCENCE_PATH',None)

# Reuse the repository's existing four-component ACK fixture, through both
# actual Host writers and the unchanged logical reader/ACK validator.
import threading
host_path=Path(temp.name)/'host-compression.jsonl'
os.environ['REV15_TRACE']=str(host_path)
host_trace=load('full_v2_trace',LAUNCH/'full_v2_trace.py')
profile_stub=types.ModuleType('round3_profile');profile_stub.stamp=lambda:0;profile_stub.record=lambda *a:None
sys.modules['round3_profile']=profile_stub
host_writers=[]
for name in ('rev3_host_compressed_pool','rev15_observability'):
    ws=dict(os=os,json=json,time=time,threading=threading,_TRACE=str(host_path),_TRACE_LOCK=threading.Lock(),_TRACE_FILES={})
    actual_functions(WORK/'rev15/backend-a3/experimental'/(name+'.py'),{'trace'},ws)
    host_writers.append(ws['trace'])
original=[]
def ack_row(event,stamp,**fields):
    original.append(dict(event=event,time_unix=stamp,pid=os.getpid(),**fields))
owner=dict(action_attempt_id=1,intent_id=1,node_id=2,route='default',frames=4,staging_bytes=64)
ack_row('rev9_backup_submitted',1,sequence=0)
ack_row('osdi_placement_ticket_owners',2,sequence=0,owners=[owner])
for i,component in enumerate(('k','v','temporal','conv')):
    fields=dict(sequence=0,frame_key=[os.getpid(),i],frame_generation=0,component=component,raw_bytes=64,staging_bytes=16,
                **{k:owner[k] for k in ('action_attempt_id','intent_id','node_id','route')})
    for event,stamp in [('rev15_frame_enqueued',3),('rev15_frame_captured',4),('rev15_frame_sealed',5)]:
        ack_row(event,stamp,**fields)
ack_row('rev15_ticket_capture_complete',5,sequence=0,frames=4)
ack_row('rev15_ticket_seal_complete',6,sequence=0,frames=4)
ack_row('rev15_native_write_ack',7,ack_id=2)
for i,row in enumerate(original):
    host_writers[i%2](**row)
host_trace.flush(force=True,reason='CPU_contract',durable=True)
from full_v2_trace_format import expand_events
from ack_witnesses import ack_witnesses
host_raw=[json.loads(line) for line in host_path.read_text().splitlines()]
host_expanded=list(expand_events(host_raw))
original_ack=ack_witnesses(original)
check('original repository four-component fixture is a closed ACK witness',original_ack['pass_'])
check('buffered actual Host writers retain exact ACK outcome',ack_witnesses(host_raw)==original_ack)
identity_fields=('event','time_unix','pid','sequence','action_attempt_id','intent_id','node_id','route','component','frame_generation','frame_key','raw_bytes','staging_bytes','ack_id')
normalize=lambda row:{key:row[key] for key in identity_fields if key in row}
check('all logical ACK identity time and size fields are unchanged',sorted([normalize(r) for r in original],key=lambda r:json.dumps(r,sort_keys=True))==sorted([normalize(r) for r in host_expanded],key=lambda r:json.dumps(r,sort_keys=True)))
host_summary=json.loads((Path(temp.name)/('full-v2-summary-'+str(os.getpid())+'.json')).read_text())
check('Host census matches every expanded event with no pending compact phase',host_summary['event_counts']==dict(Counter(r['event'] for r in original)) and host_summary['compact_phase_records_pending']==host_summary['write_errors']==0)
host_writers[0](event='rev15_frame_sealed',error='real-error',component='k')
host_trace.flush(force=True,reason='CPU_contract',durable=True)
check('Host errors remain raw under buffered writes',any(json.loads(line).get('error')=='real-error' for line in host_path.read_text().splitlines()))
check('original ACK rejection for early final ACK remains strict',not ack_witnesses([dict(r,time_unix=2) if r['event']=='rev15_native_write_ack' else r for r in host_expanded])['pass_'])
check('original ACK rejection for missing component remains strict',not ack_witnesses([r for r in host_expanded if not (r['event']=='rev15_frame_sealed' and r.get('component')=='conv')])['pass_'])
atexit.unregister(host_trace.flush)
os.environ.pop('REV15_TRACE',None)
trace_io.flush_all(durable=True,close=True)
census=final_tick

# Full-v5: actual selector, native publication/debt, native L3 reservation,
# early match, and native Mamba preparation/cleanup with byte-valued CPU slots.
v5 = load('full_v5_policy', LAUNCH/'full_v5_policy.py')
check('Full exports the complete v5 policy explicitly',
      (env['OSDI_FULL_V5_BOUNDARY_MAMBA'],env['OSDI_FULL_V5_PREFETCH_PERCENT'],env['OSDI_FULL_V5_PREFETCH_HEAD_PERCENT']) == ('1','39','65'))

def methods(path, names, namespace):
    nodes=[n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,ast.FunctionDef) and n.name in names]
    check('actual method set '+','.join(sorted(names)), {n.name for n in nodes}==set(names) and len(nodes)==len(names))
    for n in nodes:n.decorator_list=[]
    future=ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')],level=0)
    module=ast.fix_missing_locations(ast.Module(body=[future]+nodes,type_ignores=[]))
    exec(compile(module,str(path),'exec'),namespace)

class Key:
    def __init__(self,tokens,extra_key=None,is_bigram=False,cache_salt=None):
        self.token_ids=list(tokens);self.extra_key=extra_key;self.is_bigram=is_bigram;self.cache_salt=cache_salt
    def __len__(self):return len(self.token_ids)
    def page_aligned(self,page):return Key(self.token_ids[:len(self)//page*page],self.extra_key,self.is_bigram,self.cache_salt)
    def __getitem__(self,key):return self.token_ids[key]

# Hashing itself is the pre-existing native binding. This fixture supplies
# deterministic content+namespace hashes; it does not emulate its binary ABI.
def key_hashes(key,page_size):
    return [sha256(json.dumps((key.extra_key,key.cache_salt,key.token_ids[:i])).encode()).hexdigest()
            for i in range(page_size,len(key)+1,page_size)]
class Core:
    def __init__(self):self.keys={};self.payloads={};self.frames={};self._binding=self
    def add_key(self,key):
        for d,h in zip(range(256,len(key)+1,256),key_hashes(key,256)):
            self.keys[d]=h;self.payloads.setdefault(d,bytes((i+d//256)%256 for i in range(128)))
            self.frames.setdefault(d,(None,None))
    def get_last_hash_value(self,n):return self.keys[n]
    def build_backup_spec(self,n):
        kv,state=self.frames[n]
        return V([] if kv is not None else range(256)), {} if state is not None else {'MAMBA':[types.SimpleNamespace(name='MAMBA',device_indices=V([n]),host_indices=None,indices_from_pool=None)]}
    def commit_backup(self,n,kv,transfers):
        self.frames[n]=(kv,self.payloads[n] if transfers.get('MAMBA') else self.frames[n][1])
    def rev15_pending_host_frames(self,n):return self.frames[n]
    def rev15_conflict_node(self,n):return (max(0,n-256),range(256),None,None,False,None)
    def is_full_device_evicted(self,n):return False
class V(list):
    def numel(self):return len(self)
    def clone(self):return V(self)
    def unsqueeze(self,*a):return self.clone()
    def view(self,*a):return self.clone()

boundary_events=[]
policy=v5.BoundaryStates(storage,key_hashes,'MAMBA',lambda event,**kw:boundary_events.append(dict(event=event,**kw)))
base_build=Core.build_backup_spec
Core.build_backup_spec=policy.wrap_spec(base_build)
class T:pass
bt=T();bt.tp_world_size=8;bt.page_size=256;bt.tree_core=Core()
params=lambda length,prompt,chunked=False:types.SimpleNamespace(key=Key(range(length)),chunked=chunked,mamba_value=V([1]),_full_v5_boundaries_known=True,_full_v5_prompt_end=prompt)
for length,prompt in [(1536,1024),(2304,2048),(3072,2816)]:
    p=params(length,prompt);bt.tree_core.add_key(p.key);receipt=policy.register(bt,p)
    device_before={n:bt.tree_core.payloads[n] for n in bt.tree_core.keys}
    wanted={1024,1536,2048,2304,2816,3072}&set(bt.tree_core.keys)
    kept={n for n in bt.tree_core.keys if bt.tree_core.build_backup_spec(n)[1].get('MAMBA')}
    check('multi-round real request/prompt endpoints retained '+str(length),kept==wanted)
    check('selector leaves every live state byte untouched '+str(length),device_before==bt.tree_core.payloads)
    for n in kept:
        _,transfers=bt.tree_core.build_backup_spec(n)
        check('retained transfer uses original state slot '+str((length,n)),transfers['MAMBA'][0].device_indices==[n])
    policy.finish(bt,receipt)
check('boundary trace reports exact probe counts without calling them writes',all(e['counts_are_planner_probes_not_physical_writes'] for e in boundary_events) and boundary_events[-1]['known_boundary_count']==6)
# A chunk checkpoint is not promoted to a persistent request endpoint.
p=params(3584,4096,True);bt.tree_core.add_key(p.key);policy.register(bt,p)
check('chunk endpoint below the real prompt is not persisted',not bt.tree_core.build_backup_spec(3584)[1])
p=params(4096,4096,True);bt.tree_core.add_key(p.key);policy.register(bt,p)
check('a prompt boundary is preserved even on a chunked insert',bool(bt.tree_core.build_backup_spec(4096)[1]))
# Stable hash keys permit node reuse/splits without accidentally preserving a
# different request namespace merely because it acquired an old node id.
bt.tree_core.keys[4096]='different-namespace-content'
check('reused node id cannot inherit an old boundary identity',not bt.tree_core.build_backup_spec(4096)[1])
rank_sets=[]
for rank in range(8):
    tr=T();tr.tp_world_size=8;tr.page_size=256;tr.tree_core=Core();p=params(2048,1536)
    tr.tree_core.add_key(p.key);policy.register(tr,p)
    rank_sets.append([n for n in tr.tree_core.keys if tr.tree_core.build_backup_spec(n)[1]])
check('all eight ranks choose the same exact checkpoint set',rank_sets==[[1536,2048]]*8)
vote_disagree['value']=True
tr=T();tr.tp_world_size=8;tr.page_size=256;tr.tree_core=Core()
try:policy.register(tr,params(1024,768))
except RuntimeError:check('divergent boundary vote fails before registry mutation',tr.tree_core not in policy.cores)
else:raise AssertionError('divergent boundary vote accepted')
vote_disagree['value']=False
# Run the actual install/wrapper/native backup/debt path with CPU physical slots.
Core.build_backup_spec=base_build
pubdir=LAUNCH/'tp2-storage';sys.path.insert(0,str(pubdir));sys.path.insert(0,str(pubdir/'helper'))
puborder=load('publish_order',pubdir/'publish_order.py')
frontier=load('publish_frontier',pubdir/'publish_frontier.py')
placement=types.ModuleType('placement_policy_observer');placement.current_action_context=lambda:{};sys.modules[placement.__name__]=placement
adapter=types.ModuleType('sglang.srt.mem_cache.rust_tree_core.adapter');adapter.RustUnifiedTreeCore=Core;sys.modules[adapter.__name__]=adapter
utils=types.ModuleType('sglang.srt.mem_cache.utils');utils.get_storage_hash_str=key_hashes;sys.modules[utils.__name__]=utils
native_scope={'_tp_storage':storage}
methods(cache_path,{'_execute_and_commit_kv_backup'},native_scope)
class Backup:
    def __init__(self,node_ids):self.node_ids=node_ids
class Host:pass
class Admission:
    def __init__(self,tree):
        self.tree=tree;self.config=types.SimpleNamespace(mode='GG');self.base_route='GG'
        self.pool=types.SimpleNamespace(alignment=1,snapshot=lambda:{'free_bytes':10**9})
        self.v9=types.SimpleNamespace(base=types.SimpleNamespace(OptimizedMambaHost=Host))
        self.round3_capacity_refused=False
    def _layout(self,pool,n,route):return [(1,'MAMBA' if isinstance(pool,Host) else 'K',128*n)]
    def _node_plan(self,tree,node,route):
        device,transfers=tree.tree_core.build_backup_spec(node)
        return ([(1,'K',len(device)*2),(1,'V',len(device)*2)] if device else [])+([(2,'MAMBA',128)] if transfers else [])
class Native:
    def __init__(self):
        self.tp_world_size=8;self.page_size=256;self.tree_core=Core();self.linker=None;self.buffer_pipeline=None;self.sidecar_pool_specs=[]
        self.ongoing_write_through={};self.locks={};self.refuse=True
        pool=types.SimpleNamespace(entry_map={'state':types.SimpleNamespace(host_pool=Host())},anchor_entry=types.SimpleNamespace(host_pool=object()))
        self.admission=Admission(self)
        self.cache_controller=types.SimpleNamespace(write_policy='write_through',mem_pool_host=pool,write_queue=[],l2_transfer_engine=types.SimpleNamespace(rev9_backup=types.SimpleNamespace(admission=self.admission)),start_writing=lambda:None)
    def insert(self,p,*a,**k):
        self.tree_core.add_key(p.key)
        return self._execute_and_commit_kv_backup(Backup(list(self.tree_core.keys)))
    def writing_check(self,*a,**k):
        for n,receipt in list(self.ongoing_write_through.items()):
            if receipt is not None:self.dec_lock_ref(n,receipt)
            del self.ongoing_write_through[n]
        self._osdi_tp_storage_write_epoch=getattr(self,'_osdi_tp_storage_write_epoch',0)+1
    def reset(self,*a,**k):self.tree_core.frames.clear();self.tree_core.keys.clear()
    def get_last_hash_value(self,n):return self.tree_core.get_last_hash_value(n)
    def inc_lock_ref(self,n):
        self.locks[n]=self.locks.get(n,0)+1
        return types.SimpleNamespace(to_dec_params=lambda:('lock',n))
    def dec_lock_ref(self,n,receipt):
        assert receipt==('lock',n) and self.locks[n]>0;self.locks[n]-=1
    def is_root(self,n):return n==0
    def is_backuped(self,n):return self.tree_core.frames[n][0] is not None
    def _build_backup_sidecar(self,*a):return []
    def _execute_kv_backup(self,n,device,components,sidecar):
        if self.refuse:self.admission.round3_capacity_refused=True;return None
        return V(range(len(device)))
    def _track_write_through_node(self,n,receipt,publish_node_ids):self.ongoing_write_through[n]=receipt
    def _backup_publish_node_ids(self,n,components):return [n]
Native._execute_and_commit_kv_backup=native_scope['_execute_and_commit_kv_backup']
cachemod=types.ModuleType('sglang.srt.mem_cache.unified_radix_cache');cachemod.BackupKV=Backup;cachemod.ComponentType=types.SimpleNamespace(MAMBA='MAMBA');cachemod.UnifiedRadixCache=Native;sys.modules[cachemod.__name__]=cachemod
saved_endpoint=storage.endpoint;storage.endpoint=lambda tree,n:(n,tree.get_last_hash_value(n))
publish_events=[]
check('actual Full frontier installs the persistent spec wrapper',frontier.install(lambda event,**kw:publish_events.append(dict(event=event,**kw)),mode='serial'))
nt=Native();nt.insert(params(1536,1024))
pending=nt._osdi_serial_debt_pending
check('refused native publication creates only required component debt',{n:d.state for n,d in pending.items()}=={256:False,512:False,768:False,1024:True,1280:False,1536:True})
check('every refused debt retains exactly its original device source',set(nt._osdi_spill_pins)==set(pending) and all(v==1 for v in nt.locks.values()))
nt.refuse=False
for _ in range(16):nt.writing_check()
check('background native retry publishes only two boundary states',[n for n,f in nt.tree_core.frames.items() if f[1] is not None]==[1024,1536])
check('real background debt retirement releases all pins after native ACK',not pending and not nt._osdi_spill_pins and not nt.ongoing_write_through and not any(nt.locks.values()))
check('stored boundary bytes equal their original device checkpoint',all(nt.tree_core.frames[n][1]==nt.tree_core.payloads[n] for n in (1024,1536)))
check('no false Mamba debt lost evidence',not any(r['event']=='osdi_frontier_debt_lost' for r in publish_events))
# Retry outside an insertion and later device-eviction writeback both use the
# same selector; periodic state cannot silently return through these paths.
nt._execute_and_commit_kv_backup(Backup([256]),write_back=True)
check('writeback cannot reintroduce a cropped periodic state',nt.tree_core.frames[256][1] is None)
nt.writing_check();nt.reset()
check('clean native reset leaves no pinned debt',not nt._osdi_spill_pins and not pending)
nt.insert(params(1024,768));nt.writing_check()
check('reset discards historical endpoint permission',nt.tree_core.frames[1024][1] is not None and nt.tree_core.frames[768][1] is not None and nt.tree_core.frames[512][1] is None)
storage.endpoint=saved_endpoint
# Original Mamba prepare/donate/COW and cleanup functions retain state bytes.
mamba_scope={}
methods(WORK/'env/sglang/lib/python3.12/site-packages/sglang/srt/mem_cache/unified_cache/components/mamba.py',{'prepare_for_caching_req','cleanup_after_caching_req'},mamba_scope)
slot_bytes={1:bytes(range(256))};freed=[];copies=[]
def copy_state(src,dst):slot_bytes[dst[0]]=slot_bytes[src[0]];copies.append((src[0],dst[0]))
m_pool=types.SimpleNamespace(replayssm_write_pos=None,copy_from=copy_state)
req_pool=types.SimpleNamespace(mamba_pool=m_pool,translate_mamba_indices=lambda x:x,free_mamba_cache=lambda r,**k:freed.append(('request',r.kv.mamba_pool_idx[0])))
comp=types.SimpleNamespace(cache=types.SimpleNamespace(enable_mamba_extra_buffer=False,req_to_token_pool=req_pool),int8_ckpt_pool=None,_alloc_mamba_slot=lambda:V([2]),_free_mamba_value=lambda v:freed.append(('slot',v[0])))
mr=types.SimpleNamespace(kv=types.SimpleNamespace(mamba_pool_idx=V([1]),mamba_last_track_seqlen=1024));mp=types.SimpleNamespace(mamba_value=None)
check('actual unfinished Mamba preparation keeps endpoint length',mamba_scope['prepare_for_caching_req'](comp,mr,mp,1024,False)==1024)
check('actual COW copies every fixture state byte exactly',copies==[(1,2)] and slot_bytes[2]==slot_bytes[1])
mamba_scope['cleanup_after_caching_req'](comp,mr,False,types.SimpleNamespace(mamba_exist=True),mp)
check('unused checkpoint slot is freed by unchanged native cleanup',freed==[('slot',2)] and mr.kv.mamba_last_track_seqlen is None)
mp=types.SimpleNamespace(mamba_value=None)
check('actual finished checkpoint uses original state slot',mamba_scope['prepare_for_caching_req'](comp,mr,mp,1536,True)==1536 and mp.mamba_value==[1])
mamba_scope['cleanup_after_caching_req'](comp,mr,True,types.SimpleNamespace(mamba_exist=False),mp)
check('inserted terminal state is not freed as a dangling pointer',freed==[('slot',2)])
mamba_scope['cleanup_after_caching_req'](comp,mr,True,types.SimpleNamespace(mamba_exist=True),mp)
check('duplicate terminal state releases the request allocation',freed[-1]==('request',1))
# The formal model also supports native ping-pong donation. Exercise its real
# prepare/cleanup branch: only an existing source index is selected, no state
# is recomputed or quantized by Full-v5.
req_pool.get_mamba_ping_pong_keep_idx=lambda r:1
req_pool.donate_mamba_ping_pong_slot=lambda r,new:V([3])
req_pool.free_mamba_cache=lambda r,**kw:freed.append(('pingpong',kw.get('mamba_ping_pong_track_buffer_to_keep')))
comp.cache.enable_mamba_extra_buffer=True
mr.kv.mamba_last_track_seqlen=2048
mr.kv.mamba_ping_pong_track_buffer=[V([2]),V([3])]
slot_bytes[3]=bytes(reversed(range(256)));original_pingpong=slot_bytes[3]
mp=types.SimpleNamespace(mamba_value=None)
check('actual ping-pong unfinished donation keeps existing checkpoint bytes',mamba_scope['prepare_for_caching_req'](comp,mr,mp,2304,False)==2048 and mp.mamba_value==[3] and slot_bytes[3]==original_pingpong)
mp=types.SimpleNamespace(mamba_value=None)
check('actual ping-pong finished boundary keeps tracked length and source',mamba_scope['prepare_for_caching_req'](comp,mr,mp,2304,True)==2048 and mp.mamba_value==[3])
mamba_scope['cleanup_after_caching_req'](comp,mr,True,types.SimpleNamespace(mamba_exist=False),mp)
check('native terminal cleanup retains exactly the donated ping-pong slot',freed[-1]==('pingpong',1) and slot_bytes[3]==original_pingpong)

evict_scope={'ComponentType':types.SimpleNamespace(MAMBA='MAMBA',SWA='SWA'),'PoolName':types.SimpleNamespace(MAMBA='MAMBA')}
methods(cache_path,{'_evict_device_next_node'},evict_scope)
host_evictions=[];device_frees=[]
intent=types.SimpleNamespace(mamba_backup_node_id=256,swa_backup_node_id=None,node_id=None,device_frees=[],host_frees=[],tracker={})
finished_eviction=types.SimpleNamespace(device_frees=['original-device-slot'],host_frees=[],tracker={'MAMBA':1},node_id=256,made_progress=True)
eviction=types.SimpleNamespace(tree_core=types.SimpleNamespace(evict_device_next_node=lambda *a:intent,build_backup_spec=lambda n:(V([]),{}),finish_mamba_state_eviction=lambda n:finished_eviction),host_pool_group=types.SimpleNamespace(get_pool=lambda n:types.SimpleNamespace(available_size=lambda:0)),evict_host=lambda *a:host_evictions.append(a),backup_node_for_write_back=lambda n:None,_free_values=lambda d,h:device_frees.extend(d),_tracks_write_through_unbacked_evictions=lambda:False,_accumulate_tracker=lambda t,r:t.update(r))
evict_scope['_evict_device_next_node'](eviction,'MAMBA',{})
check('cropped Mamba eviction frees the original slot without evicting retained Host state',not host_evictions and device_frees==['original-device-slot'])
eviction.tree_core.build_backup_spec=lambda n:(V([]),{'MAMBA':[object()]})
evict_scope['_evict_device_next_node'](eviction,'MAMBA',{})
check('retained boundary still uses the native Host-space reclamation path',host_evictions==[(1,'MAMBA')])

# Actual native prefetch entry, complete reservation/revoke path and early
# scheduler prefix matching. Physical controller actions use CPU fixtures.
from collections import namedtuple
PrefetchInfo=namedtuple('PrefetchInfo','last_host_node_id prefetch_key host_indices operation anchor_lock_params comp_xfers')
prefetch_scope={'_tp_storage':storage,'RadixKey':Key,'PoolTransfer':lambda **kw:types.SimpleNamespace(**kw),'PoolName':types.SimpleNamespace(KV='KV'),'CacheTransferPhase':types.SimpleNamespace(PREFETCH='prefetch'),'_OngoingPrefetch':PrefetchInfo,'BASE_COMPONENT_TYPE':'FULL','PPPrefetchDecision':types.SimpleNamespace(TICKETED='ticketed')}
methods(cache_path,{'prefetch_from_storage','revoke_pending_prefetch','_prefetch_occupied_span','check_prefetch_progress'},prefetch_scope)
prefetch_calls=[];prefetch_events=[];prefetch_retries=[]
saved_observe=v5.observe_prefetch;v5.observe_prefetch=lambda tree,r,a,d:prefetch_events.append(dict(rid=r.rid,allowed=a,**d))
retry_module=load('native_storage_prefetch_fixture',WORK/'env/sglang/lib/python3.12/site-packages/sglang/srt/mem_cache/storage_prefetch.py')
class PrefetchTree:
    def __init__(self):
        self.tp_world_size=8;self.page_size=256;self.enable_storage=True;self.host_memory_mode='cache';self.buffer_pipeline=None
        self.tree_core=types.SimpleNamespace(is_eagle=False,prefetch_anchor_info=lambda n:(None,None))
        self.tree_components=['FULL'];self.components={};self.prefetch_threshold=256;self.ongoing_prefetch={};self._prefetch_outcome_stats=Counter()
        self.storage_prefetch_retries=retry_module.StoragePrefetchRetries()
        native_poll=self.storage_prefetch_retries.poll_miss
        self.storage_prefetch_retries.poll_miss=lambda r,*a:(prefetch_retries.append(r),native_poll(r,*a))
        self._full_v4_scheduler=types.SimpleNamespace(waiting_queue=[])
        self.cache_controller=types.SimpleNamespace(mem_pool_host=types.SimpleNamespace(size=25600),prefetch_tokens_occupied=0,pp_prefetch_decisions={},get_prefetch_submission=lambda rid:None,submit_prefetch=self.submit,append_host_mem_release=lambda **k:None)
        self.locks=0
    def submit(self,r,k,*a,**kw):
        prefetch_calls.append(r.rid)
        return types.SimpleNamespace(decision=None,operation=types.SimpleNamespace(assume_stored=False,handle=r,id=len(prefetch_calls)))
    def inc_host_lock_ref(self,n):
        self.locks+=1;return types.SimpleNamespace(to_dec_params=lambda:('host',n))
    def dec_host_lock_ref(self,n,p):self.locks-=1
    def _build_sidecar_transfers(self,*a):return []
    def _finish_storage_prefetch(self,*a,**k):pass
    def _invalidate_absent_from_hit_query(self,*a):pass
for n in ('prefetch_from_storage','revoke_pending_prefetch','_prefetch_occupied_span','check_prefetch_progress'):setattr(PrefetchTree,n,prefetch_scope[n])
pt=PrefetchTree();head=request('reserve-head');tail=request('reserve-tail');pt._full_v4_scheduler.waiting_queue=[head,tail]
# 39/65 percent are exact integer slot boundaries, including the new span.
for who,percent in [(tail,39),(head,65)]:
    limit=pt.cache_controller.mem_pool_host.size*percent//100
    pt.cache_controller.prefetch_tokens_occupied=limit-256
    pt.prefetch_from_storage(who.cache_request_handle,0,list(range(256)))
    check('actual '+str(percent)+' percent boundary admits exactly to limit',who.cache_request_handle in pt.ongoing_prefetch and pt.cache_controller.prefetch_tokens_occupied==limit)
    pt.revoke_pending_prefetch(who.cache_request_handle)
    check('actual revoke returns reserved span and anchor '+str(percent),pt.cache_controller.prefetch_tokens_occupied==limit-256 and pt.locks==0)
    pt.cache_controller.prefetch_tokens_occupied=limit-255
    count=len(prefetch_calls);pt.prefetch_from_storage(who.cache_request_handle,0,list(range(256)))
    check('actual '+str(percent)+' percent boundary rejects one-token overshoot',len(prefetch_calls)==count and who.cache_request_handle not in pt.ongoing_prefetch)
    check('deferred '+str(percent)+' percent query does not block native compute',pt.check_prefetch_progress(who.cache_request_handle) and prefetch_retries[-1]==who.rid)
pt.cache_controller.prefetch_tokens_occupied=0
vote_disagree['value']=True
count=len(prefetch_calls);pt.prefetch_from_storage(tail.cache_request_handle,0,list(range(256)))
check('one rank without reservation rejects the operation everywhere',len(prefetch_calls)==count and not pt.ongoing_prefetch and pt.locks==0)
vote_disagree['value']=False
pt.prefetch_from_storage(tail.cache_request_handle,0,list(range(256)))
check('backpressure clears and the same request advances',tail.cache_request_handle in pt.ongoing_prefetch)
check('native TP reservation identity includes head role and limit',vote_sites[-1][0]=='native_prefetch_capacity' and vote_sites[-1][1][-1]==(('reserve-head',0),False,39,25600,256))
expected_scope=vote_sites[-1][1]
wrong_scope=expected_scope[:-1]+((('different-head',0),False,39,25600,256),)
check('different rank queue heads have different native collective identities',storage._identity('native_prefetch_capacity',expected_scope)!=storage._identity('native_prefetch_capacity',wrong_scope))
pt.revoke_pending_prefetch(tail.cache_request_handle)
pt._full_v4_scheduler.waiting_queue=[]
_,bill,_=v5.prefetch_reservation(pt,head.cache_request_handle,256)
check('first early enqueue before queue append gets head allowance',bill['is_head'] and bill['percent']==65)
pt._full_v4_scheduler.waiting_queue=[head,tail];head.finished=lambda:True
_,bill,_=v5.prefetch_reservation(pt,tail.cache_request_handle,256)
check('finished queue entries do not steal head allowance',bill['is_head'] and bill['percent']==65)
pt._full_v4_scheduler.waiting_queue=[head,tail];head.finished=lambda:False
pt.cache_controller.prefetch_tokens_occupied=10000
count=len(prefetch_calls);pt.prefetch_from_storage(tail.cache_request_handle,0,list(range(256)))
pt._full_v4_scheduler.waiting_queue=[tail]
pt.prefetch_from_storage(tail.cache_request_handle,0,list(range(256)))
check('a deferred follower advances when it becomes head',len(prefetch_calls)==count+1 and tail.cache_request_handle in pt.ongoing_prefetch)
pt.revoke_pending_prefetch(tail.cache_request_handle)
check('prefetch flow leaves no reservation anchor leak',pt.locks==0 and not pt.ongoing_prefetch)
# Run the actual scheduler method and Timing early policy; prefix binding must
# occur even when the subsequent L3 quota rejects the query.
scheduler_path=WORK/'env/sglang/lib/python3.12/site-packages/sglang/srt/managers/scheduler.py'
sched_scope={'get_memory':lambda:types.SimpleNamespace(hicache_host_memory_mode='cache')}
methods(scheduler_path,{'_prefetch_kvcache'},sched_scope)
class PrefetchScheduler:
    _prefetch_kvcache=sched_scope['_prefetch_kvcache']
ps=PrefetchScheduler();ps.enable_hicache_storage=True;ps.enable_lmcache=False;ps.tree_cache=pt;ps.waiting_queue=[head]
pt.is_root=lambda n:n==0;pt.is_backuped=lambda n:True;pt.get_last_hash_value=lambda n:None;pt.hicache_storage_pass_prefix_keys=False
pt.cache_controller.prefetch_tokens_occupied=25000
match_calls=[]
rr=request('early-tail');rr.full_untruncated_fill_ids=list(range(4096));rr.extra_key=None;rr.cache_salt=None;rr.last_host_node=0;rr.last_node=0;rr.host_hit_length=256;rr.prefix_indices=list(range(256));rr._compute_max_prefix_len=lambda n:n
rr.init_next_round_input=lambda tree,**kw:match_calls.append((len(rr.prefix_indices),rr.host_hit_length))
early=timing.Timing(env['OSDI_PREFETCH_TIMING'],policy='fcfs',priority=False,tp=8,pp=1,disagg='null',storage=True,buffer_pipeline=None,hold_mode='off',pool_mode='on')
count=len(prefetch_calls);rr.storage_prefetch_last_match_len=None
early.enqueue(ps,rr)
check('early enqueue preserves actual Device and Host prefix matching',match_calls==[(256,256)] and rr.storage_prefetch_last_match_len is None)
check('L3-only refusal occurs after matching without a hidden operation',len(prefetch_calls)==count and rr.cache_request_handle not in pt.ongoing_prefetch and pt.check_prefetch_progress(rr.cache_request_handle))
check('early tail remains eligible outside the old late frontier',early.candidate(ps,rr,9,late_adder,0,False))
v5.observe_prefetch=saved_observe
# The two active copies are kept identical; helper resolution and policy
# configuration are covered by the actual materialization, not a public tree.
check('both Full publication copies are identical',(LAUNCH/'tp2-storage/publish_frontier.py').read_bytes()==(LAUNCH/'bench/observability/publish_frontier.py').read_bytes())
check('actual cache insertion carries prompt identity at both native entry points',cache_path.read_text().count('insert_params._full_v5_boundaries_known = True')==2)
check('persistent cropping changes no device Mamba implementation', 'full_v5' not in (WORK/'env/sglang/lib/python3.12/site-packages/sglang/srt/mem_cache/unified_cache/components/mamba.py').read_text())
v5_result=dict(policy='request_prompt_boundary_persistent_states_only',prefetch='early',nonhead_percent=39,head_percent=65,
    reservation_unit='native anchor Host-pool token slots; requested spans included',
    numerical_evidence='CPU byte-valued ownership/COW fixtures only; no actual model GPU numerical comparison',
    h200_reference_available=True,h200_reference_commit='7749575d99b4babd89baa0205854064afeb2ce05',original_132_checks_preserved=True)

# H200 Full-r2 authoritative release/deferral coordination, under early timing.
pt=PrefetchTree();head=request('epoch-head');tail=request('epoch-tail');later=request('epoch-later')
pt._full_v4_scheduler.waiting_queue=[head,tail]
pt._ready_holds=types.SimpleNamespace(holds={head.cache_request_handle:types.SimpleNamespace(loaded_tokens=9984)})
allowed,bill,_=v5.prefetch_reservation(pt,tail.cache_request_handle,256)
check('39 percent includes ready-held tokens before inflight and new span',not allowed and bill['held_tokens']==9984 and bill['prospective_tokens']==10240)
pt._ready_holds.holds={};pt.cache_controller.mem_pool_host.size=25701
allowed,bill,_=v5.prefetch_reservation(pt,tail.cache_request_handle,256)
check('reservation ceiling rounds down to a complete native page',bill['limit_tokens']==9984)
allowed,bill,_=v5.prefetch_reservation(pt,tail.cache_request_handle,12032)
check('empty-occupancy single-request progress exception is disclosed',allowed and bill['empty_progress_exception'] and bill['prospective_tokens']>bill['limit_tokens'])
pt._ready_holds.holds={Handle(str(i)):types.SimpleNamespace(loaded_tokens=256) for i in range(3)}
check('H200 three-tail resource window prevents holding another speculative request',not v5.prefetch_reservation(pt,tail.cache_request_handle,256)[0])
check('priority head has the fourth Host reservation window',v5.prefetch_reservation(pt,head.cache_request_handle,256)[0])
pt._ready_holds.holds[Handle('fourth')]=types.SimpleNamespace(loaded_tokens=256)
check('priority window remains bounded at four held or inflight requests',not v5.prefetch_reservation(pt,head.cache_request_handle,256)[0])
pt._ready_holds.holds={head.cache_request_handle:types.SimpleNamespace(loaded_tokens=256)}
ps=PrefetchScheduler();ps.tree_cache=pt;ps.waiting_queue=[head,tail];ps.running_batch=types.SimpleNamespace(reqs=[]);ps.chunked_req=None
pt._full_v4_scheduler=ps
v5.record_prefetch_decision(pt,tail.cache_request_handle,False,4096,False)
v5.record_prefetch_decision(pt,tail.cache_request_handle,False,None,False)
check('no-op quota refusals preserve a known SSD endpoint',pt._osdi_deferred_hits[tail.rid]==(4096,0,False))
ready,end=v5.deferred_retry_ready(ps,tail,None)
check('same release epoch and strictly-ahead hold pace the retry',not ready and end==4096 and pt.storage_prefetch_retries._pending[tail.rid].storage_hit_end==4096)
pt._ready_holds.holds={later.cache_request_handle:types.SimpleNamespace(loaded_tokens=256)}
check('a later held request cannot masquerade as a forward releaser',v5.deferred_retry_ready(ps,tail,None)[0])
pt._ready_holds.holds={head.cache_request_handle:types.SimpleNamespace(loaded_tokens=256)}
pt._osdi_host_release_epoch=1
check('a real Host release epoch rearms a paced deferred hit',v5.deferred_retry_ready(ps,tail,None)==(True,4096))
pt._osdi_host_release_epoch=0;ps.waiting_queue=[tail];ps.running_batch.reqs=[head]
check('becoming priority head rearms without waiting for a release',v5.deferred_retry_ready(ps,tail,None)==(True,4096))
# Native collective readiness differs only at the intended retry vote.
ps.waiting_queue=[head,tail];pt._osdi_host_release_epoch=1
saved_votes=storage._votes
storage._votes=lambda tree,site,identity,value:(0,1) if site=='full_v5_deferred_retry_ready' else saved_votes(tree,site,identity,value)
check('one rank not rearmed keeps all eight in the paced wait',not v5.deferred_retry_ready(ps,tail,None)[0])
storage._votes=saved_votes
release_epoch_scope={}
methods(cache_path,{'dec_host_lock_ref'},release_epoch_scope)
released_host=[]
et=types.SimpleNamespace(disable=False,tree_core=types.SimpleNamespace(dec_host_lock_ref=lambda n,p:(released_host.append((n,p)),'native-result')[1]))
check('actual Host unlock returns its original receipt and increments epoch',release_epoch_scope['dec_host_lock_ref'](et,7,'receipt')=='native-result' and et._osdi_host_release_epoch==1 and released_host==[(7,'receipt')])
# Execute the materialized retry method; a no-op cannot burn the retry budget.
retry_scope={'get_memory':lambda:types.SimpleNamespace(hicache_storage_prefetch_retry_max_attempts=10),'logger':types.SimpleNamespace(warning=lambda *a:None)}
methods(scheduler_path,{'_retry_storage_prefetch'},retry_scope)
PrefetchScheduler._retry_storage_prefetch=retry_scope['_retry_storage_prefetch']
ps.waiting_queue=[head,tail];ps.running_batch.reqs=[];pt._osdi_host_release_epoch=0
ps._prefetch_kvcache=lambda *a:(_ for _ in ()).throw(AssertionError('same-epoch retry should be paced'))
tail.storage_prefetch_retry_attempts=0
ps._retry_storage_prefetch(tail,None)
check('same-epoch native retry preserves endpoint without an attempt charge',tail.storage_prefetch_retry_attempts==0 and pt._osdi_deferred_hits[tail.rid][0]==4096)
# Under early policy the native retry queue drops speculative head entries;
# the deferred admission hook must still retry the saved head after release.
pt=PrefetchTree();ps=PrefetchScheduler();ps.tree_cache=pt;ps.waiting_queue=[head];ps.running_batch=types.SimpleNamespace(reqs=[]);ps.chunked_req=None;ps.enable_hicache_storage=True;ps.enable_lmcache=False
pt._full_v4_scheduler=ps;pt._ready_holds=types.SimpleNamespace(holds={head.cache_request_handle:types.SimpleNamespace(loaded_tokens=25000)})
pt.is_root=lambda n:n==0;pt.is_backuped=lambda n:True;pt.get_last_hash_value=lambda n:None;pt.hicache_storage_pass_prefix_keys=False
rr=request('deferred-real');rr.full_untruncated_fill_ids=list(range(4096));rr.extra_key=None;rr.cache_salt=None;rr.last_host_node=0;rr.last_node=0;rr.host_hit_length=256;rr.prefix_indices=list(range(256));rr._compute_max_prefix_len=lambda n:n;rr.init_next_round_input=lambda *a,**k:None;rr.storage_prefetch_retry_attempts=0;rr.storage_prefetch_last_match_len=None
ps.waiting_queue=[head,rr]
v5.record_prefetch_decision(pt,rr.cache_request_handle,False,4096,False)
check('deferred admission waits for a genuine ahead releaser',v5.deferred_admission_wait(ps,rr) and rr.rid in pt._osdi_deferred_hits and rr.storage_prefetch_retry_attempts==0)
ps.waiting_queue=[rr];pt._ready_holds.holds={};pt._osdi_host_release_epoch=1
pt.storage_prefetch_retries.pop_ready(ps.waiting_queue,1,10)
check('native head poll can clear speculative retry without losing the separate deferred endpoint',rr.rid not in pt.storage_prefetch_retries._pending and pt._osdi_deferred_hits[rr.rid][0]==4096)
check('early admission rearms the released head and waits for its real operation',v5.deferred_admission_wait(ps,rr) and rr.cache_request_handle in pt.ongoing_prefetch and rr.rid not in pt._osdi_deferred_hits and rr.storage_prefetch_retry_attempts==1)
pt.revoke_pending_prefetch(rr.cache_request_handle)
# No predecessor can release a later held prefix. The authoritative escape
# progresses natively and logs any abandoned, never-issued endpoint explicitly.
ps.waiting_queue=[rr,later];pt._ready_holds.holds={later.cache_request_handle:types.SimpleNamespace(loaded_tokens=25000)}
v5.record_prefetch_decision(pt,rr.cache_request_handle,False,4096,True)
progress_events=[];saved_trace=timing._trace;timing._trace=lambda event,**kw:progress_events.append(dict(event=event,**kw))
check('later holds cannot deadlock a deferred head',not v5.deferred_admission_wait(ps,rr))
check('native-progress escape discloses unissued known endpoint without claiming a hit',progress_events[-1]['unissued_known_endpoint_abandoned'] and progress_events[-1]['storage_hit_end']==4096 and progress_events[-1]['owned_prefetch_frames_dropped']==0)
check('native-progress escape clears retry/deferred state and charges no phantom attempt',rr.rid not in pt._osdi_deferred_hits and rr.rid not in pt.storage_prefetch_retries._pending and rr.storage_prefetch_retry_attempts==1 and rr.storage_prefetch_last_match_len==512)
timing._trace=saved_trace
check('v5 coordinator is inserted before loaded-span consumption and native admission',sched.index('deferred_admission_wait(self, req, adder.can_run_list)')<sched.index('pop_with_generation = getattr(')<sched.index('req.init_next_round_input(self.tree_cache)'))
v5_result.update(h200_reference_available=True,h200_reference_commit='7749575d99b4babd89baa0205854064afeb2ce05',ready_hold_tokens_included=True,page_aligned_limits=True,nonhead_host_window=3,head_host_window=4,empty_occupancy_single_request_exception=True,strictly_ahead_releasers=True,release_epoch_retry=True,noop_retry_charged=False,native_progress_discloses_unissued_endpoint=True)

check('CPU contract never imports Torch', 'torch' not in sys.modules)
manifest = json.loads((materialized / 'mounts.json').read_text())
helper = json.loads(env['OSDI_PREFETCH_TIMING_MANIFEST'])
check('actual runtime selects and reseals the changed timing helper', helper['helper_target'] == '/work/worker/launch-sources/bench/prefetch_timing/prefetch_timing.py' and helper['helper_sha256'] == sha256(timing_path.read_bytes()).hexdigest())
check('materialized execution is the changed analysis module', manifest['effective']['analysis/osdi-natural-agent-critical-path-20261124/missing_suffix/execution.py'] == sha256(execution_path.read_bytes()).hexdigest())
result = dict(full_v5=v5_result, status='passed', passed=True, check_count=len(checks), checks=checks, source_directory=str(SOURCE), source_release_signature=release_signature(), cpu_only=True, torch_imported=False, GPU_runs=0, rolling_limits=dict(max_extra_s=6.0, max_output_tokens=256, natural_release_threshold_tokens=384), scope='necessary actual-function CPU contracts; GPU correctness/performance remain measured by the authorized formal run', timing_census=census, materialized_backend_patches_sha256=sha256((materialized / 'backend-patches.json').read_bytes()).hexdigest())
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(result, indent=2) + '\n')
temp.cleanup()
print(json.dumps(dict(status=result['status'], check_count=len(checks), output=str(args.output.resolve())), indent=2))
