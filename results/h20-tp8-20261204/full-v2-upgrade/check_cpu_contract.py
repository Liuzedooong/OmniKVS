"""CPU-only contracts for the four Full-v2 changes; no Torch import or GPU."""
import ast
from collections import Counter
from concurrent.futures import Future
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time
import types

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "source-h20-v07-full-v2"
sys.path.insert(0, str(SOURCE))
WORK = HERE / "materialized-full/work"
LAUNCH = WORK / "worker/launch-sources"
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


runtime = load("full_v2_runtime", LAUNCH / "full_v2_runtime.py")
env = json.loads((HERE / "materialized-full/command.json").read_text())["env"]
for key in ("OSDI_ROLLING_MAX_EXTRA_S", "OSDI_ROLLING_MAX_OUTPUT_TOKENS",
            "OSDI_HEAD_MAX_WAIT_S", "OSDI_HEAD_MAX_BYPASSES"):
    os.environ[key] = env[key]


@dataclass(frozen=True)
class Handle:
    rid: str
    attempt_id: int = 0


def request(rid="cpu-contract", *, output=100, produced=0, anchor=7):
    return types.SimpleNamespace(rid=rid, cache_request_handle=Handle(rid),
        sampling_params=types.SimpleNamespace(max_new_tokens=output), output_ids=list(range(produced)),
        prefix_indices=[1], best_match_node=anchor, last_node=1, host_hit_length=256,
        finished=lambda: False)


prices_path = HERE.parent / "receipts/h20-20261204-final220-v01--full-final220-v01/runs/h20-20261204-final220-v01/full-replay/prices.json"
prices = json.loads(prices_path.read_text())
cap = runtime.physical_slab_cap(384 * 2**20, 409600, 256)
check("physical 384MiB/70%/two409600B frames/page256 gives88064", cap == 88064)
req = request(output=100)
shape = types.SimpleNamespace(missing=86016, head=1024)
allowed, bill = runtime.rolling_fit(req, shape, cap, prices)
check("short86kHost request uses actual loaded mapped coefficient", allowed and bill["estimated_extra_s"] == 100*86016*prices["mapped_extra_s_per_token"])
check("remaining385 is rejected", not runtime.rolling_fit(request(output=385), types.SimpleNamespace(missing=256), cap, prices)[0])
check("remaining is max_new_tokens minus live output_ids", runtime.rolling_fit(request(output=400,produced=30), types.SimpleNamespace(missing=4096), cap, prices)[0])
check("ten-second total extra decode bound is enforced", not runtime.rolling_fit(request(output=384), shape, cap, prices)[0])
check("one page above physical cap rejected even for one output", not runtime.rolling_fit(request(output=1), types.SimpleNamespace(missing=cap+256), cap, prices)[0])
check("unknown prices do not fabricate a rolling quote", not runtime.rolling_fit(req, shape, cap, None)[0])
req2 = request(rid="completely-different-rid",output=100)
check("rolling decision has no RID special case", runtime.rolling_fit(req,shape,cap,prices)==runtime.rolling_fit(req2,shape,cap,prices))
check("Full launch HOLD/MAX_HOLD are12 and old hard/ratio caps absent", env["OSDI_HOLD_S"] == env["OSDI_MAX_HOLD_S"] == "12" and "OSDI_SLAB_ROLLING_MAX_TOKENS" not in env and "OSDI_ROLLING_MAX_STEP_RATIO" not in env)
ceiling = (LAUNCH / "ceiling_guard.py").read_text()
check("measured-release extension cannot extend wait to90s", "maximum_ns = deadline_ns" in ceiling and "maximum_ns = opened + 90_000_000_000" not in ceiling)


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


# The transformation does not alter verification, ownership publication or DMA.
base_v15=HERE.parent/"source-h20-v06/runtime/arms/full/overlay/rev15/backend-a3/experimental/rev15_restore.py"
old_ast=ast.parse(base_v15.read_text())
for name in ("_check_sealed","_verification_waves","RestoreResolver","RestorePlan"):
    before=next(n for n in old_ast.body if getattr(n,"name",None)==name)
    after=next(n for n in v15_ast.body if getattr(n,"name",None)==name)
    check("unchanged actual verification/lifecycle AST "+name,ast.dump(before)==ast.dump(after))
old_class=next(n for n in ast.walk(old_ast) if isinstance(n,ast.ClassDef) and n.name=="Restore")
for name in ("prepare","upload","upload_rows","scatter","release","reap"):
    before=next(n for n in old_class.body if getattr(n,"name",None)==name)
    after=next(n for n in candidate_ast.body if getattr(n,"name",None)==name)
    check("unchanged original restore method "+name,ast.dump(before)==ast.dump(after))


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


# Run both actual trace writer functions against a temporary local journal.
temp=HERE/"cpu-trace-output";temp.mkdir(exist_ok=True)
trace_path=temp/"host-compression.jsonl"
trace_path.write_text("")
os.environ["REV15_TRACE"]=str(trace_path)
trace=load("full_v2_trace",LAUNCH/"full_v2_trace.py")
rank=types.ModuleType("tp2_storage");rank.rank=lambda:{"tp_rank":0,"tp_size":8};sys.modules[rank.__name__]=rank
profile=types.ModuleType("round3_profile");profile.stamp=lambda:0;profile.record=lambda *a:None;sys.modules[profile.__name__]=profile
writers=[]
for name in ("rev3_host_compressed_pool","rev15_observability"):
    path=WORK/"rev15/backend-a3/experimental"/(name+".py")
    fn=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=="trace")
    scope=dict(os=os,json=json,time=time,threading=threading,_TRACE=str(trace_path),_TRACE_LOCK=threading.Lock(),_TRACE_FILES={})
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),"exec"),scope)
    writers.append(scope["trace"])
for writer in writers:
    for event in sorted(trace.AGGREGATED):
        for i in range(5):writer(event=event,component="k",representation="int4",sequence=i,raw_bytes=16,staging_bytes=4,
            action_attempt_id=1,intent_id=2,node_id=3,route="GG",frame_key=[10,i],frame_generation=1)
    writer(event="rev9_restore_abandoned",rid="real-cancel",cancelled=True)
    writer(event="rev15_restore_failed",rid="real-crc",error="CRC")
    writer(event="rev15_frame_sealed",component="K",sequence=9,error="actual-failure")
    writer(event="missing_suffix_admitted",rid="real-rolling")
    writer(event="rev15_ssd_backup_ack",identifier="actual-ack")
trace.flush(force=True,reason="CPU_contract")
summary=json.loads((temp/f"full-v2-summary-{os.getpid()}.json").read_text())
raw=[json.loads(line) for line in trace_path.read_text().splitlines()]
from full_v2_trace_format import expand_events, EVENT
ordinary=[r for r in raw if r['event']!=EVENT]
expanded=list(expand_events(raw))
check("only successful whitelisted per-frame rows are compacted",len(ordinary)==10 and sum(r['event']=='rev15_frame_sealed' for r in ordinary)==2)
check("abandoned/error/rolling/SSD records remain individually visible",all(sum(r['event']==e for r in raw)==2 for e in ('rev9_restore_abandoned','rev15_restore_failed','missing_suffix_admitted','rev15_ssd_backup_ack')))
check("census counts both trace sources exactly",summary['scope']==['rev15_observability','rev3_host_compressed_pool'] and summary['aggregated_record_count']==40)
check("phase summaries preserve exact counts and byte totals",all(p['count']==10 and p['sums']['raw_bytes']==160 and p['sums']['staging_bytes']==40 for p in summary['phases']))
check("event census includes raw failed phase separately from successful aggregation",summary['event_counts']['rev15_frame_sealed']==12)
check("compact ACK phase rows expand with exact event counts",sum(r['event']=='rev15_frame_enqueued' for r in expanded)==10 and sum(r['event']=='rev15_frame_captured' for r in expanded)==10 and sum(r['event']=='rev15_frame_sealed' for r in expanded)==12)
check("all compact phase records persisted without writer errors",summary['compact_phase_records_written']==30 and summary['compact_phase_records_pending']==0 and summary['write_errors']==0)

# Re-encode the first actual closed v1 ticket, preserving all exact ACK input
# fields/timestamps. The original validator must produce the same full result.
v1=prices_path.parent/'host-compression.jsonl'
sequence=None;pid=None;owners=set();acks=set();actual=[]
from ack_witnesses import ack_witnesses
for line in v1.open():
    row=json.loads(line)
    if sequence is None and row.get('event')=='rev9_backup_submitted':
        sequence=row['sequence'];pid=row['pid']
    if row.get('pid')!=pid:continue
    if row.get('sequence')==sequence:
        actual.append(row)
        if row.get('event')=='osdi_placement_ticket_owners':owners={x['node_id'] for x in row['owners']}
    elif row.get('event')=='rev15_native_write_ack' and row.get('ack_id') in owners:
        actual.append(row);acks.add(row['ack_id'])
    if owners and acks==owners:break
original=ack_witnesses(actual)
check("selected actual v1 ticket passes original exact ACK rules",original['pass_'])
real_dir=HERE/'cpu-trace-actual-ticket';real_dir.mkdir(exist_ok=True)
real_path=real_dir/'host-compression.jsonl';real_path.write_text('')
os.environ['REV15_TRACE']=str(real_path)
compact=load('full_v2_trace_actual_contract',LAUNCH/'full_v2_trace.py')
preserved=[]
for row in actual:
    if compact.record(row['event'],row,'actual_v1_reencode'):
        preserved.append(row)
compact.flush(force=True,reason='actual_v1_contract')
batches=[json.loads(line) for line in real_path.read_text().splitlines()]
restored=list(expand_events([*preserved,*batches]))
check("actual ticket compact expansion preserves exact ACK outcome",ack_witnesses(restored)==original)
before={(r['event'],tuple(r['frame_key']),r['frame_generation']):r for r in actual if r['event'] in ('rev15_frame_enqueued','rev15_frame_captured','rev15_frame_sealed')}
after={(r['event'],tuple(r['frame_key']),r['frame_generation']):r for r in restored if r['event'] in ('rev15_frame_enqueued','rev15_frame_captured','rev15_frame_sealed')}
fields=('time_unix','sequence','pid','action_attempt_id','intent_id','node_id','route','component','raw_bytes','staging_bytes')
check("all actual frame identity/time/size fields survive exactly",before.keys()==after.keys() and all(all(before[k][f]==after[k][f] for f in fields) for k in before))
(HERE/'ACTUAL_TICKET_COMPACT_CONTRACT.json').write_text(json.dumps({'pid':pid,'sequence':sequence,'original':original,'expanded':ack_witnesses(restored),'frames':len(before)//3,'compact_bytes':real_path.stat().st_size},indent=2)+'\n')
check("CPU check never imports Torch",'torch' not in sys.modules)

result={'status':'passed','checks':checks,'check_count':len(checks),
        'scope':'necessary CPU contracts only; no GPU recovery claim',
        'physical_cap_tokens':cap,'loaded_prices_sha256':hashlib.sha256(prices_path.read_bytes()).hexdigest(),
        'materialized_backend_patches_sha256':hashlib.sha256((HERE/'materialized-full/backend-patches.json').read_bytes()).hexdigest(),
        'restore_policy_note':'Only completed pending jobs park their GPU reservation; native Host pin/plan stays owned. Original GPU byte/ticket reservation is reacquired before status0. Active/inflight and CRC/ACK/DMA implementation are unchanged.'}
(HERE/'CPU_CONTRACT.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'status':result['status'],'check_count':len(checks),'physical_cap_tokens':cap},indent=2))
