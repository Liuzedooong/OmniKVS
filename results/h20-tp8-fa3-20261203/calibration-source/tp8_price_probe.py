"""Opt-in bounded observations. Never repeats a forward or changes cache policy."""
from functools import wraps
from pathlib import Path
import hashlib,json,os,struct,time

_STATE=None

def digest_tokens(tokens):
 h=hashlib.sha256()
 for x in tokens:h.update(struct.pack('<q',x))
 return h.hexdigest()

class Probe:
 def __init__(self,cfg,rank,event_factory):
  assert cfg['tp_size']==8 and 0<=rank<8 and cfg['backend']==['fa3','flashinfer']
  assert cfg['side'] in ['native','rolling','restore'] and 2<=cfg['steps']<=128
  assert len(cfg['rids'])==len(cfg['start_progress']) and len(set(cfg['rids']))==len(cfg['rids'])
  assert all(isinstance(x,int) and x>=0 for x in cfg['start_progress'])
  self.cfg=cfg;self.rank=rank;self.event_factory=event_factory;self.pending=[];self.records=[];self.n=0;self.started=False;self.closed=False;self.inputs={};self.tickets={};self.ticket_seq=0
  self.out=Path(cfg['output_dir'])/('rank-%d.jsonl'%rank);self.out.parent.mkdir(parents=True,exist_ok=True);assert not self.out.exists(), 'use a fresh per-case output directory'
  self.emit('probe_identity',config=cfg,pid=os.getpid(),scope='bounded diagnostic only; not timed formal window')
 def emit(self,event,**data):
  self.records.append(dict(event=event,rank=self.rank,case_id=self.cfg['case_id'],pair_id=self.cfg['pair_id'],side=self.cfg['side'],monotonic_ns=time.monotonic_ns(),**data))
 def flush(self):
  if self.records:
   with self.out.open('a') as f:
    for row in self.records:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
   self.records.clear()
 def reap(self):
  remaining=[]
  for begin,end,row in self.pending:
   if end.query():self.emit('decode_step',gpu_ms=begin.elapsed_time(end),**row)
   else:remaining.append((begin,end,row))
  self.pending=remaining
  if self.n==self.cfg['steps'] and not remaining and not self.closed:
   self.emit('decode_complete',samples=self.n);self.closed=True;self.flush()
 def observe(self,old,worker,batch,args,kwargs,active):
  self.reap()
  if self.cfg['side']=='restore' or self.n>=self.cfg['steps'] or not batch.forward_mode.is_decode():return old(worker,batch,*args,**kwargs)
  reqs=tuple(batch.reqs);rids=[r.rid for r in reqs];progress=[len(r.output_ids) for r in reqs]
  wanted=[x+self.n for x in self.cfg['start_progress']]
  if rids!=self.cfg['rids'] or progress!=wanted:
   if self.started:
    self.emit('decode_rejected',reason='cohort_or_progress_changed',rids=rids,progress=progress,wanted=wanted);self.n=self.cfg['steps'];self.flush()
   return old(worker,batch,*args,**kwargs)
  self.started=True;observe_begin=time.monotonic_ns();rows=[]
  for req in reqs:
   key=(req.rid,getattr(req.cache_request_handle,'attempt_id',None))
   if key not in self.inputs:self.inputs[key]=digest_tokens(req.origin_input_ids)
   rows.append({'rid':req.rid,'attempt':key[1],'input_tokens':len(req.origin_input_ids),'input_sha256':self.inputs[key],'output_done':len(req.output_ids),'output_history_sha256':digest_tokens(req.output_ids),'output_limit':req.sampling_params.max_new_tokens})
  owners=[o for o in active.values() if o['id'] in rids]
  # This minimal calibrator covers one unshared reader, no paid native views.
  unsupported=any(o.get('native_reuse') is not None for o in owners) or len(owners)>1
  mapped=sum(o['shape'].missing for o in owners)
  begin=self.event_factory();end=self.event_factory();start=time.monotonic_ns();begin.record()
  result=old(worker,batch,*args,**kwargs) # The only model execution.
  end.record();returned=time.monotonic_ns();runner=worker.model_runner;graph=getattr(runner,'decode_cuda_graph_runner',None);key=getattr(graph,'_replay_graph_key',None);backend=runner.attn_backend
  self.pending.append((begin,end,{'sample':self.n,'forward_iter':batch.forward_iter,'start_ns':start,'returned_ns':returned,'observer_before_ns':start-observe_begin,'rows':rows,'graph_bs':getattr(key,'size',None),'used_graph':result.can_run_cuda_graph,'dense':type(backend.full_attn_backend).__name__,'linear':type(backend.linear_attn_backend).__name__,'prefill_backend':runner.prefill_attention_backend_str,'decode_backend':runner.decode_attention_backend_str,'mapped_tokens':mapped,'private_rids':[o['id'] for o in owners],'unsupported_shared_or_paid_view':unsupported}))
  self.n+=1;return result
 def restore_queued(self,ticket,req,start_ns):
  if not (self.cfg['side']=='restore' or self.cfg.get('measure_restore')) or req.rid not in self.cfg['rids']:return
  if id(ticket) in self.tickets:raise RuntimeError('duplicate live restore ticket observation')
  attempt=getattr(req.cache_request_handle,'attempt_id',None);self.ticket_seq+=1
  self.tickets[id(ticket)]={'rid':req.rid,'attempt':attempt,'sequence':self.ticket_seq,'start_ns':start_ns,'tokens':None,'last_notready_ns':None}
 def restore_admitted(self,ticket,tokens):
  if id(ticket) in self.tickets:self.tickets[id(ticket)]['tokens']=int(tokens)
 def restore_poll(self,tickets,ready):
  if not ready:
   now=time.monotonic_ns()
   for ticket in tickets:
    if id(ticket) in self.tickets:self.tickets[id(ticket)]['last_notready_ns']=now
 def restore_complete(self,tickets,metadata):
  chosen=[self.tickets.pop(id(t)) for t in tickets if id(t) in self.tickets]
  if not chosen:return
  # Reap observes finish_event.query()==true for the complete transfer.
  end=time.monotonic_ns()
  for item in chosen:self.emit('restore_complete',**item,ready_observed_ns=end,group_ticket_count=len(tickets),components=metadata.get('price_components',[]),h2d_bytes=metadata.get('h2d_bytes'),restore_boundary='get-entry-to-all-transfer-finish-event-observed')
  self.flush()

class ProbeSet:
 def __init__(self,cfg,rank,event_factory):
  cases=cfg.get('cases')
  assert isinstance(cases,list) and 1<=len(cases)<=16
  common={k:v for k,v in cfg.items() if k!='cases'}
  self.probes=[Probe(dict(common,**case),rank,event_factory) for case in cases]
  all_rids=[rid for p in self.probes for rid in p.cfg['rids']]
  assert len(set(all_rids))==len(all_rids), 'each case needs distinct RIDs'
 def reap(self):
  for p in self.probes:p.reap()
 def observe(self,old,worker,batch,args,kwargs,active):
  self.reap();rids=[r.rid for r in batch.reqs]
  selected=[p for p in self.probes if any(r in p.cfg['rids'] for r in rids)]
  if len(selected)==1:return selected[0].observe(old,worker,batch,args,kwargs,active)
  if selected:
   for p in selected:p.emit('decode_rejected',reason='different_calibration_cases_co_batched');p.flush()
  return old(worker,batch,*args,**kwargs)
 def restore_queued(self,ticket,req,start_ns):
  for p in self.probes:p.restore_queued(ticket,req,start_ns)
 def restore_admitted(self,ticket,tokens):
  for p in self.probes:p.restore_admitted(ticket,tokens)
 def restore_poll(self,tickets,ready):
  for p in self.probes:p.restore_poll(tickets,ready)
 def restore_complete(self,tickets,metadata):
  for p in self.probes:p.restore_complete(tickets,metadata)

def get():
 global _STATE
 path=os.environ.get('OSDI_TP8_PRICE_PROBE_JSON')
 if not path:return None
 if _STATE is None:
  import torch
  from torch import distributed as dist
  assert dist.is_initialized() and dist.get_world_size()==8
  cfg=json.loads(Path(path).read_text())
  import importlib
  installed={}
  for name,marker in [('rev15_restore','tp8_price_probe.restore_queued'),('rev9_async_host','_price_probe.restore_complete'),('missing_suffix.execution','tp8_price_probe.hold_promotion'),('tp2_prices','TP8_CALIBRATION')]:
   module=importlib.import_module(name);source=Path(module.__file__);raw=source.read_bytes();assert marker.encode() in raw,(name,str(source))
   installed[name]={'path':str(source),'sha256':hashlib.sha256(raw).hexdigest()}
  cfg['actual_imported_instrumentation']=installed
  _STATE=(ProbeSet if 'cases' in cfg else Probe)(cfg,dist.get_rank(),lambda:torch.cuda.Event(enable_timing=True))
 return _STATE

def install(worker_class,scheduler_class):
 if not os.environ.get('OSDI_TP8_PRICE_PROBE_JSON'):return
 old=worker_class.forward_batch_generation;old_next=scheduler_class.get_next_batch_to_run
 if getattr(old,'_tp8_price_probe',False):raise RuntimeError('duplicate price observer')
 @wraps(old)
 def forward(worker,batch,*args,**kwargs):
  p=get()
  if p is None:return old(worker,batch,*args,**kwargs)
  import resident
  return p.observe(old,worker,batch,args,kwargs,resident.ACTIVE)
 @wraps(old_next)
 def next_batch(scheduler,*args,**kwargs):
  p=get()
  if p:
   p.reap()
   cases=p.probes if isinstance(p,ProbeSet) else [p]
   waiting={req.rid for req in scheduler.waiting_queue}
   for case in cases:
    c=case.cfg
    if c.get('prepare_device_cache') and c['focal_rid'] in waiting and not getattr(case,'prepared_device',False):
     assert os.environ.get('OSDI_TP8_CALIBRATION_ONLY')=='1'
     running=getattr(scheduler,'running_batch',None)
     assert not running or not any(not req.finished() for req in running.reqs), 'calibration preparation requires idle cohort'
     import resident
     assert not resident.ACTIVE, 'previous private owner still active'
     from sglang.srt.mem_cache.base_prefix_cache import EvictParams
     result=scheduler.tree_cache.evict(EvictParams(num_tokens=c['native_slots'],mamba_num=c['recurrent_slots']))
     case.prepared_device=True
     case.emit('calibration_device_cache_prepared',rid=c['focal_rid'],requested_native_slots=c['native_slots'],requested_recurrent_slots=c['recurrent_slots'],actual_kv_evicted=result.num_tokens_evicted,actual_mamba_evicted=result.mamba_num_evicted,host_pool_unchanged=True)
     case.flush()
  return old_next(scheduler,*args,**kwargs)
 forward._tp8_price_probe=True;worker_class.forward_batch_generation=forward;scheduler_class.get_next_batch_to_run=next_batch

def restore_queued(ticket,req,start_ns):
 p=get()
 if p:p.restore_queued(ticket,req,start_ns)
def restore_admitted(ticket,tokens):
 p=get()
 if p:p.restore_admitted(ticket,tokens)
def restore_complete(tickets,metadata):
 p=get()
 if p:p.restore_complete(tickets,metadata)

def restore_poll(tickets,ready):
 p=get()
 if p:p.restore_poll(tickets,ready)

def hold_promotion(req):
 if os.environ.get('OSDI_TP8_CALIBRATION_ONLY')!='1':return False
 p=get()
 if p is None:return False
 probes=p.probes if isinstance(p,ProbeSet) else [p]
 for case in probes:
  c=case.cfg
  if c['side']=='rolling' and c['focal_rid']==req.rid:
   i=c['rids'].index(req.rid);end=c['start_progress'][i]+c['steps']
   if len(req.output_ids)<end:
    if not getattr(case,'hold_recorded',False):case.emit('promotion_held_for_calibration',rid=req.rid,until_output_done=end);case.hold_recorded=True
    return True
 return False
