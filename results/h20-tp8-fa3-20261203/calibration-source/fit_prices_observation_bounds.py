"""Fit four scalars only from complete TP8 paired/restore diagnostic receipts."""
from pathlib import Path
import argparse,hashlib,json,math,statistics

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()

def load_case(path,side):
 by_rank={};config=None;hashes={}
 for rank in range(8):
  p=Path(path)/('rank-%d.jsonl'%rank);rows=[json.loads(x) for x in p.read_text().splitlines()];hashes[str(p)]=sha(p)
  identities=[x for x in rows if x['event']=='probe_identity'];assert len(identities)==1
  c=identities[0]['config'];assert c['side']==side and c['tp_size']==8 and c['backend']==['fa3','flashinfer']
  assert not any(x['event']=='decode_rejected' for x in rows)
  if config is None:config=c
  assert c==config and all(x['rank']==rank for x in rows)
  by_rank[rank]=rows
 return config,by_rank,hashes

def decode(path,side):
 cfg,by_rank,hashes=load_case(path,side);steps={};rates=[];gpu=[];overhead=[]
 for rank,rows in by_rank.items():
  s=sorted((x for x in rows if x['event']=='decode_step'),key=lambda x:x['sample']);assert len(s)==cfg['steps']>=8 and [x['sample'] for x in s]==list(range(len(s)))
  assert sum(x['event']=='decode_complete' for x in rows)==1
  for i,x in enumerate(s):
   assert x['used_graph'] and x['graph_bs'] is not None and not x['unsupported_shared_or_paid_view']
   assert x['prefill_backend']==x['decode_backend']==cfg.get('carrier_backend','triton') # v05 uses Triton class/CLI carrier with actual patched FA3 dispatch; bind backend proof separately.
   assert [r['output_done'] for r in x['rows']]==[p+i for p in cfg['start_progress']]
   assert all(r['attempt'] is not None for r in x['rows'])
   assert x['gpu_ms']>0 and x['start_ns']<x['returned_ns']
   if side=='native':assert x['mapped_tokens']==0 and x['private_rids']==[]
   else:assert x['mapped_tokens']>0 and x['private_rids']==[cfg['focal_rid']]
  assert len({x['graph_bs'] for x in s})==1
  steps[rank]=s;rates.append((s[-1]['start_ns']-s[0]['start_ns'])/(len(s)-1)/1e9);gpu.append(statistics.mean(x['gpu_ms'] for x in s)/1000);overhead.append(max(x['observer_before_ns'] for x in s[1:])/1e9)
 signature=lambda s:[(x['rows'],x['graph_bs'],x['mapped_tokens'],x['private_rids']) for x in s]
 assert all(signature(s)==signature(steps[0]) for s in steps.values())
 return dict(config=cfg,steps=steps[0],step_s=max(rates),gpu_step_s=max(gpu),observer_before_s=max(overhead),hashes=hashes)

def control_witness(path,cfg,action):
 path=Path(path);rank_by_pid={}
 for p in path.parent.glob('rank-*-ready.json'):
  r=json.loads(p.read_text());rank_by_pid[r['pid']]=r['rank']
 seen=set()
 with path.open() as f:
  for line in f:
   if 'history_tp2_price_probe' not in line:continue
   r=json.loads(line);scope=r.get('scope',[])
   if r.get('event')=='history_tp2_price_probe' and r.get('site')=='admission' and scope and scope[0]==cfg['focal_rid'] and r.get('fixed_action')==action:
    rank=r.get('tp_rank',rank_by_pid.get(r.get('pid')));assert rank is not None;seen.add(rank)
 assert seen==set(range(8)), 'missing eight-rank real admission override witness'
 return {str(path):sha(path)}

def pair(spec):
 a,b=decode(spec['native'],'native'),decode(spec['rolling'],'rolling');ca,cb=a['config'],b['config'];assert ca['identity']==cb['identity'] and ca['pair_id']==cb['pair_id']
 assert ca['rids']==cb['rids'] and ca['start_progress']==cb['start_progress'] and ca['steps']==cb['steps']
 shape=lambda x:([{k:v for k,v in r.items() if k!='output_history_sha256'} for r in x['rows']],x['graph_bs'])
 assert [shape(x) for x in a['steps']]==[shape(x) for x in b['steps']], 'initial input/progress/real batch mismatch'
 history_differences=[{'sample':x['sample'],'rids':[u['rid'] for u,v in zip(x['rows'],y['rows']) if u['output_history_sha256']!=v['output_history_sha256']]} for x,y in zip(a['steps'],b['steps'])]
 history_differences=[x for x in history_differences if x['rids']]
 tokens={x['mapped_tokens'] for x in b['steps']};assert len(tokens)==1
 hashes={**a['hashes'],**b['hashes'],**control_witness(spec['native_control_log'],ca,'native'),**control_witness(spec['rolling_control_log'],cb,'rolling')}
 return dict(tokens=tokens.pop(),native_s=a['step_s'],rolling_s=b['step_s'],delta_s=b['step_s']-a['step_s'],role=spec['role'],order=spec['order'],identity=ca['identity'],history_differences=history_differences,comparison_scope='same input/cohort/progress; autoregressive histories may differ, not bitwise state equivalence',hashes=hashes,observer_before_s=max(a['observer_before_s'],b['observer_before_s']))

def restore(spec,max_bracket_fraction):
 cfg,ranks,hashes=load_case(spec['path'],spec.get('side','restore'));samples=[];tokens=[];brackets=[];lower_sources=[]
 for rank,rows in ranks.items():
  events=[x for x in rows if x['event']=='restore_complete'];assert len(events)==1
  x=events[0];assert x['group_ticket_count']==1 and x['tokens'] and x['tokens']%256==0 and x['attempt'] is not None
  assert x['restore_boundary']=='get-entry-to-all-transfer-finish-event-observed'
  # A completed transfer can already be ready at its first actual query.
  # Its new-ticket get entry predates transfer submission and is a conservative
  # lower bound; do not invent a false event query or claim a narrow bracket.
  lower=x['last_notready_ns'] if x['last_notready_ns'] is not None else x['start_ns']
  lower_sources.append('last-false-finish-event-query' if x['last_notready_ns'] is not None else 'get-entry-before-transfer-submission')
  assert x['start_ns']<=lower<=x['ready_observed_ns']
  duration=(x['ready_observed_ns']-x['start_ns'])/1e9;bracket=(x['ready_observed_ns']-lower)/1e9
  assert duration>0;brackets.append(bracket)
  if max_bracket_fraction is not None:assert bracket/duration<=max_bracket_fraction, 'restore ready polling bracket too wide'
  actual=sorted((r['pool'],r['code'],r['slots'],r['page_size'],r['layers']) for r in x['components'])
  expected=sorted([('OptimizedMHAHost',1,x['tokens']//256,256,12)]*2+[('OptimizedMambaHost',2,1,1,36),('OptimizedMambaHost',0,1,1,36)]*2)
  assert actual==expected, 'actual K/V and two recurrent/conv destinations do not match the frozen Qwen runtime'
  samples.append(duration);tokens.append(x['tokens'])
 assert len(set(tokens))==1
 return dict(tokens=tokens[0],seconds=max(samples),role=spec['role'],identity=cfg['identity'],hashes=hashes,ready_observed_upper_bound=True,poll_bracket_s=brackets,poll_bracket_lower_bound_sources=lower_sources,first_query_already_ready_count=lower_sources.count('get-entry-before-transfer-submission'))

def estimate(pairs,restores,tolerance):
 train=[x for x in pairs if x['role']=='fit'];test=[x for x in pairs if x['role']=='holdout'];rt=[x for x in restores if x['role']=='fit'];rh=[x for x in restores if x['role']=='holdout']
 assert len({x['tokens'] for x in train})>=3 and test and {x['order'] for x in train}=={'AB','BA'}
 assert len({x['tokens'] for x in rt})>=3 and rh
 native=statistics.median(x['native_s'] for x in train);mapped=sum(x['tokens']*x['delta_s'] for x in train)/sum(x['tokens']**2 for x in train)
 mx=statistics.mean(x['tokens'] for x in rt);my=statistics.mean(x['seconds'] for x in rt);slope=sum((x['tokens']-mx)*(x['seconds']-my) for x in rt)/sum((x['tokens']-mx)**2 for x in rt);fixed=my-slope*mx
 coefficients=dict(native_step_s=native,mapped_extra_s_per_token=mapped,restore_fixed_s=fixed,restore_s_per_token=slope);assert all(math.isfinite(v) and v>0 for v in coefficients.values()), 'non-positive/invalid fit; no prices emitted'
 errors={'native':[abs(native-x['native_s'])/x['native_s'] for x in pairs],'mapped':[abs(mapped*x['tokens']-x['delta_s'])/abs(x['delta_s']) if x['delta_s'] else None for x in pairs],'restore':[abs(fixed+slope*x['tokens']-x['seconds'])/x['seconds'] for x in restores]}
 if tolerance is not None:assert all(all(x is not None and x<=tolerance for x in v) for v in errors.values()), ('shape/held-out residual exceeds explicit tolerance',errors)
 return coefficients,errors

def main():
 p=argparse.ArgumentParser();p.add_argument('manifest',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--max-relative-error',type=float);p.add_argument('--max-poll-bracket-fraction',type=float);a=p.parse_args();m=json.loads(a.manifest.read_text());assert (a.max_relative_error is None or 0<a.max_relative_error<1) and (a.max_poll_bracket_fraction is None or 0<a.max_poll_bracket_fraction<1)
 pairs=[pair(s) for s in m['pairs']];restores=[restore(s,a.max_poll_bracket_fraction) for s in m['restores']];identity=pairs[0]['identity'];assert all(x['identity']==identity for x in pairs+restores)
 for key in ['model_sha256','source_sha256','profile_sha256','backend_evidence_sha256']:assert len(identity[key])==64 and all(c in '0123456789abcdef' for c in identity[key])
 coeff,errors=estimate(pairs,restores,a.max_relative_error);a.out.mkdir(parents=True,exist_ok=False);report=dict(identity=identity,coefficients=coeff,relative_errors=errors,pairs=pairs,restores=restores,manifest_sha256=sha(a.manifest),limits=dict(max_relative_error=a.max_relative_error,max_poll_bracket_fraction=a.max_poll_bracket_fraction),measurement='same-cohort wall cadence; actual all-rank model forward and restore-ready upper bounds; diagnostic instrumentation included');(a.out/'FIT_EVIDENCE.json').write_text(json.dumps(report,indent=2));coeff['evidence']=str((a.out/'FIT_EVIDENCE.json').resolve())+'#sha256='+sha(a.out/'FIT_EVIDENCE.json');(a.out/'prices.json').write_text(json.dumps(coeff,indent=2));print(json.dumps({'prices':str(a.out/'prices.json'),'evidence_sha256':sha(a.out/'FIT_EVIDENCE.json')}))
if __name__=='__main__':main()
