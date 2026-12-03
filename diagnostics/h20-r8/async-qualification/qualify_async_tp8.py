"""Re-evaluate archived TP8 evidence under the explicitly requested asynchronous policy.
Writes a new qualification only. Never edits an original audit or releases a run gate.
The 12-layer check covers observed same-Q/K/V frames, not full-model equivalence.
"""
from pathlib import Path
from collections import defaultdict
import argparse,hashlib,json,sys,time
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--full',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--attention',type=Path,required=True);p.add_argument('--timing',type=Path,required=True);p.add_argument('--legacy-stage',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();sys.path.insert(0,str(a.source.resolve()));import evidence
read=lambda q:json.loads(q.read_text())
def sha(q):
 h=hashlib.sha256()
 with q.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
legacy_sha=sha(a.full/'audit.json');old=read(a.full/'audit.json');refaudit=read(a.reference/'audit.json');profile=read(a.full/'profile.json');common=old['all_rank_common'];checks={};inputs={};outcomes={}
for label,root in [('full',a.full),('reference',a.reference)]:
 req,out=read(root/'requests.json'),read(root/'outputs.json');inputs[label]=req;outcomes[label]=out
 checks[label+'_48_complete_sse']=len(req)==len(out)==48 and set(req)==set(out) and all(evidence.verified_sse(root/'sse'/f'{n}.sse',req[n],v) for n,v in out.items())
 drain=read(root/'physical-drain.json');ranks={str(i):read(root/f'rank-{i}-ready.json') for i in range(8)}
 checks[label+'_8rank_fresh_drain']=len(drain['ranks'])==8 and drain['after']>=max(v['ended_ns'] for v in out.values())/1e9 and all(evidence.drain_ok(v) and v['pid']==ranks[str(i)]['pid'] and v['time_unix']>=drain['after'] for i,v in drain['ranks'].items())
checks['identical_full_reference_contract_profile']=inputs['full']==inputs['reference'] and profile==read(a.reference/'profile.json')
checks['original_reference_passed']=refaudit['pass'] is True and old['independent_reference_passed'] is True
checks['all_original_rank_requirements']=set(old['ranks'])==set(map(str,range(8))) and all(v['status']!='失败' and (not v['required'] or v['status']=='已触发') for group in old['ranks'].values() for v in group.values())
checks['all_original_cross_rank_requirements']=all(bool(common[k]) for k in ['ssd','host','forward','successor','private','four_component_final_ack']) and common['cleaner_ranks']==[0] and old['ssd_errors']==[] and isinstance(common['ssd_peak'],(int,float)) and 0<common['ssd_peak']<=profile['ssd_gib']*2**30 and any(not r[2] and r[0].startswith('smoke-pure-reader-') for r in common['private']) and any(r[2]>0 and r[0].startswith('smoke-mixed-reader-') for r in common['private'])
private=[f'{kind}-reader-{i}' for kind in ['pure','mixed'] for i in range(2)]
checks['all_four_private_readers_equal']=all(outcomes['full'][n]['tokens']==outcomes['reference'][n]['tokens'] for n in private)
drift={}
for n,v in outcomes['full'].items():
 x,y=v['tokens'],outcomes['reference'][n]['tokens']
 if x!=y:drift[n]={'first_difference':next((i for i,(u,w) in enumerate(zip(x,y)) if u!=w),None),'lengths':[len(x),len(y)]}
checks['legacy_pair_record_reconciles']=old['paired_token_equality']=={n:outcomes['full'][n]['tokens']==outcomes['reference'][n]['tokens'] for n in outcomes['full']}
# Re-read the original attention diagnostic; no trust in a prose summary.
ready={read(a.attention/f'rank-{i}-ready.json')['pid']:i for i in range(8)};frames=defaultdict(list);counts=defaultdict(int);bad=[]
with (a.attention/'residency.jsonl').open('rb') as f:
 for line in f:
  if b'"tp8_attention_diagnostic"' not in line:continue
  r=json.loads(line);rank=ready.get(r.get('pid'));assert rank==r['tp_rank'];counts[rank]+=1;frames[(rank,r['forward_iter'],tuple(r['output_indices']))].append(r['layer'])
  if not r['passed'] or any(v!=0 for v in r['mismatched_bf16_words']) or any(v!=0 for v in r['max_abs']):bad.append([rank,r['forward_iter'],r['layer']])
layers=list(range(3,48,4));checks['twelve_dense_layers_same_qkv_zero']=set(counts)==set(range(8)) and not bad and all(sorted(v)==layers for v in frames.values()) and all(counts[i]>0 for i in range(8))
checks['attention_diagnostic_original_full_output_reproduced']=all(v['tokens']==outcomes['full'][n]['tokens'] for n,v in read(a.attention/'outputs.json').items())
checks['attention_diagnostic_private_audit_pass']=read(a.attention/'private-branch-check.json')['pass'] is True
v=read(a.timing/'LOCAL_VERIFICATION.json');timing=read(a.timing/'ONE_BEAT_RESULT.json');checks['timing_local_raw_verification']=v['all_payload_sha_verified'] and v['all26_sse_verified'] and v['both8rank_drain_verified'] and v['local_summary_matches_remote']
checks['timing_two_complete_stage_and_lanes']=timing['stage']['phase']=='complete' and timing['stage']['returncode']==0 and all(l['requests']==13 and l['audit']['pass'] for l in timing['lanes'].values())
checks['actual_one_beat_in_all_8ranks']=set(v['actual_onebeat'])==set(map(str,range(8))) and all(x['delta']==[1,1,1,1] and x['both_graph_bs_8'] and x['initial_graph_bs_4'] and x['initial_four_peer_decode_equal'] for x in v['actual_onebeat'].values())
checks['timing_initial_peer_prefill_structures_equal']=all(v['peer_prefill_structures_equal'].values())
checks['timing_ordinary_peer_drift_private_equal']=all(not v['comparisons'][f'pure-peer-{i}']['tokens_equal'] for i in range(4)) and all(v['comparisons'][f'pure-reader-{i}']['tokens_equal'] for i in range(2))
legacy=read(a.legacy_stage);checks['legacy_stage_known_audit_failure_preserved']=legacy['phase']=='failed' and legacy['returncode']==1 and legacy['error']=="RuntimeError('stage command exited 1')" and legacy['holder_restored'] is True and old['pass'] is False and bool(drift)
paths=[a.full/'audit.json',a.reference/'audit.json',a.full/'outputs.json',a.reference/'outputs.json',a.attention/'residency.jsonl',a.timing/'LOCAL_VERIFICATION.json',a.timing/'ONE_BEAT_RESULT.json',a.legacy_stage]
r={'schema':'omnikvs_tp8_async_qualification_v1','node':'230','policy_authority':'User requested H20_TP8_REVIEW_AND_NEXT_STEPS.md Step2; parent explicitly authorized separate qualification after actual timing control','qualification_pass':all(checks.values()),'checks':checks,'old_audit_preserved':{'pass':old['pass'],'sha256':legacy_sha},'old_stage_preserved':legacy,'ordinary_drift_retained':drift,'private_readers':private,'attention_observed_frames_per_rank':{str(i):sum(k[0]==i for k in frames) for i in range(8)},'scope_limits':['same-Q/K/V attention equality covers observed 12-layer frames, not all model computations','timing control proves output sensitivity to one-step batching; it does not identify MoE, NCCL or GDN arithmetic as root cause','old stage remains failed under old all-sequence policy; new qualification does not rewrite historical exit status','only node230 evidence; parent coordinates node224 and any formal release'],'formal_gate_release_performed':False,'evidence_sha256':{str(q.resolve()):sha(q) for q in paths},'epoch':time.time()}
assert sha(a.full/'audit.json')==legacy_sha and a.output.resolve()!=(a.full/'audit.json').resolve();a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n');print(json.dumps({'qualification_pass':r['qualification_pass'],'checks':checks},ensure_ascii=False));sys.exit(0 if r['qualification_pass'] else 2)
