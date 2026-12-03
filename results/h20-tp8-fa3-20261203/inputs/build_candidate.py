from pathlib import Path
import hashlib,json,random,sys,shutil,time
D=Path(__file__).resolve().parent;I=D.parent;L=I.parent;CODE=D/'frozen-builder';CODE.mkdir(exist_ok=True)
for n in ['agentx_plan.py','osdi_tp8_geometry.py']:
 p=CODE/n
 if not p.exists():shutil.copyfile(L/'github-progress-publish'/n,p)
(CODE/'config').mkdir(exist_ok=True)
if not (CODE/'config/qwen35-122b.json').exists():shutil.copyfile(L/'github-progress-publish/config/qwen35-122b.json',CODE/'config/qwen35-122b.json')
sys.path.insert(0,str(CODE));import agentx_plan as a
SEED=20261203;rng=random.Random(SEED);scan=json.loads((I/'agentx-scan.json').read_text());excluded={x['trace'] for n in ['plan-v01.json','plan-v02.json'] for x in json.loads((I/n).read_text())['suggested_plan']};used=set(excluded)
forks=sorted((x for x in scan['candidates']['fork'] if x['trace'] not in used and 18<=x['calls']<=35 and x['span_ms']<=600000),key=lambda x:(x['shared_tokens'],x['trace'],x['begin']))
selected=[];fork_selection=[]
for i in range(4):
 bucket=[x for x in forks[len(forks)*i//4:len(forks)*(i+1)//4] if x['trace'] not in used];f=dict(rng.choice(bucket));used.add(f['trace']);fork_selection.append(f);focus=300000+i*240000;f['offset_ms']=focus-f['focus_ms'];selected.append(f)
 returns=[x for x in scan['candidates']['return'] if x['trace'] not in used and 30000<=x['return_gap_ms']<=180000 and x['span_ms']<=300000]
 for j in range(2):
  choices=[x for x in returns if x['trace'] not in used];q=dict(rng.choice(choices));used.add(q['trace']);q['offset_ms']=focus+30000+j*60000-q['focus_ms'];selected.append(q)
 peers=[x for x in scan['candidates']['peer'] if x['trace'] not in used and 15000<=x['span_ms']<=90000]
 for j in range(4):
  choices=[x for x in peers if x['trace'] not in used];q=dict(rng.choice(choices));used.add(q['trace']);q['offset_ms']=focus-60000+j*60000-q['focus_ms'];selected.append(q)
plan={'source_sha256':scan['source_sha256'],'context':scan['context'],'suggested_plan':selected,'seed':SEED,'pilot':False,'selection_note':'4 disjoint source forks stratified by eligible shared-prefix quartile; 8 independent 30-180s return windows and 16 independent ordinary peer chains. All source trace IDs unique and exclude both prior v01/v02 plans; each entire source window and internal causal/tool wait retained. Four rolling arrival episodes separated by 240s; no duplicated pilot requests. Candidate only, no GPU execution.'}
(D/'plan.json').write_text(json.dumps(plan,indent=2));compiled,projection=a.build(I/'weka-traces.jsonl',plan,393216,1.0,pilot=False);assert 100<=len(compiled)<=200
# Shift the whole workload clock once; retain every edge and within-session time.
origin=min(x[2] for x in compiled);compiled=[(dict(w,arrival_s=(start-origin)/1000),row,start-origin,end-origin,role) for w,row,start,end,role in compiled]
projection.update(requests=len(compiled),output_tokens=sum(row.outputs for _,row,*_ in compiled),input_tokens=sum(row.inputs for _,row,*_ in compiled),clock_origin_shift_ms=origin,first_arrival_s=min(w['arrival_s'] for w,*_ in compiled),last_arrival_s=max(w['arrival_s'] for w,*_ in compiled),all_source_traces_unique=True,excluded_prior_trace_ids=sorted(excluded),selection_seed=SEED,pilot=False)
wire=D/'wire.json';assert not wire.exists();a.write_wire(wire,compiled)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
projection['wire_sha256']=sha(wire);projection['wire_bytes']=wire.stat().st_size;(D/'projection.json').write_text(json.dumps(projection,indent=2));(D/'source-selection.json').write_text(json.dumps({'source':json.loads((I/'source.json').read_text()),'scan_sha256':sha(I/'agentx-scan.json'),'plan_sha256':sha(D/'plan.json'),'builder_sha256':{p.name:sha(p) for p in CODE.glob('*.py')},'excluded_traces':sorted(excluded),'selected_windows':selected,'roles':{role:sum(x['role']==role for x in selected) for role in ['fork','return','peer']},'seed':SEED,'global_clock_shift_ms':origin,'epoch':time.time()},indent=2));print(json.dumps(projection),flush=True)
