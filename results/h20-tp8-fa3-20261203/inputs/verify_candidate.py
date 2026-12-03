from pathlib import Path
import ast,json,math,sys,hashlib,time
D=Path(__file__).resolve().parent;I=D.parent;L=I.parent;sys.path.insert(0,str(D/'frozen-builder'));import agentx_plan as a
plan=json.loads((D/'plan.json').read_text());projection=json.loads((D/'projection.json').read_text());compiled,_=a.build(I/'weka-traces.jsonl',plan,393216,1.0,pilot=False);raw=(D/'wire.json').read_bytes();wire=json.loads(raw);assert hashlib.sha256(raw).hexdigest()==projection['wire_sha256'];assert len(compiled)==len(wire)==156
assert len({r['trace'] for r in plan['suggested_plan']})==len(plan['suggested_plan'])==28
old={r['trace'] for n in ['plan-v01.json','plan-v02.json'] for r in json.loads((I/n).read_text())['suggested_plan']};assert not old.intersection(r['trace'] for r in plan['suggested_plan'])
origin=min(x[2] for x in compiled);edges=joins=0
for got,(expected,row,start,end,role) in zip(wire,compiled):
 expected=dict(expected,arrival_s=(start-origin)/1000)
 assert {k:v for k,v in got.items() if k!='input_ids'}==expected
 assert len(got['input_ids'])==row.inputs and got['max_new_tokens']==row.outputs
 assert len(got['input_ids'])+got['max_new_tokens']<=262144
 edges+=len(got['after']);joins+=got['join']
# Execute the production wire validator in isolation, not a test imitation.
source=(L/'github-progress-publish/workload.py').read_text();tree=ast.parse(source);fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate_replay');ns={'json':json,'math':math,'require':a.require,'profile_geometry':a.profile_geometry,'EVENT_FIELDS':{'start':'start_mono_ns','first_token':'first_mono_ns','end':'ended_mono_ns'}};exec(compile(ast.Module(body=[fn],type_ignores=[]),'production_validate_replay','exec'),ns);assert len(ns['validate_replay'](raw,{'context':262144}))==156
result={'pass':True,'wire_sha256':projection['wire_sha256'],'requests':len(wire),'source_windows':28,'source_trace_ids_unique':True,'excludes_both_prior_pilot_plans':True,'all_source_input_output_lengths_preserved':True,'all_causal_edges_and_tool_waits_preserved':True,'edges':edges,'joins':joins,'production_validate_replay_pass':True,'production_validator_source_sha256':hashlib.sha256(source.encode()).hexdigest(),'not_gpu_executed':True,'epoch':time.time()};(D/'VERIFICATION.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
