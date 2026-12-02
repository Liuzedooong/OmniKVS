"""Pure validation and official LongBench QA scoring for the isolated candidate."""
import ast
from collections import Counter
import hashlib
import json
import re
import string
from pathlib import Path

METRICS_SHA='e22e2a2662e0f7e683137fa3541f64edb6a801e9138d16d2f3459a6ab9941323'


def canonical(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha_bytes(data):return hashlib.sha256(data).hexdigest()
def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def load_samples(sample_path,manifest_path,protocol_path,pilot=False):
    manifest=json.loads(Path(manifest_path).read_text());protocol=json.loads(Path(protocol_path).read_text())
    if sha_file(manifest_path)!=protocol['selection_manifest_sha256'] or sha_file(sample_path)!=protocol['samples_sha256'] or manifest['sample_sha256']!=protocol['samples_sha256']:
        raise ValueError('frozen QA sample/manifest SHA mismatch')
    rows=[json.loads(x) for x in Path(sample_path).read_text().splitlines() if x]
    if len(rows)!=12 or [r['id'] for r in rows]!=[r['id'] for r in manifest['selected']]:raise ValueError('selected sample cohort drift')
    if len({r['id'] for r in rows})!=12 or Counter(r['dataset'] for r in rows)!={'hotpotqa':8,'qasper':4}:
        raise ValueError('selected QA cohort identity/count invalid')
    for r,m in zip(rows,manifest['selected']):
        ids=r['input_ids'];p=len(ids);l=(2*p//3//256)*256+1
        if not ids or any(type(x) is not int or x<0 for x in ids) or p!=r['input_tokens'] or l!=r['prefix_tokens'] or p+r['max_new_tokens']>45056:
            raise ValueError('bad input token/prefix geometry')
        if sha_bytes(json.dumps(ids,separators=(',',':')).encode())!=r['input_ids_sha256'] or any(r.get(k)!=m.get(k) for k in ('id','dataset','input_tokens','prefix_tokens','max_new_tokens','prompt_sha256','input_ids_sha256')):
            raise ValueError('sample metadata or token digest mismatch')
        if not isinstance(r['answers'],list) or not r['answers'] or not all(isinstance(x,str) for x in r['answers']):raise ValueError('missing reference answers')
    # The pilot is predetermined; full workload starts with exactly the same two.
    byid={r['id']:r for r in rows};pilot_ids=protocol['pilot_cases']
    if len(pilot_ids)!=2 or len(set(pilot_ids))!=2 or any(x not in byid for x in pilot_ids):raise ValueError('bad pilot identities')
    ordered=[byid[x] for x in pilot_ids]+[r for r in rows if r['id'] not in pilot_ids]
    return (ordered[:2] if pilot else ordered),protocol


def snapshot_valid(row,kind):
    if row.get('event')!=kind or row.get('result') is not True or row.get('observation_error'):return False
    s=row.get('snapshot') or {};pools=s.get('host_pools')
    if s.get('tree_total_size')!=[0,0] or not isinstance(s.get('tree_root_handle'),str) or not isinstance(pools,list) or not pools:
        return False
    if any(type(p.get('available')) is not int or type(p.get('capacity')) is not int or p['capacity']<=0 or p['available']!=p['capacity'] for p in pools):return False
    pending=s.get('pending')
    if not isinstance(pending,dict) or not pending or any(type(v) is not int or v!=0 for v in pending.values()):return False
    if not isinstance(s.get('open_cache_files'),list):return False
    if kind=='qa_storage_clear_observed' and s['open_cache_files']!=[]:return False
    if kind=='qa_flush_observed' and row.get('root_handle_changed') is not True:return False
    if kind=='qa_storage_clear_observed' and s.get('storage_existence_entries')!=0:return False
    return True


def official_qa_score(metric_path):
    """Compile unchanged official QA functions; unrelated optional deps are unused."""
    path=Path(metric_path)
    if sha_file(path)!=METRICS_SHA:raise ValueError('official LongBench metrics source SHA mismatch')
    tree=ast.parse(path.read_text());wanted={'normalize_answer','f1_score','qa_f1_score'}
    nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in wanted]
    if {n.name for n in nodes}!=wanted:raise ValueError('official QA functions missing')
    env={'re':re,'string':string,'Counter':Counter}
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),env)
    return env['qa_f1_score']


def max_gold_score(score,prediction,answers):
    if not isinstance(prediction,str) or not answers:raise ValueError('missing prediction or gold answers')
    return max(score(prediction,a) for a in answers)
