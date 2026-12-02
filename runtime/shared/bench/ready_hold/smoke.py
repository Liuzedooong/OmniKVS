"""Production-env CPU smoke: real imports and synthetic receipt only.

Requires immutable run-source mounts and starts after sitecustomize. No model,
GPU work or data transfer is performed. Native binding is separately verified
by the nested restore smoke; this does not validate state payload numerics.
"""
import json,os,runpy,sys,types
from pathlib import Path
import torch
if torch.cuda.is_initialized():raise RuntimeError('CPU smoke unexpectedly initialized CUDA')
runpy.run_path('/work/bench/checkpoint_pool/smoke.py',run_name='__main__')
import ready_hold,rev15_observability
from sglang.srt.mem_cache.hicache_storage import PoolName
if not getattr(rev15_observability.snapshot,'_ready_hold_wrapped',False):
    raise RuntimeError('ready hold drain observer not installed')
policy=os.environ['READY_HOLD_MODE'];expected=json.loads(os.environ['OSDI_READY_HOLD_MANIFEST'])
if expected.get('policy')!=policy:raise RuntimeError('hold policy mismatch')
rows=[json.loads(x) for x in Path(os.environ['REV15_TRACE']).read_text().splitlines()]
rows=[r for r in rows if r.get('event')=='osdi_ready_hold_verified' and r.get('pid')==os.getpid()]
if len(rows)!=1 or rows[0].get('hold')!=expected:raise RuntimeError('hold module import event missing')
class Handle:rid='smoke';attempt_id=0
class Tree:
    tp_world_size=1;pp_size=1;host_memory_mode='cache';buffer_pipeline=None;page_size=1
    def __init__(self):
        self.tree_core=types.SimpleNamespace(is_root=lambda n:n==0);self.live=[]
    def inc_host_lock_ref(self,node):
        self.live.append(node);return types.SimpleNamespace(to_dec_params=lambda:node)
    def dec_host_lock_ref(self,node,params):
        if node!=params:raise RuntimeError('receipt mismatch')
        self.live.remove(node)
tree=Tree();op=types.SimpleNamespace(handle=Handle(),id=7,storage_start=0,completed_tokens=1,hash_value=['smoke'],
    pool_transfers=[types.SimpleNamespace(name=PoolName.MAMBA,keys=['smoke'])],
    pool_storage_result=types.SimpleNamespace(extra_pool_hit_pages={PoolName.MAMBA:1}))
result=types.SimpleNamespace(prefix_len=0,host_insert_dropped=False,inserted_host_node=10,mamba_exist=False)
token=ready_hold.try_hold_ready(tree,op,result,1,0)
if policy=='on':
    if not token or tree.live!=[10]:raise RuntimeError('on did not acquire synthetic hold')
    if not ready_hold.release_generation(tree,op.handle,token,'smoke') or tree.live:raise RuntimeError('synthetic receipt not released')
else:
    if token or tree.live or hasattr(tree,'_ready_holds'):raise RuntimeError('off unexpectedly acquired a hold')
events=[json.loads(x) for x in Path(os.environ['READY_HOLD_TRACE']).read_text().splitlines()]
elig=[r for r in events if r.get('event')=='ready_hold_eligibility' and r.get('rid')=='smoke']
if len(elig)!=1 or elig[0].get('eligible') is not True or elig[0].get('mode')!=policy:
    raise RuntimeError('shared eligibility evidence missing')
print(json.dumps({'status':'PASS','mode':os.environ['REV15_MODE'],'hold_policy':policy,
                  'synthetic_receipt_only':True,'native_state_payload_tested':False,
                  'cuda_initialized':torch.cuda.is_initialized()},sort_keys=True))
