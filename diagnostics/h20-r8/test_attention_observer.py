from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import sys,os,json,ast,hashlib
import torch
sys.dont_write_bytecode=True
repo=Path(sys.argv[1]);sys.path.insert(0,str(repo));import osdi_tp8_live as live
from osdi_tp8_geometry import profile_geometry
rids=('smoke-pure-peer-0','smoke-pure-reader-0','smoke-pure-peer-1','smoke-pure-peer-2')
owner={'id':rids[1],'layers':profile_geometry().dense_ids}
batch=NS(forward_iter=13,seq_lens_cpu=torch.tensor([3,8,1,4]),seq_lens=torch.tensor([3,8,1,4]))
runner=NS(disable_padding=False,_pad_to_bucket=lambda n,bins:next(x for x in bins if x>=n),capture_bs=[1,2,4],seq_len_fill_value=1)
frame=NS(owners=[(1,owner)],graph_bs=4,batch=batch,native_split_runner=runner)
md=NS(kv_indices=torch.arange(16),kv_indptr=torch.tensor([0,3,11,12,16]),num_kv_splits=torch.tensor([9,7,8,6],dtype=torch.int32),attn_logits=torch.empty(4,4,16,256),attn_lse=torch.empty(4,4,16))
plan=NS(rows=[NS(obj=owner if i==1 else None) for i in range(4)],native_decode_splits=torch.tensor([3,7,1,4],dtype=torch.int32))
backend=NS(forward_metadata=md,req_to_token=torch.tensor([[5]]),max_kv_splits=16,use_pdl=False,page_size=256)
def splits(dest,lens):assert lens.tolist()==[3,1,4,1];dest.copy_(lens)
called=[]
def native(q,k,v,out,offs,ids,tiles,norms,cuts,*args,**kwargs):
 assert offs.tolist()==[0,3,4,8,9] and ids.tolist()==[0,1,2,11,12,13,14,15,5]
 assert cuts.tolist()==[3,1,4,1] and q.shape==(4,4,256)
 called.append(True);out.copy_(q)
backend.get_num_kv_splits=splits;backend.decode_attention_fwd=native
q=torch.arange(4).to(torch.bfloat16)[:,None,None].expand(4,4,256).contiguous();out=q.clone();k=torch.randn(16,1,256,dtype=torch.bfloat16);v=k.clone()
originals={name:x.clone() for name,x in [('q',q),('out',out),('k',k),('v',v),('kv_indices',md.kv_indices),('cuts',md.num_kv_splits),('plan_cuts',plan.native_decode_splits)]}
events=[];stubs={'missing_decode_graph':NS(REPLAY_MISSING=NS(get=lambda:frame)),'full_tp':NS(trace_fields=lambda:{}),'resident':NS(write=lambda event,**row:events.append(dict(event=event,**row))),'native_decode_page':NS(eligible=lambda *unused:False),'page_plan':NS(build=None)}
with patch.dict(sys.modules,stubs),patch.dict(os.environ,OSDI_TP8_ATTENTION_DIAGNOSTIC='1'):
 live.mark_diagnostic_frame(13,rids,[3,0,3,3])
 for layer in owner['layers']:live.diagnose_native_peers(backend,NS(layer_id=layer,scaling=1/16),batch,plan,q,k,v,out)
 assert len(events)==12 and all(e['passed'] for e in events)
 assert {e['layer'] for e in events}==set(owner['layers'])
 assert all(e['output_indices']==[3,3,3] and e['actual_splits']==e['stock_splits']==[3,1,4] for e in events)
 live.diagnose_native_peers(backend,NS(layer_id=3,scaling=1/16),batch,plan,q,k,v,out);assert len(events)==12
 for name,x in [('q',q),('out',out),('k',k),('v',v),('kv_indices',md.kv_indices),('cuts',md.num_kv_splits),('plan_cuts',plan.native_decode_splits)]:assert torch.equal(x,originals[name]),name
 batch.forward_iter=14;live.mark_diagnostic_frame(14,rids,[63,0,63,63]);out[2,0,0]+=1
 live.diagnose_native_peers(backend,NS(layer_id=47,scaling=1/16),batch,plan,q,k,v,out)
 assert len(events)==13 and events[-1]['mismatched_bf16_words']==[0,1,0] and not events[-1]['passed']
 assert events[-1]['max_abs']==[0.,1.,0.] and out[2,0,0]==3
 batch.forward_iter=15;live.mark_diagnostic_frame(15,rids,[64,0,64,64]);live.diagnose_native_peers(backend,NS(layer_id=3,scaling=1/16),batch,plan,q,k,v,out);assert len(events)==13
 live.mark_diagnostic_frame(16,rids,[5,0,5,5]);live.diagnose_native_peers(backend,NS(layer_id=3,scaling=1/16),batch,plan,q,k,v,out);assert len(events)==13
 with patch.dict(os.environ,OSDI_TP8_ATTENTION_DIAGNOSTIC='0'):
  live.mark_diagnostic_frame(15,rids,[5,0,5,5]);live.diagnose_native_peers(backend,NS(layer_id=3,scaling=1/16),batch,plan,q,k,v,out);assert len(events)==13
assert live._shared_witness is None
print(json.dumps({'pass':True,'dense_layers':list(owner['layers']),'tests':['all12_layers','row_order','stock_padding','zero_error','injected_difference_visible_not_suppressed','index63_included','index64_excluded','deduplication','stale_frame_rejected','disabled_no_execution','qkv_output_and_metadata_unchanged','original_witness_unmodified'],'kernel_calls':len(called)}))
