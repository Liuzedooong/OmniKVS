"""Pre-model real FA3 and indexed GDN smoke including padding and CUDA Graph."""
import json,os
from pathlib import Path
import torch
from backend_study_fa3 import _call_fa3_raw
from backend_study_gdn_decode import indexed_decode
from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import _get_flashinfer_gdn_kernels
available,prefill,mtp,decode,mtpbf16=_get_flashinfer_gdn_kernels()
assert available and callable(prefill) and callable(decode)
torch.manual_seed(42)
device='cuda';dtype=torch.bfloat16
q=torch.randn(2,4,256,device=device,dtype=dtype);k=torch.randn(1,256,1,256,device=device,dtype=dtype);v=torch.randn_like(k)
pages=torch.zeros((1,1),device=device,dtype=torch.int32);lens=torch.tensor([8],device=device,dtype=torch.int32);offs=torch.tensor([0,2],device=device,dtype=torch.int32)
actual=_call_fa3_raw(q,k,v,pages,lens,offs,2,256**-0.5,causal=False)
qq=q.permute(1,0,2).float();kk=k[0,:8].transpose(0,1).repeat_interleave(4,0).float();vv=v[0,:8].transpose(0,1).repeat_interleave(4,0).float()
ref=torch.nn.functional.scaled_dot_product_attention(qq,kk,vv).permute(1,0,2).to(dtype)
assert torch.isfinite(actual).all()
torch.testing.assert_close(actual,ref,atol=0.01,rtol=0.02)
fa3_error=float((actual.float()-ref.float()).abs().max())
rows=5;qg=torch.randn(rows,1,2,128,device=device,dtype=dtype);kg=torch.randn_like(qg);vg=torch.randn(rows,1,8,128,device=device,dtype=dtype)
a=torch.zeros(rows,1,8,device=device,dtype=dtype);b=torch.zeros_like(a);A=torch.zeros(8,device=device,dtype=torch.float32);dt=torch.zeros_like(A)
initial=torch.randn(4,8,128,128,device=device,dtype=torch.float32)*.01;pool=initial.clone();slots=torch.tensor([3,1,-1,-1,0],device=device,dtype=torch.int32)
def call():return indexed_decode(decode,q=qg,k=kg,v=vg,a=a,b=b,A_log=A,dt_bias=dt,pool=pool,slots=slots)
result=call();torch.cuda.synchronize();assert torch.isfinite(result[:2]).all();assert torch.equal(pool[[0,2]],initial[[0,2]])
refpool=initial.clone();single=indexed_decode(decode,q=qg[:2].contiguous(),k=kg[:2].contiguous(),v=vg[:2].contiguous(),a=a[:2].contiguous(),b=b[:2].contiguous(),A_log=A,dt_bias=dt,pool=refpool,slots=slots[:2].contiguous());torch.cuda.synchronize()
torch.testing.assert_close(result[:2],single,atol=.002,rtol=.02);torch.testing.assert_close(pool,refpool,atol=1e-5,rtol=1e-5)
# Warm on another stream before capture, then reset state outside graph.
stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):call();call()
torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize();pool.copy_(initial)
graph=torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):gr=call()
pool.copy_(initial);graph.replay();torch.cuda.synchronize()
assert torch.equal(pool[[0,2]],initial[[0,2]])
torch.testing.assert_close(pool,refpool,atol=1e-5,rtol=1e-5);torch.testing.assert_close(gr[:2],single,atol=.002,rtol=.02)
r={'pass':True,'sm':torch.cuda.get_device_capability(),'fa3_max_abs_vs_fp32_sdpa_bf16':fa3_error,'gdn_padding_state_untouched':True,'gdn_padded_vs_unpadded_agree':True,'gdn_cuda_graph_replay_pass':True,'scope':'tiny kernel probe, not 122B end-to-end qualification','cutlass_pythonpath':os.environ.get('PYTHONPATH')}
Path('/run/osdi/backend-gpu-probe.json').write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
