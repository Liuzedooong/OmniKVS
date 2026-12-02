"""Test mixed and long-suffix causal FA3 on the previous live Qwen checkpoint."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from natural_pressure import hq_service as hq
from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache
from resident_fa3 import attend


def main():
    torch.manual_seed(20261123)
    raw=torch.load('/work/analysis/osdi-hq-live-decode-20261123/r3/live-frame-and-q.pt',weights_only=True)
    src=torch.stack([raw['hichq4_k'],raw['hichq4_v']]).cuda().contiguous()
    cfg=SimpleNamespace(ACTIVE={3:dict(frames=src,layers=list(range(16)))},
                        FA_WORK=torch.empty((2,17,256,4,256),dtype=torch.bfloat16,device='cuda'),
                        COUNTS=dict(fa3=0,mixed_fa3=0))
    sys.modules['resident']=cfg
    k,v=torch.randn((2,40,256,4,256),dtype=torch.bfloat16,device='cuda')
    table=torch.randperm(36,dtype=torch.int32,device='cuda').view(2,18)
    # Make three physical suffix pages available on row 1 independently of row 0.
    table=torch.cat((table,torch.tensor([[36],[37]],dtype=torch.int32,device='cuda')),dim=1)
    one=256*4*256
    for side,cache in zip(src,(k,v)):
        decoded=torch.empty((16,one),dtype=torch.bfloat16,device='cuda')
        hq.decode_range(side,decoded,one*16,7*one,one)
        cache.index_copy_(0,table[1,:16].long(),decoded.reshape(16,256,4,256))
    cases=[]
    for suffix in (64,600):
        table_ref=table.clone()
        lens=[1100,4096+suffix]
        q=torch.randn((42,24,256),dtype=torch.bfloat16,device='cuda')
        args=dict(q=q,k_cache=k,v_cache=v,page_table=table_ref,cache_seqlens=torch.tensor(lens,dtype=torch.int32,device='cuda'),
                  cu_seqlens_q=torch.tensor([0,11,42],dtype=torch.int32,device='cuda'),cu_seqlens_k_new=None,
                  max_seqlen_q=31,softmax_scale=256**-.5,causal=True,window_size=(-1,-1),softcap=0.,
                  return_softmax_lse=False,num_splits=1,out=None,ver=3)
        target=flash_attn_with_kvcache(**args)
        # No usable native page reference for any historical page in the packed row.
        masked=table.clone();masked[1,:16]=39
        args['page_table']=masked
        batch=SimpleNamespace(req_pool_indices=torch.tensor([4,3],device='cuda'))
        got=attend(batch,SimpleNamespace(layer_id=7),**args)
        delta=(got.float()-target.float())
        rel=float(delta[11:].norm()/target[11:].float().norm())
        native=float(delta[:11].abs().max())
        assert native==0 and rel<.007 and torch.isfinite(got).all()
        cases.append(dict(suffix=suffix,q=[11,31],native_max_diff=native,
                          packed_rel_l2=rel,packed_max_abs=float(delta[11:].abs().max())))
    return dict(status='PASS',cases=cases,counts=cfg.COUNTS,work_bytes=cfg.FA_WORK.nbytes,
                source_sha256=hashlib.sha256(Path(__file__).with_name('resident_fa3.py').read_bytes()).hexdigest())

if __name__=='__main__':
    print(json.dumps(main()))
