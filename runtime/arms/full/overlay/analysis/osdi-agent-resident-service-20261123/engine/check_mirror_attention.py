"""Check causal position, live-native and reclaimed-native cases against native FA3."""
import json
from types import SimpleNamespace

import torch
from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache
from natural_pressure import hq_service as hq
from mirror_attention import packed_row
import resident_fa3

# This probe can import the original consumer directly outside a worker overlay.
if not hasattr(resident_fa3, "_workspace_only_row"):
    resident_fa3._workspace_only_row = resident_fa3._packed_row


def main():
    torch.manual_seed(20261124)
    saved = torch.load("/work/analysis/osdi-hq-live-decode-20261123/r3/live-frame-and-q.pt",
                       weights_only=True)
    frames = torch.stack([saved["hichq4_k"], saved["hichq4_v"]]).cuda().contiguous()
    p, h, d = 256, 4, 256
    n = p*h*d
    layer = 7
    work = torch.empty((2,18,p,h,d), dtype=torch.bfloat16, device="cuda")
    decoded = torch.empty((2,16,p,h,d), dtype=torch.bfloat16, device="cuda")
    for bank, side in zip(frames,decoded,strict=True):
        hq.decode_range(bank,side.view(16,n),16*n,layer*n,n)
    cases=[]
    for live, qlength, tail in ((0,1,600), (7,1,600), (7,31,600),(7,31,64),(16,1,64)):
        for materialization in ("matching-HQ","original-BF16"):
            page_ids = torch.randperm(20, device="cuda", dtype=torch.int32)
            cache = torch.randn((2,21,p,h,d), dtype=torch.bfloat16, device="cuda")
            values = decoded.clone()
            if materialization == "original-BF16":
                # A deliberately distinct legal prefix is checked against the
                # mixed golden from exactly the bytes this step should consume.
                values[:,:live].add_(0.03125)
            for native, reference in zip(cache,values,strict=True):
                native.index_copy_(0,page_ids[:16].long(),reference)
            query = torch.randn((qlength,24,d), dtype=torch.bfloat16,device="cuda")
            seqlen=16*p+tail
            kwargs=dict(q=query,k_cache=cache[0],v_cache=cache[1],page_table=page_ids[None,:],
                        cache_seqlens=page_ids.new_tensor([seqlen]),cu_seqlens_q=page_ids.new_tensor([0,qlength]),
                        max_seqlen_q=qlength,softmax_scale=d**-.5,causal=True,window_size=(-1,-1),
                        softcap=0.,ver=3)
            golden=flash_attn_with_kvcache(**kwargs)
            # Recycle every nonborrowed native history page. A stale physical
            # pointer would now yield NaNs in the observable output.
            cache.index_fill_(1,page_ids[live:16].long(),float("nan"))
            table=page_ids.clone()[None,:]
            table[:,:16]=20
            obj=dict(frames=frames,layers=list(range(16)),borrowed_native_pages=page_ids[:live])
            actual=packed_row(obj,work,layer,kwargs,query,table,seqlen)
            err=(actual.float()-golden.float())
            rel=(err.norm()/golden.float().norm()).item()
            maximum=(err.abs().max()/golden.float().abs().max()).item()
            assert torch.isfinite(actual).all() and rel < .007 and maximum < .02,(rel, maximum)
            cases.append(dict(live_pages=live,query=qlength,suffix=tail,source=materialization,rel_l2=rel,
                              normalized_linf=maximum))
    return dict(status="PASS",source="saved-model-HQ; distinct BF16 geometry on perturbed prefix",cases=cases)


if __name__=="__main__":
    print(json.dumps(main()))
