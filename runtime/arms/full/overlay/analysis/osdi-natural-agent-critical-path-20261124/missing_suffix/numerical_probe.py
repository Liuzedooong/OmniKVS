"""H200 qualification of mapped HICHQ4 missing spans and stock BF16 FA3 merge."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from natural_pressure import hq_service as hq
from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache as fa3
from missing_suffix.consumer import attention
from missing_suffix.geometry import HEADS, LAYERS, PAGE, QUERY_HEADS, WIDTH
from missing_suffix.mapped import expand
from missing_suffix.source import host_alias, mapped_addresses


class Partition:
    def __init__(self, table, seq, query, causal):
        self.options = dict(page_table=table, cache_seqlens=table.new_tensor([seq]),
                            cu_seqlens_q=table.new_tensor([0, query]), max_seqlen_q=query, causal=causal)

    def run(self, opts, _meta, q, k, v, *, out):
        return fa3(q=q, k_cache=k, v_cache=v, out=out, return_softmax_lse=True, **opts, **self.options)


def case(frames, head, missing, tail, qlen):
    n = PAGE * HEADS * WIDTH
    q = torch.randn((qlen, QUERY_HEADS, WIDTH), dtype=torch.bfloat16, device='cuda')
    pages = head + missing + (tail + PAGE - 1)//PAGE
    table = torch.randperm(pages, dtype=torch.int32, device='cuda')[None, :] + 1
    cache = torch.randn((2, pages+1, PAGE, HEADS, WIDTH), dtype=torch.bfloat16, device='cuda')
    host = torch.empty(frames.shape, dtype=frames.dtype, pin_memory=True, device='cpu')
    host.copy_(frames)
    order = list(range(missing - 1, -1, -1))  # actual Host frame addresses run backwards
    source = [[bank[i] for i in order] for bank in host]
    aliases = mapped_addresses(source, host_alias)
    if aliases is None:
        raise RuntimeError('real pinned Host buffers cannot be mapped')
    addresses = torch.tensor(aliases, dtype=torch.int64, device='cuda')
    device = torch.stack([torch.stack(bank) for bank in source]).cuda()
    work = torch.empty((2, missing, PAGE, HEADS, WIDTH), dtype=torch.bfloat16, device='cuda')
    reference = torch.empty_like(work)
    layer = 7
    for encoded, dst in zip(device, reference, strict=True):
        hq.decode_range(encoded, dst.view(missing,n), LAYERS*n, layer*n, n)
    expand(addresses, layer, work)
    values_equal = bool(torch.equal(work, reference))
    for bank, actual in zip(cache, reference, strict=True):
        bank.index_copy_(0,table[0,head:head+missing].long(),actual)
    common = dict(softmax_scale=WIDTH**-.5, window_size=(-1,-1), softcap=0., ver=3)
    golden = fa3(q=q, k_cache=cache[0], v_cache=cache[1], **common,
                 **Partition(table, (head+missing)*PAGE+tail, qlen, True).options)
    cache.index_fill_(1, table[0,head:head+missing].long(), float('nan'))
    work.fill_(float('nan'))
    head_tail = torch.cat((table[:,:head], table[:,head+missing:]), dim=1)
    local = torch.arange(missing, device='cuda', dtype=torch.int32)[None, :]
    plan = SimpleNamespace(
        local=Partition(local, missing*PAGE, qlen, False),
        native=Partition(head_tail, head*PAGE+tail, qlen, True))
    obj = dict(addresses=addresses, layers=list(range(LAYERS)),
               partial_out=torch.empty((3,qlen,QUERY_HEADS,WIDTH), dtype=q.dtype, device='cuda'),
               merge_lse=torch.empty((3,qlen,QUERY_HEADS),dtype=torch.float32,device='cuda'))
    got = attention(plan,None,obj,work,layer,common,q,cache[0],cache[1])
    error = got.float() - golden.float()
    l2 = (error.norm()/golden.float().norm()).item()
    linf = (error.abs().max()/golden.float().abs().max()).item()
    torch.cuda.synchronize()
    if not values_equal or not torch.isfinite(got).all() or l2 >= .007 or linf >= .02:
        raise RuntimeError(f'mapped dequantization or FA3 partition disagreement: {values_equal}, {l2}, {linf}')
    return dict(head_pages=head, missing_pages=missing, tail=tail, query=qlen, mapped_values_exact=values_equal,
                rel_l2=l2, normalized_linf=linf)


def file_digest(path):
    digest = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('saved', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--check-imports', action='store_true')
    a = parser.parse_args()
    torch.manual_seed(20261124)
    payload = torch.load(a.saved, weights_only=True,map_location='cpu')
    raw = torch.stack((payload['hichq4_k'], payload['hichq4_v']))
    from missing_suffix.geometry import FRAME_BYTES
    if raw.dtype != torch.uint8 or raw.ndim != 3 or raw.shape[0] != 2 or raw.shape[1] < 9 or raw.shape[2] != FRAME_BYTES:
        raise RuntimeError(f'incompatible saved HICHQ4 geometry: {raw.shape}, {raw.dtype}')
    if a.check_imports:
        from cuda.bindings import driver
        from importlib.util import find_spec

        package = find_spec('sgl_kernel')
        if package is None or not package.origin or not all(
                callable(op) for op in (driver.cuMemHostGetDevicePointer, expand, fa3)):
            raise RuntimeError('expected host or CUDA-side operation module is missing')
        # sgl_kernel imports a GPU-linked shared library and needs libcuda.
        # Verify its wheel files in a device-free preflight. The scheduled
        # numerical phase exercises the real architecture-specific operation.
        binaries = list(Path(package.origin).parent.glob('*/common_ops.*.so'))
        if not binaries:
            raise RuntimeError('sgl_kernel architecture libraries are absent')
        print('SGL_KERNEL_BINARIES ' + ','.join(str(p.parent.name) for p in binaries))
        print(f'MISSING_SUFFIX_CPU_IMPORT_PASS {tuple(raw.shape)} {raw.dtype}')
        raise SystemExit(0)
    results = []
    for head, missing, tail, qlen in ((7,1,64,1),(7,9,600,1),(7,9,600,31),(7,9,4096,4096)):
        results.append(case(raw[:,:missing].contiguous(), head, missing, tail, qlen))
    with a.out.open('x') as f:
        json.dump(dict(status='MISSING_SUFFIX_NUMERICAL_PASS', source_sha256=file_digest(a.saved),
                       script_sha256=file_digest(Path(__file__)),cases=results),f,indent=2)
        f.write('\n')
