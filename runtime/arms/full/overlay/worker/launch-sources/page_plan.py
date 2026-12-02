"""Certify slot geometry on the producer stream whenever the batch's KV indices change."""
import torch
import triton
import triton.language as tl


@triton.jit
def _build(indptr, indices, bases, PAGE: tl.constexpr):
    row, page = tl.program_id(0), tl.program_id(1)
    begin, end = tl.load(indptr + row), tl.load(indptr + row + 1)
    first = begin + page * PAGE
    if first < end:
        offsets = tl.arange(0, PAGE)
        base = tl.load(indices + first)
        slots = tl.load(indices + first + offsets, mask=first + offsets < end, other=0)
        mismatch = (first + offsets < end) & (slots != base + offsets)
        valid = (base >= 0) & ((base % PAGE) == 0) & (tl.max(mismatch.to(tl.int32),0) == 0)
        tl.store(bases + begin // PAGE + row + page, tl.where(valid,base,-1))


def build(indptr, indices, out=None):
    """Return a fresh plan for this mapping. A live graph can supply preallocated storage."""
    rows = indptr.numel()-1
    # Intended for a qualifying single-row long prefill. This bound also covers
    # arbitrary short rows packed at unaligned offsets with no CPU readback.
    slots = indices.numel()//256 + rows + 1
    if out is None:
        out = torch.empty(slots,device=indices.device,dtype=indices.dtype)
    assert out.device == indices.device and out.dtype == indices.dtype and out.numel() >= slots
    if rows and indices.numel():
        _build[(rows, triton.cdiv(indices.numel(),256))](indptr,indices,out,256)
    return out
