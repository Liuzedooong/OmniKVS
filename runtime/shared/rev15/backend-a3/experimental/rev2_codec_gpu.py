"""Contiguous tensor kernels; use caller-owned preallocated q/scales/output.

Encoding retains exact divide + round-to-nearest ties-even format semantics.
Multiple independent 256-element groups share a CTA. Decoding streams larger
tiles. Launch parameters are explicit for a small bounded performance sweep.
No claim of H200 efficiency is made until the actual-machine benchmark runs.
"""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
import os

def _reciprocal(math_variant):
    choice=math_variant or os.getenv("REV2_CODEC_MATH","exact")
    if choice not in ("exact","reciprocal"):raise ValueError("math_variant must be exact or reciprocal")
    return choice=="reciprocal"

@triton.jit
def _encode(X,Q,S,N:tl.constexpr,ROWS:tl.constexpr,RECIPROCAL:tl.constexpr):
    groups=tl.program_id(0)*ROWS+tl.arange(0,ROWS)
    offsets=groups[:,None]*256+tl.arange(0,256)[None,:]
    x=tl.load(X+offsets,offsets<N,other=0).to(tl.float32)
    maximum=tl.max(tl.abs(x),axis=1)
    scale=tl.where(maximum==0.,1.,tl.div_rn(maximum,127.))
    if RECIPROCAL:
        inverse=tl.div_rn(1.,scale)
        ratio=x*inverse[:,None]
        overflow=tl.abs(inverse)==float("inf")
        if tl.sum(overflow.to(tl.int32),axis=0)>0:
            ratio=tl.where(overflow[:,None],tl.div_rn(x,scale[:,None]),ratio)
    else:
        ratio=tl.div_rn(x,scale[:,None])
    q=libdevice.nearbyint(ratio)
    q=tl.minimum(127.,tl.maximum(-127.,q)).to(tl.int8)
    tl.store(Q+offsets,q,offsets<N)
    tl.store(S+groups,scale,groups<N//256)

@triton.jit
def _decode(Q,S,OUT,N:tl.constexpr,BLOCK:tl.constexpr):
    offsets=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    q=tl.load(Q+offsets,offsets<N,other=0).to(tl.float32)
    scale=tl.load(S+offsets//256,offsets<N,other=1.)
    tl.store(OUT+offsets,q*scale,offsets<N)

@triton.jit
def _copy(X,Y,N:tl.constexpr,BLOCK:tl.constexpr):
    offsets=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    tl.store(Y+offsets,tl.load(X+offsets,offsets<N,other=0),offsets<N)

def encode(source,q,scales,rows=4,num_warps=4,math_variant=None):
    n=source.numel()
    if n%256 or q.numel()!=n or scales.numel()!=n//256:raise ValueError("invalid group layout")
    _encode[(triton.cdiv(n,256*rows),)](source,q,scales,n,rows,_reciprocal(math_variant),num_warps=num_warps)

def decode(q,scales,output,block=2048,num_warps=4):
    n=output.numel()
    if n%256 or q.numel()!=n or scales.numel()!=n//256:raise ValueError("invalid group layout")
    _decode[(triton.cdiv(n,block),)](q,scales,output,n,block,num_warps=num_warps)

def copy(source,output,block=4096,num_warps=4):
    if source.numel()!=output.numel():raise ValueError("copy shape mismatch")
    _copy[(triton.cdiv(source.numel(),block),)](source,output,source.numel(),block,num_warps=num_warps)

@triton.jit
def _encode_frames(X,C,N:tl.constexpr,STRIDE:tl.constexpr,ROWS:tl.constexpr,RECIPROCAL:tl.constexpr):
    obj=tl.program_id(1)
    groups=tl.program_id(0)*ROWS+tl.arange(0,ROWS)
    offsets=groups[:,None]*256+tl.arange(0,256)[None,:]
    x=tl.load(X+obj*N+offsets,offsets<N,other=0).to(tl.float32)
    maximum=tl.max(tl.abs(x),axis=1)
    scale=tl.where(maximum==0.,1.,tl.div_rn(maximum,127.))
    if RECIPROCAL:
        inverse=tl.div_rn(1.,scale)
        ratio=x*inverse[:,None]
        overflow=tl.abs(inverse)==float("inf")
        if tl.sum(overflow.to(tl.int32),axis=0)>0:
            ratio=tl.where(overflow[:,None],tl.div_rn(x,scale[:,None]),ratio)
    else:
        ratio=tl.div_rn(x,scale[:,None])
    q=libdevice.nearbyint(ratio)
    q=tl.minimum(127.,tl.maximum(-127.,q)).to(tl.int8)
    tl.store(C+obj*STRIDE+4096+offsets,q,offsets<N)
    s=tl.cast(C+obj*STRIDE+4096+N,tl.pointer_type(tl.float32))
    tl.store(s+groups,scale,groups<N//256)

@triton.jit
def _decode_frames(C,OUT,N:tl.constexpr,STRIDE:tl.constexpr,BLOCK:tl.constexpr):
    obj=tl.program_id(1)
    offsets=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    q=tl.load(C+obj*STRIDE+4096+offsets,offsets<N,other=0).to(tl.int8).to(tl.float32)
    s=tl.cast(C+obj*STRIDE+4096+N,tl.pointer_type(tl.float32))
    scale=tl.load(s+offsets//256,offsets<N,other=1.)
    tl.store(OUT+obj*N+offsets,q*scale,offsets<N)

def encode_batch(source,frames,rows=4,num_warps=4,math_variant=None):
    """source[B,N] and uint8 frames[B,encoded_bytes], contiguous; payload only."""
    b,n=source.shape
    if n%256 or frames.shape[0]!=b or not source.is_contiguous() or not frames.is_contiguous():raise ValueError("invalid batch layout")
    _encode_frames[(triton.cdiv(n,256*rows),b)](source,frames,n,frames.shape[1],rows,_reciprocal(math_variant),num_warps=num_warps)

def decode_batch(frames,output,block=2048,num_warps=4):
    """uint8 frames[B,encoded_bytes] to contiguous output[B,N], payload only."""
    b,n=output.shape
    if n%256 or frames.shape[0]!=b or not output.is_contiguous() or not frames.is_contiguous():raise ValueError("invalid batch layout")
    _decode_frames[(triton.cdiv(n,block),b)](frames,output,n,frames.shape[1],block,num_warps=num_warps)
