"""Isolated group-256 signed-INT4 Triton kernel (not integrated with HiCache).

Frame: 4096-byte reserved header; packed signed nibbles (two values/byte);
FP32 scale per group-256; 4096-byte file alignment. Symmetric signed range
[-7,+7], scale=max(abs(x))/7.0. CPU CRC/header not included in kernel timings.
"""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

@triton.jit
def _encode4(X,FRAME,N:tl.constexpr,STRIDE:tl.constexpr,ROWS:tl.constexpr):
    obj=tl.program_id(1)
    group=tl.program_id(0)*ROWS+tl.arange(0,ROWS)
    i=tl.arange(0,128)
    even=group[:,None]*256+2*i[None,:]
    odd=even+1
    a=tl.load(X+obj*N+even,even<N,other=0).to(tl.float32)
    b=tl.load(X+obj*N+odd,odd<N,other=0).to(tl.float32)
    m=tl.maximum(tl.max(tl.abs(a),1),tl.max(tl.abs(b),1))
    scale=tl.where(m==0.0,1.0,tl.div_rn(m,7.0))
    inverse=tl.div_rn(1.0,scale)
    q0=libdevice.nearbyint(a*inverse[:,None])
    q1=libdevice.nearbyint(b*inverse[:,None])
    q0=tl.maximum(-7.0,tl.minimum(7.0,q0)).to(tl.int32)
    q1=tl.maximum(-7.0,tl.minimum(7.0,q1)).to(tl.int32)
    packed=((q0&15)|((q1&15)<<4)).to(tl.uint8)
    dst=FRAME+obj*STRIDE+4096+group[:,None]*128+i[None,:]
    tl.store(dst,packed,even<N)
    scales=(FRAME+obj*STRIDE+4096+N//2).to(tl.pointer_type(tl.float32))
    tl.store(scales+group,scale,group<N//256)

@triton.jit
def _decode4(FRAME,OUTPUT,N:tl.constexpr,STRIDE:tl.constexpr,BLOCK:tl.constexpr):
    obj=tl.program_id(1)
    offset=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    packed=tl.load(FRAME+obj*STRIDE+4096+offset//2,offset<N,other=0).to(tl.int32)
    nibble=tl.where((offset&1)==0,packed&15,(packed>>4)&15)
    quant=tl.where(nibble<8,nibble,nibble-16).to(tl.float32)
    scales=(FRAME+obj*STRIDE+4096+N//2).to(tl.pointer_type(tl.float32))
    scale=tl.load(scales+offset//256,offset<N,other=1.0)
    tl.store(OUTPUT+obj*N+offset,quant*scale,offset<N)

def frame_bytes(n):
    if n%256:raise ValueError('group256 alignment required')
    total=4096+n//2+n//256*4
    return ((total+4095)//4096)*4096

def encode_batch(src,dst,rows=4,num_warps=4):
    b,n=src.shape
    if not src.is_contiguous() or not dst.is_contiguous() or dst.shape!=(b,frame_bytes(n)):
        raise ValueError('invalid input or frame geometry')
    _encode4[(triton.cdiv(n,256*rows),b)](src,dst,n,dst.shape[1],rows,num_warps=num_warps)

def decode_batch(src,dst,block=4096,num_warps=4):
    b,n=dst.shape
    if not src.is_contiguous() or not dst.is_contiguous() or src.shape!=(b,frame_bytes(n)):
        raise ValueError('invalid input or frame geometry')
    _decode4[(triton.cdiv(n,block),b)](src,dst,n,src.shape[1],block,num_warps=num_warps)
