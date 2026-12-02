"""GPU partial-layer INT4 decoder for Rev3 HICINT4 frames."""
from __future__ import annotations
import torch
import triton
import triton.language as tl


@triton.jit
def _decode4_range_kernel(
    FRAME, OUTPUT,
    FULL_N: tl.constexpr,
    FRAME_STRIDE: tl.constexpr,
    START,
    LENGTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    page = tl.program_id(0)
    block = tl.program_id(1)
    local = block * BLOCK + tl.arange(0, BLOCK)
    mask = local < LENGTH
    absolute = START + local
    frame = FRAME + page * FRAME_STRIDE
    packed = frame + 4096
    byte = tl.load(packed + (absolute // 2), mask=mask, other=0).to(tl.uint8)
    lo_nibble = (byte & 0x0F).to(tl.int32)
    hi_nibble = ((byte >> 4) & 0x0F).to(tl.int32)
    lo = tl.where(lo_nibble < 8, lo_nibble, lo_nibble - 16)
    hi = tl.where(hi_nibble < 8, hi_nibble, hi_nibble - 16)
    q = tl.where((absolute & 1) == 0, lo, hi).to(tl.float32)
    scale_ptr = tl.cast(frame + 4096 + FULL_N // 2, tl.pointer_type(tl.float32))
    scale = tl.load(scale_ptr + (absolute // 256), mask=mask, other=1.0)
    tl.store(OUTPUT + page * LENGTH + local, q * scale, mask=mask)


def frame_bytes(full_elements: int) -> int:
    if full_elements % 256:
        raise ValueError("Rev3 INT4 full element count must align to group256")
    total = 4096 + full_elements // 2 + full_elements // 256 * 4
    return ((total + 4095) // 4096) * 4096


def decode_range_batch(
    frames,
    output,
    full_elements: int,
    start_element: int,
    element_count: int,
    *,
    block: int = 4096,
    num_warps: int = 4,
):
    if frames.dtype != torch.uint8 or frames.device != output.device:
        raise ValueError('Rev9 GPU decoder requires uint8 frames on the output device')
    if frames.ndim != 2 or output.ndim != 2:
        raise ValueError("Rev9 GPU range decode expects 2-D batched tensors")
    if not frames.is_cuda or not output.is_cuda:
        raise ValueError("Rev9 GPU range decode requires CUDA tensors")
    if not frames.is_contiguous() or not output.is_contiguous():
        raise ValueError("Rev9 GPU range decode expects contiguous tensors")
    if start_element < 0 or element_count <= 0:
        raise ValueError("invalid decode range")
    if start_element % 256 or element_count % 256:
        raise ValueError("decode range must align to group256")
    if start_element + element_count > full_elements:
        raise ValueError("decode range exceeds full frame")
    if frames.shape[1] < frame_bytes(full_elements):
        raise ValueError("compressed frame stride too small")
    if output.shape != (frames.shape[0], element_count):
        raise ValueError(
            f"output shape {tuple(output.shape)} != "
            f"{(frames.shape[0], element_count)}"
        )
    grid = (frames.shape[0], triton.cdiv(element_count, block))
    _decode4_range_kernel[grid](
        frames, output,
        FULL_N=full_elements,
        FRAME_STRIDE=frames.stride(0),
        START=start_element,
        LENGTH=element_count,
        BLOCK=block,
        num_warps=num_warps,
    )
    return output
