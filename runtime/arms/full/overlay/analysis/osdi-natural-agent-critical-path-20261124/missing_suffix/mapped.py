"""Expand only authenticated missing Host-frame layers into leased GG memory."""
import triton
import triton.language as tl

from missing_suffix.geometry import HEADS, LAYERS, PAGE, WIDTH


@triton.jit(do_not_specialize=['first'])
def inverse(ADDRS, OUT, SLOTS, first, FULL: tl.constexpr, SIZE: tl.constexpr,
            WIDTH: tl.constexpr, PAGE: tl.constexpr, ROWS: tl.constexpr, SCATTER: tl.constexpr,
            SCALE_SHIFT: tl.constexpr = 0):
    frame = tl.program_id(1)
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 256)
    group = first // 256 + row
    payload = tl.load(ADDRS + frame).to(tl.pointer_type(tl.uint8)) + 4096
    symbols = tl.load(payload + group[:, None] * 128 + col[None, :] // 2,
                      row[:, None] < SIZE // 256, other=0).to(tl.int32)
    nibble = (symbols >> (4 * (col[None, :] & 1))) & 15
    value = tl.where(nibble < 8, nibble, nibble - 16)
    for depth in tl.static_range(8):
        paired = value.reshape(ROWS, 128 >> depth, 2, 1 << depth).permute(0, 1, 3, 2)
        even, odd = tl.split(paired)
        value = tl.join(even + odd, even - odd).permute(0, 1, 3, 2).reshape(ROWS, 256)
    scales = (payload + FULL // 2).to(tl.pointer_type(tl.float32))
    scale = tl.load(scales + group + SCALE_SHIFT, row < SIZE // 256, other=0) * 0.0625
    if SCATTER:
        slot = tl.load(SLOTS + frame * PAGE + row // (WIDTH // 256), row < SIZE // 256, other=0)
        target = OUT + slot[:, None] * WIDTH + (row[:, None] * 256 + col[None, :]) % WIDTH
    else:
        target = OUT + frame * SIZE + row[:, None] * 256 + col[None, :]
    tl.store(target, value.to(tl.float32) * scale[:, None], row[:, None] < SIZE // 256)


def expand(addresses, layer_index, output, slots=None):
    size = PAGE * HEADS * WIDTH
    if addresses.ndim != 2 or len(output) != len(addresses) or not 0 <= layer_index < LAYERS:
        raise ValueError('invalid mapped missing suffix geometry')
    for bank, target in zip(addresses, output, strict=True):
        inverse[(triton.cdiv(size // 256, 4), bank.numel())](
            bank, target, slots, layer_index * size, size * LAYERS, size,
            HEADS * WIDTH, PAGE, 4, slots is not None, num_warps=4)
