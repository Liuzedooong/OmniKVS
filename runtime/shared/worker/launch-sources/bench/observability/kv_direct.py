"""Batched HICHQ4 inverse directly into the native K/V page slots."""
import triton
import triton.language as tl

@triton.jit(do_not_specialize=["first"])
def _inverse_to_slots(FRAME, OUT, SLOT, STRIDE: tl.constexpr, FULL: tl.constexpr,
                      first, SIZE: tl.constexpr, WIDTH: tl.constexpr, PAGE: tl.constexpr,
                      ROWS: tl.constexpr):
    # Same integer FWHT and BF16 round as hq_service._inverse. Only the write
    # address differs. Rows are 256-wide and stay within a native token.
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 256)
    group = first // 256 + row
    frame = tl.program_id(1)
    payload = FRAME + frame * STRIDE + 4096
    symbols = tl.load(payload + group[:, None] * 128 + col[None, :] // 2,
                      row[:, None] < SIZE // 256, other=0).to(tl.int32)
    nibble = (symbols >> (4 * (col[None, :] & 1))) & 15
    x = tl.where(nibble < 8, nibble, nibble - 16)
    for depth in tl.static_range(8):
        pair = x.reshape(ROWS, 128 >> depth, 2, 1 << depth).permute(0, 1, 3, 2)
        even, odd = tl.split(pair)
        x = tl.join(even + odd, even - odd).permute(0, 1, 3, 2).reshape(ROWS, 256)
    scales = (payload + FULL // 2).to(tl.pointer_type(tl.float32))
    scale = tl.load(scales + group, row < SIZE // 256, other=0) * 0.0625
    slot = tl.load(SLOT + frame * PAGE + row // (WIDTH // 256), row < SIZE // 256, other=0)
    address = OUT + slot[:, None] * WIDTH + (row[:, None] * 256 + col[None, :]) % WIDTH
    tl.store(address, x.to(tl.float32) * scale[:, None], row[:, None] < SIZE // 256)



def scatter(workspace, offset, count, frame_bytes, group, layers, first_token):
    page = group.page_size
    full = group.raw_bytes // 2
    encoded = workspace.narrow(0, offset, count * frame_bytes)
    slots = group.device_indices.narrow(0, first_token, count * page)
    rows = 4
    for lid in layers:
        dest = group.layers[lid]
        width = dest[0].numel()
        size = page * width
        first = (lid - group.first_layer) * size
        _inverse_to_slots[(triton.cdiv(size // 256, rows), count)](
            encoded, dest, slots, frame_bytes, full, first, size, width, page,
            rows, num_warps=4)

@triton.jit(do_not_specialize=["first"])
def _inverse_to_layers(FRAME, LAYER_PTRS, SLOT, STRIDE: tl.constexpr, FULL: tl.constexpr,
                      first, SIZE: tl.constexpr, WIDTH: tl.constexpr, PAGE: tl.constexpr,
                      ROWS: tl.constexpr):
    # Same integer FWHT and BF16 round as hq_service._inverse. Only the write
    # address differs. Rows are 256-wide and stay within a native token.
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 256)
    lid = tl.program_id(2)
    OUT = tl.load(LAYER_PTRS + lid).to(tl.pointer_type(tl.bfloat16))
    group = first // 256 + lid * (SIZE // 256) + row
    frame = tl.program_id(1)
    payload = FRAME + frame * STRIDE + 4096
    symbols = tl.load(payload + group[:, None] * 128 + col[None, :] // 2,
                      row[:, None] < SIZE // 256, other=0).to(tl.int32)
    nibble = (symbols >> (4 * (col[None, :] & 1))) & 15
    x = tl.where(nibble < 8, nibble, nibble - 16)
    for depth in tl.static_range(8):
        pair = x.reshape(ROWS, 128 >> depth, 2, 1 << depth).permute(0, 1, 3, 2)
        even, odd = tl.split(pair)
        x = tl.join(even + odd, even - odd).permute(0, 1, 3, 2).reshape(ROWS, 256)
    scales = (payload + FULL // 2).to(tl.pointer_type(tl.float32))
    scale = tl.load(scales + group, row < SIZE // 256, other=0) * 0.0625
    slot = tl.load(SLOT + frame * PAGE + row // (WIDTH // 256), row < SIZE // 256, other=0)
    address = OUT + slot[:, None] * WIDTH + (row[:, None] * 256 + col[None, :]) % WIDTH
    tl.store(address, x.to(tl.float32) * scale[:, None], row[:, None] < SIZE // 256)



def scatter_layers(stage, table, group, layers, count, stride, first_token):
    """The table follows consecutive local layers; each entry owns a native BF16 pool."""
    size = group.page_size * group.layers[layers[0]][0].numel()
    width = size // group.page_size
    first = (layers[0] - group.first_layer) * size
    slots = group.device_indices.narrow(0, first_token, count * group.page_size)
    _inverse_to_layers[(triton.cdiv(size // 256, 4), count, len(layers))](
        stage, table, slots, stride, group.raw_bytes // 2, first, size, width,
        group.page_size, 4, num_warps=4)
