"""Gather one KV page across layers into the codec's layer-major buffer."""
import torch
from osdi_tp8_geometry import profile_geometry
_g = profile_geometry()
import triton
from triton import language as tl


@triton.jit
def gather_page(sources, indices, destination, PAGE: tl.constexpr, WIDTH: tl.constexpr,
                BLOCK: tl.constexpr):
    layer = tl.program_id(1)
    bits = tl.load(sources + layer)
    src = bits.to(tl.pointer_type(tl.uint16))
    out = destination.to(tl.pointer_type(tl.uint16))
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offset < PAGE * WIDTH
    row = tl.load(indices + offset // WIDTH, mask=mask, other=0).to(tl.int64)
    lane = offset % WIDTH
    data = tl.load(src + row * WIDTH + lane, mask=mask, other=0)
    tl.store(out + layer * PAGE * WIDTH + offset, data, mask=mask)


@triton.jit
def gather_pages(sources, indices, destination, PAGE: tl.constexpr, WIDTH: tl.constexpr,
                 LAYERS: tl.constexpr, BLOCK: tl.constexpr):
    frame = tl.program_id(2)
    layer = tl.program_id(1)
    src = tl.load(sources + layer).to(tl.pointer_type(tl.uint16))
    out = destination.to(tl.pointer_type(tl.uint16))
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offset < PAGE * WIDTH
    row = tl.load(indices + frame * PAGE + offset // WIDTH, mask=mask, other=0).to(tl.int64)
    bits = tl.load(src + row * WIDTH + offset % WIDTH, mask=mask, other=0)
    tl.store(out + (frame * LAYERS + layer) * PAGE * WIDTH + offset, bits, mask=mask)


class TicketPack:
    """Keep up to two tiny pointer tables on the current capture stream."""
    def __init__(self):
        self.groups = {}
        self.tables = {}

    def _table(self, group):
        layers = group.layers
        if (group.page_size != 256 or len(layers) != len(_g.dense_ids)
                or group.dtype != torch.bfloat16
                or layers[0].shape[1:] not in ((_g.kv_heads, _g.width), (_g.kv_heads * _g.width,))
                or any(not layer.is_contiguous() or layer.shape != layers[0].shape for layer in layers)):
            return None
        addresses = tuple(layer.data_ptr() for layer in layers)
        if addresses not in self.tables:
            if len(self.tables) == 2:
                return None
            self.tables[addresses] = torch.tensor(addresses, device=layers[0].device, dtype=torch.int64)
        return self.tables[addresses]

    def table(self, group):
        key = id(group)
        if key not in self.groups:
            self.groups[key] = self._table(group)
        return self.groups[key]

    def gather(self, group, indices, raw):
        table = self.table(group)
        if table is None:
            return False
        first = group.layers[0]
        width = first.numel() // first.shape[0]
        page = group.page_size
        if raw.numel() != len(group.layers) * page * width or not indices.is_contiguous():
            return False
        gather_page[(triton.cdiv(page * width, 4096), len(group.layers))](
            table, indices, raw, page, width, 4096)
        return True

    def gather_many(self, group, table, indices, raw):
        first = group.layers[0]
        width = first.numel() // first.shape[0]
        page = group.page_size
        frames = raw.shape[0]
        if indices.numel() != frames * page or raw.shape[1] != len(group.layers) * page * width:
            raise ValueError("batched capture geometry differs from the per-frame layout")
        gather_pages[(triton.cdiv(page * width, 4096), len(group.layers), frames)](
            table, indices, raw, page, width, len(group.layers), 4096)
