"""Attend to revocable native prefix pages and the authoritative packed remainder."""
import torch

from natural_pressure import hq_service as hq
from sgl_kernel import merge_state_v2


def packed_row(obj, work, layer_id, kwargs, query, table, seq):
    from resident_fa3 import _workspace_only_row, _single
    native = obj.get("borrowed_native_pages")
    if native is None or not native.numel():
        return _workspace_only_row(obj, work, layer_id, kwargs, query, table, seq)

    frames = obj["frames"]
    prefix_pages = frames.shape[1]
    native_pages = native.numel()
    k, v = kwargs["k_cache"], kwargs["v_cache"]
    page, heads, width = k.shape[1:]
    packed_pages = prefix_pages - native_pages
    suffix_tokens = seq - prefix_pages * page
    if (native.ndim != 1 or native.device != k.device or packed_pages < 0
            or suffix_tokens < len(query) or work.shape[1] < packed_pages):
        raise ValueError("invalid ownership or shape in mixed prefix attention")
    # Logical positions [0,B), [B,P), [P,S). Q is in [P,S). All keys in
    # [B,P) precede every query. RoPE has already used each token's original
    # position. Native [0,B) and [P,S) therefore form one causal FA3 partition.
    suffix_pages = (suffix_tokens + page - 1) // page
    native_table = torch.cat((native.to(table.dtype)[None, :],
                              table[:, prefix_pages:prefix_pages + suffix_pages]), dim=1)
    native_tokens = native_pages * page + suffix_tokens
    if not packed_pages:
        out = _single(kwargs, query, k, v, native_table, native_tokens, True)
        obj["mirror_borrow_layer_calls"] = obj.get("mirror_borrow_layer_calls", 0) + 1
        return out

    layer_index = obj["layers"].index(layer_id)
    chunk = page * heads * width
    for src, dst in zip(frames, work, strict=True):
        hq.decode_range(src[native_pages:], dst[:packed_pages].view(packed_pages,chunk),
                        chunk*len(obj["layers"]), layer_index*chunk, chunk)
    left_table = torch.arange(packed_pages, dtype=table.dtype, device=table.device)[None, :]
    packed_out, packed_lse, *_ = _single(kwargs, query, work[0], work[1], left_table,
                                         packed_pages*page, False, True)
    native_out, native_lse, *_ = _single(kwargs, query, k, v, native_table,
                                         native_tokens, True, True)
    merged, _ = merge_state_v2(packed_out, packed_lse.T.contiguous(),
                               native_out, native_lse.T.contiguous())
    obj["mirror_borrow_layer_calls"] = obj.get("mirror_borrow_layer_calls", 0) + 1
    return merged
