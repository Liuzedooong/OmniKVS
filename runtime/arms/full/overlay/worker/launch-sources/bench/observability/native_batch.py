"""Extend ordinary GG with the existing direct-to-native-slot K/V inverse."""

from hashlib import sha256


REV15_SHA = "70ffce90c9a043f1efd2d44c1b15e799c830d4d31705b942ce28b468d599d53f"


def pack_hq_kv(torch, hq, v9, group, prepared, uploaded):
    """Stage a single native, nonduplicated HICHQ4 group in allocation order."""
    if (v9.MODE != "GG" or v9.decode_range_batch is not hq.decode_range or group.code != 1
            or group.page_size != 256 or group.dtype != torch.bfloat16 or len(group.slots) < 2
            or group.device_indices.dtype != torch.int64 or not group.device_indices.is_contiguous()
            or not group.device_indices.is_cuda or group.device_indices.numel() != len(group.slots) * 256):
        return None
    layers = group.layers[group.first_layer:]
    if not layers or any(dest.dtype != torch.bfloat16 or not dest.is_contiguous()
                         or dest[0].numel() % 256 for dest in layers):
        return None
    if sum(dest[0].numel() * 256 * 2 for dest in layers) != group.raw_bytes:
        return None
    keys = [v9.frame_key(group, slot) for slot in group.slots]
    if len(set(keys)) != len(keys) or any(key in uploaded for key in keys):
        return None
    encoded_bytes = hq.layout(group.raw_bytes, 1).encoded_bytes
    sources = [prepared.get(key) for key in keys]
    if any(source is None or source.representation != "int4" or source.value.dtype != torch.uint8
           or not source.value.is_contiguous() or source.value.numel() != encoded_bytes for source in sources):
        return None
    stage = torch.empty((len(keys), encoded_bytes), dtype=torch.uint8, device=group.device_indices.device)
    for i, (key, source) in enumerate(zip(keys, sources)):
        view = stage[i:i + 1]
        view[0].copy_(source.value.view(-1), non_blocking=True)
        # Rev9 uses this table for exactly-once host copy and byte accounting.
        # A later duplicate may still take the existing D2D fallback.
        uploaded[key] = view
    return [stage]


def patch_rev15(source):
    if sha256(source.encode()).hexdigest() != REV15_SHA:
        raise ValueError("archived Rev15 ordinary source changed")
    upload = "        def upload_rows(self,group,prepared,uploaded):\n"
    scatter = "        def scatter(self,group,lid,batches):\n"
    if source.count(upload) != 1 or source.count(scatter) != 1:
        raise ValueError("archived native upload anchors changed")
    source = source.replace(upload, upload + """            from natural_pressure import hq_service
            from native_batch import pack_hq_kv
            packed = pack_hq_kv(torch,hq_service,v9,group,prepared,uploaded)
            if packed is not None:
                return packed
""", 1)
    return source.replace(scatter, scatter + """            if len(batches) == 1 and batches[0].shape[0] > 1:
                if group.first_layer <= lid < len(group.layers):
                    from kv_direct import scatter as direct_scatter
                    stage = batches[0]
                    direct_scatter(stage.view(-1), 0, stage.shape[0], stage.shape[1], group, (lid,), 0)
                return
""", 1)
