"""Pack compatible ordinary restore frames without increasing the charged payload."""

from hashlib import sha256

from native_batch import REV15_SHA


MAX_SLAB_BYTES = 64 * 2**20


class PackedKV(list):
    """Staging slabs in destination-slot order, retained by the normal upload."""


def allocate_slabs(torch, frame_count, frame_bytes, device):
    rows_per_slab = MAX_SLAB_BYTES // frame_bytes
    if rows_per_slab < 2:
        return None
    slabs = PackedKV()
    try:
        for start in range(0, frame_count, rows_per_slab):
            rows = min(rows_per_slab, frame_count - start)
            slabs.append(torch.empty((rows, frame_bytes), dtype=torch.uint8, device=device))
    except torch.cuda.OutOfMemoryError:
        # No copies or uploaded-frame entries have been made at this point.
        slabs.clear()
        return None
    return slabs


def pack_hq_kv(torch, hq, v9, group, prepared, uploaded):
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
    slabs = allocate_slabs(torch, len(keys), encoded_bytes, group.device_indices.device)
    if slabs is None:
        return None

    rows = zip(keys, sources)
    for stage in slabs:
        for i in range(stage.shape[0]):
            key, source = next(rows)
            view = stage[i:i + 1]
            view[0].copy_(source.value.view(-1), non_blocking=True)
            uploaded[key] = view
    v9.trace(event="osdi_native_batch_kv_group", pages=len(keys),
             encoded_bytes=len(keys) * encoded_bytes, layers=len(layers),
             slabs=len(slabs), max_slab_bytes=max(stage.nbytes for stage in slabs))
    return slabs


def patch_rev15(source):
    if sha256(source.encode()).hexdigest() != REV15_SHA:
        raise ValueError("archived Rev15 ordinary source changed")
    upload = "        def upload_rows(self,group,prepared,uploaded):\n"
    scatter = "        def scatter(self,group,lid,batches):\n"
    if source.count(upload) != 1 or source.count(scatter) != 1:
        raise ValueError("archived native upload anchors changed")
    source = source.replace(upload, upload + """            from natural_pressure import hq_service
            from native_batch_bounded import pack_hq_kv
            packed = pack_hq_kv(torch,hq_service,v9,group,prepared,uploaded)
            if packed is not None:
                return packed
""", 1)
    return source.replace(scatter, scatter + """            from native_batch_bounded import PackedKV
            if isinstance(batches, PackedKV):
                if group.first_layer <= lid < len(group.layers):
                    from kv_direct import scatter as direct_scatter
                    first_token = 0
                    for stage in batches:
                        count, frame_bytes = stage.shape
                        direct_scatter(stage.view(-1), 0, count, frame_bytes, group, (lid,), first_token)
                        first_token += count * group.page_size
                return
""", 1)
