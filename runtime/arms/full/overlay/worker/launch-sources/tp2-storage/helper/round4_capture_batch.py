"""Combine consecutive dense capture frames without changing their Host format."""
from itertools import groupby


FRAMES_PER_BATCH = 8


def jobs(plan, pack):
    def key(row):
        spec, _, group, _, _, _ = row
        return id(group), bool(spec.metadata["encode_gpu"])

    for (_, gpu_encode), members in groupby(plan, key):
        rows = list(members)
        group = rows[0][2]
        indices = group.device_indices
        table = pack.table(group) if (
            gpu_encode and len(rows) > 1 and indices.is_cuda and indices.is_contiguous()
            and indices.ndim == 1 and indices.element_size() in (4, 8)
            and all(layer.is_cuda and layer.dtype == group.dtype for layer in group.layers)
        ) else None
        if table is None:
            for row in rows:
                yield None, (row,)
            continue
        for start in range(0, len(rows), FRAMES_PER_BATCH):
            batch = rows[start:start + FRAMES_PER_BATCH]
            first = batch[0][4]
            if len(batch) > 1 and all(row[4] == first + offset for offset, row in enumerate(batch)):
                yield table, batch
            else:
                for row in batch:
                    yield None, (row,)


def issue(backup, stream, rows, table, pack, trace_fields=None):
    from rev15_transport import CopySpan, DmaCompletion
    from rev3_int4_cpu import ALIGN, layout
    from round3_profile import record, stamp

    spec, _, group, index_values, first, _ = rows[0]
    count = len(rows)
    indices = group.device_indices[first * group.page_size:(first + count) * group.page_size]
    host_ids = index_values[first * group.page_size:(first + count) * group.page_size]
    if (len(host_ids) != count * group.page_size or min(host_ids) < 0
            or max(host_ids) >= group.layers[0].shape[0]
            or indices.dtype not in (backup.torch.int32, backup.torch.int64)):
        raise ValueError("invalid batched capture source indices")
    geometry = layout(group.raw_bytes, 1 if group.dtype == backup.torch.bfloat16 else 2)
    if any(row[0].raw.numel() != geometry.encoded_bytes for row in rows):
        raise ValueError("batched capture must preserve each reserved Host frame")
    leases, gpu_wait = backup._reserve_gpu_temp((count * group.raw_bytes, count * geometry.payload_bytes))
    try:
        raw_bytes, payload = [
            backup.gpu_slab[lease.offset:lease.offset + lease.requested] for lease in leases
        ]
        raw = raw_bytes.view(group.dtype).view(count, -1)
        packed_bytes = geometry.count // 2
        groups = geometry.count // 256
        boundary = count * packed_bytes
        packed, scales = payload[:boundary].view(count, packed_bytes), payload[boundary:].view(count, groups * 4)
        at = stamp()
        pack.gather_many(group, table, indices, raw)
        record("batched_index_pack", at)
        if trace_fields is not None:
            from natural_pressure import service_trace
            started = service_trace.begin(stream)
        at = stamp()
        backup.v9.base.gpu4.encode_batch.grouped_payload(raw, packed, scales)
        record("batched_humming_encode_submit", at)
        if trace_fields is not None:
            service_trace.end(started, "encode", stream=stream, batch_frames=count, **trace_fields)
        spans = []
        for index, (item, *_) in enumerate(rows):
            # The Host seal step creates the authenticated header. Only the
            # symbols and scales belong to the GPU encoder.
            spans.extend((
                CopySpan(packed[index], item.raw[ALIGN:ALIGN + packed_bytes]),
                CopySpan(scales[index], item.raw[ALIGN + packed_bytes:ALIGN + geometry.payload_bytes]),
            ))
        at = stamp()
        completion = backup.transport.enqueue(stream, spans)
        record("batched_cuda_transport_enqueue", at)

        def release_gpu(future, index_owner=indices):
            error = future.exception()
            for lease in leases:
                if error is not None:
                    backup.gpu_temp.quarantine(lease, error)
                backup.gpu_temp.release(lease)
            with backup._gpu_cv:
                backup._gpu_cv.notify_all()

        completion.future.add_done_callback(release_gpu)
    except BaseException as error:
        for lease in leases:
            backup.gpu_temp.quarantine(lease, error)
            backup.gpu_temp.release(lease)
        raise
    return [
        DmaCompletion(completion.event, completion.future, {
            "path": completion.metrics["path"], "bytes": geometry.payload_bytes,
            "input_spans": 2, "batch_copy_descriptors": completion.metrics["copy_descriptors"],
            "gpu_pack_bytes": group.raw_bytes, "gpu_pack_frames": count, "gpu_pack_position": index,
            "gpu_reservation_wait_ns": gpu_wait["gpu_reservation_wait_ns"] if index == 0 else 0,
        })
        for index in range(count)
    ]


def issue_plan(backup, stream, plan, pack, sequence, frame_fields):
    def fields(row):
        spec, _, group, _, _, _ = row
        return {
            "sequence": sequence,
            "component": spec.component,
            "raw_bytes": group.raw_bytes,
            "host_frame_ptr": spec.sealed.data_ptr(),
            **frame_fields(spec),
        } if getattr(backup, "hq_format", None) else None

    for table, rows in jobs(plan, pack):
        if backup._error is not None or backup.pipeline._error is not None:
            raise RuntimeError("Rev15 pipeline failed while issuing DMA")
        if table is None:
            row, = rows
            spec, _, group, values, index, _ = row
            trace = fields(row)
            completion, _ = backup._enqueue_frame(
                stream, group, values, index, spec.raw, encode_gpu=spec.metadata["encode_gpu"],
                hq_fields=trace, ticket_pack=pack,
            )
            yield row, completion, trace
        else:
            trace = fields(rows[0]) if rows[0][4] % 16 == 0 else None
            for row, completion in zip(rows, issue(backup, stream, rows, table, pack, trace), strict=True):
                yield row, completion, fields(row)


def verify_payload(backup, encode):
    from types import SimpleNamespace
    from rev3_int4_cpu import ALIGN, layout
    from round3_pack import TicketPack

    torch = backup.torch
    device = backup.gpu_slab.device
    from osdi_tp8_geometry import profile_geometry
    g = profile_geometry()
    frames, layers, page, width = 2, len(g.dense_ids), 256, g.kv_heads * g.width
    geometry = layout(layers * page * width * 2, 1)
    cursor = 0

    def scratch(size):
        nonlocal cursor
        start = cursor
        cursor += ((size + ALIGN - 1) // ALIGN) * ALIGN
        if cursor > backup.gpu_slab.numel():
            raise ValueError("grouped capture qualification exceeds the existing scratch slab")
        return backup.gpu_slab[start:start + size]

    source = scratch(frames * geometry.raw_bytes).view(torch.bfloat16).view(layers, frames * page, width)
    source.uniform_(-1, 1, generator=torch.Generator(device=device).manual_seed(2717))
    group = SimpleNamespace(layers=tuple(source.unbind()), page_size=page, dtype=source.dtype)
    pack = TicketPack()
    indices = torch.arange(frames * page, device=device, dtype=torch.int64).flip(0)
    grouped = scratch(frames * geometry.raw_bytes).view(torch.bfloat16).view(frames, geometry.count)
    pack.gather_many(group, pack.table(group), indices, grouped)
    for index in range(frames):
        reference = torch.index_select(source, 1, indices[index * page:(index + 1) * page])
        if not torch.equal(reference.reshape(-1), grouped[index]):
            raise RuntimeError("grouped capture gather differs from the per-frame source")
    single = scratch(frames * geometry.encoded_bytes).view(frames, geometry.encoded_bytes)
    encode(grouped, single)
    packed = scratch(frames * (geometry.count // 2)).view(frames, geometry.count // 2)
    scales = scratch(frames * (geometry.count // 256 * 4)).view(frames, geometry.count // 256 * 4)
    encode.grouped_payload(grouped, packed, scales)
    split = ALIGN + geometry.count // 2
    if not (torch.equal(single[:, ALIGN:split], packed) and
            torch.equal(single[:, split:ALIGN + geometry.payload_bytes], scales)):
        raise RuntimeError("grouped HQ payload differs from the per-frame encoder")
    backup.v9.trace(event="osdi_tp2_grouped_capture_bitwise", device=device.index,
                    frames=frames, raw_bytes=frames * geometry.raw_bytes)
