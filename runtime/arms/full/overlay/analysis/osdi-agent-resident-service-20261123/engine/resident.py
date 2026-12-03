"""Bounded request-private HICHQ4 residency on the frozen SGLang model."""
import hashlib
import json
import os
from pathlib import Path
import time

import torch
import triton

from natural_pressure import hq_service as hq
import rev3_int4_cpu as framing
import kernels
import kv_direct

from osdi_tp8_geometry import PAGE, profile_geometry

_g = profile_geometry()
P = PAGE
L = len(_g.dense_ids)
D = _g.width
H = _g.kv_heads
QH = _g.q_heads
N = 4096
TAIL_MAX = 2 * P
# The signed HICHQ4 kernels use a 256-element rotation and a 16-row Q tile.
assert P == D == framing.GROUP == 256, (P, D, framing.GROUP)
assert H > 0 and QH % H == 0 and 0 < QH // H <= 16, (QH, H)
GROUP = QH // H
LAYOUT = framing.layout(L * P * H * D * 2, 1)
assert LAYOUT.raw_bytes == _g.raw_frames()["k"], (LAYOUT, _g.raw_frames())
assert LAYOUT.encoded_bytes == _g.frames()["k"], (LAYOUT, _g.frames())
RAW_PAGE_BYTES = 2 * LAYOUT.raw_bytes
CHARGE_PAGES = 6
A = "resident-a"
B = "resident-b"
MODE = os.environ.get("RESIDENT_POLICY", "native")
ROOT = Path(os.environ["RESIDENT_RUN"])
HOST_ENABLED = os.environ.get("RESIDENT_HOST", "0") == "1"
HOST_FRAME_ARENA = None
DECODE = os.environ.get("RESIDENT_DECODE", "materialized")
assert DECODE in {"materialized", "fused_diagnostic"}
HOST_STATE_RESERVE_BYTES = 160 * 1024**2
HOST_STATE_ARENA = None
ACTIVE = {}
CHECKPOINT = None
REASSIGNED = set()
MATRIX = None
GPU_STAGE = None
FA_WORK = None
COUNTS = {"decode": 0, "mixed_decode": 0, "triton_prefill": 0, "mixed_triton_prefill": 0, "materialized_decode": 0, "fused_decode": 0}
TAIL_EVIDENCE = set()


def write(name, **values):
    from full_tp import trace_fields
    values.update(trace_fields())
    with (ROOT / "residency.jsonl").open("a") as f:
        f.write(json.dumps({"event": name, "wall_ns": time.time_ns(), **values}) + "\n")


def get_layers(pool):
    mapping = pool.full_attention_layer_id_mapping
    assert len(mapping) == L, (len(mapping), L)
    layers = sorted(mapping, key=mapping.get)
    assert tuple(layers) == _g.dense_ids, (tuple(layers), _g.dense_ids)
    assert tuple(mapping[layer] for layer in layers) == tuple(range(L)), mapping
    return layers


def sha(tensor):
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(raw).hexdigest()


def page_ids(index):
    return sorted({int(x) for x in index.to("cpu").tolist()})


def assert_slots(slots):
    block = slots.reshape(-1, P)
    offsets = torch.arange(P, device=slots.device)
    assert (block > 0).all().item()
    assert torch.equal(block % P, offsets.expand_as(block))
    pages = block[:, 0] // P
    assert pages.unique().numel() == pages.numel()
    return pages


def make_host_reserve():
    global HOST_STATE_ARENA
    if HOST_STATE_ARENA is None:
        HOST_STATE_ARENA = torch.zeros(
            HOST_STATE_RESERVE_BYTES, dtype=torch.uint8, device="cpu", pin_memory=True,
        )
        write("host_state_reserve", bytes=HOST_STATE_ARENA.nbytes, policy=MODE)


def prepare_object(scheduler, req, slot, prefix):
    global CHECKPOINT, GPU_STAGE, FA_WORK
    assert CHECKPOINT is None and MODE in {"keep", "promote"}
    gpu_pool = scheduler.token_to_kv_pool_allocator.get_kvcache()
    assert type(gpu_pool).__name__ == "HybridLinearKVPool"
    layers = get_layers(gpu_pool)
    baseline_alloc = torch.cuda.memory_allocated()
    source = prefix.clone().to(torch.int64)
    pages = assert_slots(source)
    framing.MAGIC = hq.MAGIC
    encoder = hq.HummingEncoder(torch.bfloat16)
    GPU_STAGE = torch.empty((1, L, P, H, D), dtype=torch.bfloat16, device=source.device)
    frames = torch.zeros((2, N // P, LAYOUT.encoded_bytes), dtype=torch.uint8, device=source.device)
    FA_WORK = torch.empty((2, (N + TAIL_MAX) // P, P, H, D),
                         dtype=torch.bfloat16, device=source.device)
    s = scheduler.req_to_token_pool
    mamba_index = s.get_mamba_indices(torch.tensor([slot], device=source.device, dtype=torch.long))
    state_idx = s.translate_mamba_indices(mamba_index)
    assert state_idx.numel() == 1 and state_idx[0].item() > 0
    nr = int(state_idx.item())
    native_state = s.mamba_pool.mamba_cache
    assert not s.mamba_pool._slot_siblings

    used = 0

    def read_state_rows(source):
        nonlocal used
        prototype = source[:, nr]
        size = prototype.nbytes
        assert used + size <= HOST_STATE_RESERVE_BYTES
        destination = HOST_STATE_ARENA[used:used + size].view(source.dtype).reshape(prototype.shape)
        used += size
        for layer in range(source.shape[0]):
            destination[layer].copy_(source[layer, nr])
        return destination

    conv = [read_state_rows(x) for x in native_state.conv]
    temporal = read_state_rows(native_state.temporal)
    state = (conv, temporal)
    assert len(temporal.shape) > 2 and conv
    assert bool(torch.isfinite(temporal).all())
    assert all(bool(torch.isfinite(x).all()) for x in conv)
    with torch.inference_mode():
        for side, getter in enumerate((gpu_pool.get_key_buffer, gpu_pool.get_value_buffer)):
            for page, locs in enumerate(source.reshape(-1, P)):
                for offset, layer_id in enumerate(layers):
                    store = getter(layer_id)
                    assert store.dtype == torch.bfloat16 and store.shape[-2:] == (H, D)
                    torch.index_select(store, 0, locs, out=GPU_STAGE[0, offset])
                encoder.encode(GPU_STAGE.view(1, -1), frames[side, page:page + 1])
    native_encoder = framing.BatchCodec4(threads=4)
    crc = []
    for side in frames:
        for frame in side:
            host = frame.cpu()
            jobs = [(host.data_ptr(), LAYOUT.raw_bytes, 1)]
            native_encoder.seal_many(jobs)
            native_encoder.check_many(jobs)
            raw_header = bytes(host[:framing.HEADER.size].numpy())
            crc.append(framing.HEADER.unpack(raw_header)[-1])
            frame[:framing.HEADER.size].copy_(host[:framing.HEADER.size])
    resident_bytes = frames.nbytes + FA_WORK.nbytes + GPU_STAGE.nbytes
    assert resident_bytes + 2 * 1024**2 < CHARGE_PAGES * RAW_PAGE_BYTES
    cap = scheduler.token_to_kv_pool_allocator.size
    CHECKPOINT = {
        "id": req.rid, "owner": slot, "frames": frames, "state": state, "pages": pages,
        "native_origin": source, "layers": layers, "status": "source",
    }
    write("checkpoint", rid=req.rid, pool_slot=slot, token_boundary=N,
          native_committed=int(req.kv.kv_committed_len),
          state_slot=int(state_idx.item()), temporal_bytes=temporal.nbytes,
          temporal_sha256=sha(temporal), conv_bytes=sum(x.nbytes for x in conv),
          conv_sha256=[sha(x) for x in conv], frame_bytes=frames.nbytes, crc=crc,
          encoder_cubin=encoder.cubin_sha256, layers=[int(x) for x in layers],
          old_pages=page_ids(pages), extra_allocated_bytes=torch.cuda.memory_allocated() - baseline_alloc,
          reserved_bytes=CHARGE_PAGES * RAW_PAGE_BYTES, explicit_resident_bytes=resident_bytes,
          native_allocator_tokens=int(cap), native_page_bytes=RAW_PAGE_BYTES)


def demote(scheduler, req, row, slot):
    cp = CHECKPOINT
    assert cp["status"] == "source" and slot == cp["owner"]
    assert req.kv.cache_protected_len == 0
    assert torch.equal(cp["native_origin"], row[:N].to(torch.int64))
    suffix = row[N:N + 1]
    assert suffix[0].item() > P - 1 and suffix[0].item() % P == 0
    alloc = scheduler.token_to_kv_pool_allocator
    assert type(alloc).__name__ == "PagedTokenToKVPoolAllocator"
    assert alloc.free_group is None
    before = alloc.available_size()
    row[:N].copy_(torch.arange(N, device=row.device, dtype=row.dtype) % P)
    if req.prefix_indices.numel() >= N:
        req.prefix_indices[:N].copy_(row[:N])
    torch.cuda.synchronize()
    alloc.free_page_ids(cp["pages"])
    after = alloc.available_size()
    assert after == before + N
    available = set(page_ids(alloc.get_all_free_pages()))
    assert set(page_ids(cp["pages"])).issubset(available)
    cp["status"] = "compressed"
    ACTIVE[slot] = cp
    write("demoted", rid=req.rid, pool_slot=slot, returned_slots=N,
          available_before=before, available_after=after,
          actual_available_pages=sorted(available), raw_suffix_first_slot=int(suffix[0].item()))
    (ROOT / "demoted").touch()


def promote(scheduler, row, obj):
    alloc = scheduler.token_to_kv_pool_allocator
    if alloc.available_size() < N:
        return False
    before = alloc.available_size()
    slots = alloc.alloc(N)
    if slots is None:
        return False
    pool = alloc.get_kvcache()
    assert type(pool).__name__ == "HybridLinearKVPool"
    size = P * H * D
    try:
        for i, lid in enumerate(obj["layers"]):
            for side, dst in zip(obj["frames"], pool.get_kv_buffer(lid), strict=True):
                kv_direct._inverse_to_slots[(size // 256 // 4, N // P)](
                    side, dst, slots, LAYOUT.encoded_bytes, LAYOUT.count, i * size,
                    size, H * D, P, 4, num_warps=4,
                )
        torch.cuda.synchronize()
    except Exception:
        alloc.free(slots)
        raise
    row[:N].copy_(slots.to(row.dtype))
    obj["status"] = "promoted"
    ACTIVE.pop(obj["owner"])
    obj["frames"] = None
    write("promoted", rid=obj["id"], actual_new_pages=page_ids(slots[::P] // P),
          available_before=before, available_after=alloc.available_size())
    return True


def after_batch(scheduler, batch):
    if not batch.reqs or batch.forward_mode.is_idle():
        return
    if HOST_ENABLED:
        from host_execution import after_batch as host_after_batch
        host_after_batch(scheduler, batch)
        return
    make_host_reserve()
    if MODE == "native":
        return
    assert scheduler.tree_cache.is_chunk_cache()
    row_table = scheduler.req_to_token_pool.req_to_token
    for req in batch.reqs:
        slot = int(req.kv.req_pool_idx)
        row = row_table[slot]
        n = int(req.kv.kv_committed_len)
        if req.rid == A:
            if CHECKPOINT is None and batch.forward_mode.is_extend() and n == N:
                torch.cuda.synchronize()
                prepare_object(scheduler, req, slot, row[:N])
            if CHECKPOINT is None:
                continue
            if CHECKPOINT["status"] == "source" and n == N + 1:
                torch.cuda.synchronize()
                demote(scheduler, req, row, slot)
            elif CHECKPOINT["status"] == "compressed" and MODE == "promote" and n > N + 1:
                promote(scheduler, row, CHECKPOINT)
        elif req.rid == B and CHECKPOINT is not None and n > 0:
            physical = set(page_ids((row[:n:P] // P).unique()))
            hits = physical.intersection(page_ids(CHECKPOINT["pages"]))
            more = hits - REASSIGNED
            if more:
                REASSIGNED.update(more)
                write("reallocated", rid=req.rid, pool_slot=slot, live_tokens=n,
                      pages=sorted(more), producer_still_compressed=bool(ACTIVE))


def clip_ranges(kv, ranges):
    if not ACTIVE or kv.req_pool_idx is None or int(kv.req_pool_idx) not in ACTIVE:
        return ranges
    obj = ACTIVE[int(kv.req_pool_idx)]
    prefix = obj.get("endpoint_tokens", N)
    return [(max(prefix, start), end) for start, end in ranges if end > prefix]


def released(req):
    global CHECKPOINT, FA_WORK, GPU_STAGE
    if CHECKPOINT is None or req.rid != CHECKPOINT["id"]:
        return
    obj = ACTIVE.pop(CHECKPOINT["owner"], None)
    assert CHECKPOINT["status"] == "promoted" or obj is CHECKPOINT
    write("released", rid=req.rid, last_status=CHECKPOINT["status"],
          reallocated_pages=sorted(REASSIGNED), calls=dict(COUNTS))
    CHECKPOINT = None
    FA_WORK = None
    GPU_STAGE = None


def owner_indices(forward_batch):
    ids = forward_batch.req_pool_indices_cpu
    if ids is None:
        ids = forward_batch.req_pool_indices.to("cpu")
    return [int(x) for x in ids.tolist()]


def rotation(device):
    global MATRIX
    if MATRIX is None:
        matrix = torch.ones((1, 1), device=device, dtype=torch.float32)
        for _ in range(8):
            matrix = torch.cat((torch.cat((matrix, matrix), 1), torch.cat((matrix, -matrix), 1)))
        MATRIX = matrix * (D ** -0.5)
    return MATRIX


def direct(query, obj, layer_index, tail):
    n_tail = tail[0].shape[0]
    assert 0 < n_tail <= TAIL_MAX
    p_splits = N // 1024
    t_splits = triton.cdiv(n_tail, P)
    splits = p_splits + t_splits
    device = query.device
    matrix = rotation(device)
    table = torch.arange(N // P, device=device, dtype=torch.int32)
    part = torch.empty((QH, splits, D), dtype=torch.float32, device=device)
    lse = torch.empty((QH, splits), dtype=torch.float32, device=device)
    query = query.view(QH, D)
    q_rot = query.float() @ matrix
    pre = torch.empty_like(q_rot)
    suffix = torch.empty_like(q_rot)
    kernels.stage1[(H, p_splits)](
        q_rot, *obj["frames"].unbind(), table, part, lse, D, GROUP, H, 16, 64, 1024,
        N, LAYOUT.encoded_bytes, 4096 + LAYOUT.count // 2, layer_index * P * H, P,
        splits, 0, True, num_warps=4,
    )
    kernels.stage1[(H, t_splits)](
        query, *tail, table, part, lse, D, GROUP, H, 16, 32, P,
        n_tail, 0, 0, 0, P, splits, p_splits, False, num_warps=4,
    )
    kernels.merge[(QH,)](
        part, lse, pre, suffix, D, splits, p_splits,
        triton.next_power_of_2(splits), num_warps=8,
    )
    return (pre @ matrix + suffix).to(query.dtype)


def materialized_decode(backend, q, obj, layer_index, tail, logits, lse, splits, split_cap):
    assert FA_WORK is not None
    elements = P * H * D
    for side, source in enumerate(obj["frames"]):
        hq.decode_range(source, FA_WORK[side, :N // P].view(N // P, elements),
                        LAYOUT.count, layer_index * elements, elements)
        FA_WORK[side].view(-1, H, D)[N:N + tail[0].shape[0]].copy_(tail[side])
    live = N + tail[0].shape[0]
    out = torch.empty_like(q)
    kv = tuple(side.view(-1, H, D) for side in FA_WORK)
    backend.decode_attention_fwd(
        q, *kv, out, torch.tensor([0, live], device=q.device, dtype=torch.int32),
        torch.arange(live, device=q.device, dtype=torch.int32), logits, lse, splits,
        split_cap, D ** -0.5, 1.0, 1.0, page_size=P,
    )
    return out


def check_math(candidate, out, obj, layer_index, live, after_reuse):
    diff = candidate.float().view_as(out) - out.float()
    rel = (diff.norm() / out.float().norm().clamp_min(1e-9)).item()
    maximum = (diff.abs().max() / out.float().abs().max().clamp_min(1e-9)).item()
    write("consumer_correctness", rid=obj["id"], after_reuse=after_reuse, live_tokens=live,
          layer=int(obj["layers"][layer_index]), relative_l2=rel, normalized_linf=maximum,
          output_sha256=sha(candidate), materialized_sha256=sha(out))
    assert rel < 0.02 and maximum < 0.02, (rel, maximum)


def restore_slots(pool, checkpoint, slots):
    size = P * H * D
    n_pages = checkpoint["endpoint_tokens"] // P
    assert slots.numel() == checkpoint["endpoint_tokens"]
    for index, lid in enumerate(checkpoint["layers"]):
        for side, target in zip(checkpoint["frames"], pool.get_kv_buffer(lid), strict=True):
            kv_direct._inverse_to_slots[(size // 256 // 4, n_pages)](
                side, target, slots, LAYOUT.encoded_bytes, LAYOUT.count, index * size,
                size, H * D, P, 4, num_warps=4,
            )
