"""Grouped-Q split-KV attention over HICHQ4 or the native BF16 suffix."""
import triton
import triton.language as tl


@triton.jit
def signed_pairs(frame, row, valid, D: tl.constexpr):
    pair = tl.arange(0, D // 2)
    byte = tl.load(frame + row[:, None] * (D // 2) + pair[None, :],
                   valid[:, None], 0).to(tl.int32)
    low = ((byte & 15) ^ 8) - 8
    high = (((byte >> 4) & 15) ^ 8) - 8
    return tl.join(low, high).reshape(row.shape[0], D).to(tl.float16)


@triton.jit
def stage1(Q, K, V, KVAUX, PART, LSE,
           D: tl.constexpr, G: tl.constexpr, KVH: tl.constexpr, M: tl.constexpr,
           N: tl.constexpr, CHUNK: tl.constexpr, LENGTH: tl.constexpr,
           STRIDE: tl.constexpr, SCALE_START: tl.constexpr, FIRST_ROW: tl.constexpr,
           PAGE: tl.constexpr, ALL_SPLITS: tl.constexpr, SPLIT_START: tl.constexpr,
           COMPRESSED: tl.constexpr):
    kvhead = tl.program_id(0)
    split = tl.program_id(1)
    head = kvhead * G + tl.arange(0, M)
    active_head = tl.arange(0, M) < G
    d = tl.arange(0, D)
    q = tl.load(Q + head[:, None] * D + d[None, :], active_head[:, None], 0).to(tl.float16)
    offset = split * CHUNK
    limit = tl.minimum(offset + CHUNK, LENGTH)
    tiles = tl.arange(0, N)
    m = tl.full((M,), float("-inf"), tl.float32)
    l = tl.zeros((M,), tl.float32)
    o = tl.zeros((M, D), tl.float32)
    scale: tl.constexpr = 1.4426950408889634 / 16.0
    for start in range(offset, limit, N):
        token = start + tiles
        valid = token < limit
        if COMPRESSED:
            frame_id = tl.load(KVAUX + token // PAGE, valid, 0).to(tl.int64)
            row = FIRST_ROW + token % PAGE * KVH + kvhead
            k_frame = K + frame_id[:, None] * STRIDE + 4096
            v_frame = V + frame_id[:, None] * STRIDE + 4096
            k_payload = signed_pairs(k_frame, row, valid, D)
            v_payload = signed_pairs(v_frame, row, valid, D)
            k_scales = (K + frame_id * STRIDE + SCALE_START).to(tl.pointer_type(tl.float32))
            v_scales = (V + frame_id * STRIDE + SCALE_START).to(tl.pointer_type(tl.float32))
            ks = tl.load(k_scales + row, valid, 0)
            vs = tl.load(v_scales + row, valid, 0)
            s = tl.dot(q, tl.trans(k_payload)) * (ks[None, :] * scale)
        else:
            row = (token * KVH + kvhead) * D
            k_payload = tl.load(K + row[:, None] + d[None, :], valid[:, None], 0).to(tl.float16)
            v_payload = tl.load(V + row[:, None] + d[None, :], valid[:, None], 0).to(tl.float16)
            s = tl.dot(q, tl.trans(k_payload)) * scale
        s = tl.where(valid[None, :], s, float("-inf"))
        new_m = tl.maximum(m, tl.max(s, axis=1))
        p = tl.exp2(s - new_m[:, None])
        alpha = tl.exp2(m - new_m)
        l = l * alpha + tl.sum(p, axis=1)
        if COMPRESSED:
            o = tl.dot((p * vs[None, :]).to(tl.float16), v_payload, acc=o * alpha[:, None])
        else:
            o = tl.dot(p.to(tl.float16), v_payload, acc=o * alpha[:, None])
        m = new_m
    slot = head * ALL_SPLITS + SPLIT_START + split
    tl.store(PART + slot[:, None] * D + d[None, :], o / l[:, None], active_head[:, None])
    tl.store(LSE + slot, m + tl.log2(l), active_head)


@triton.jit
def merge(PART, LSE, PREFIX, SUFFIX, D: tl.constexpr, SPLITS: tl.constexpr,
          PREFIX_SPLITS: tl.constexpr, REDUCE: tl.constexpr):
    head = tl.program_id(0)
    d = tl.arange(0, D)
    s = tl.arange(0, REDUCE)
    row = tl.load(LSE + head * SPLITS + s, s < SPLITS, float("-inf"))
    peak = tl.max(row, axis=0)
    total = tl.sum(tl.exp2(row - peak), axis=0)
    prefix = tl.zeros((D,), tl.float32)
    suffix = tl.zeros((D,), tl.float32)
    per_step: tl.constexpr = 16
    entries = tl.arange(0, per_step)
    for start in range(0, SPLITS, per_step):
        pos = start + entries
        norm = tl.load(LSE + head * SPLITS + pos, pos < SPLITS, float("-inf"))
        gain = tl.exp2(norm - peak) / total
        partial = tl.load(PART + ((head * SPLITS + pos[:, None]) * D + d[None, :]),
                          pos[:, None] < SPLITS, 0)
        value = partial * gain[:, None]
        prefix += tl.sum(tl.where(pos[:, None] < PREFIX_SPLITS, value, 0), axis=0)
        suffix += tl.sum(tl.where(pos[:, None] >= PREFIX_SPLITS, value, 0), axis=0)
    tl.store(PREFIX + head * D + d, prefix)
    tl.store(SUFFIX + head * D + d, suffix)
