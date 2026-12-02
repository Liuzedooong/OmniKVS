"""Run an authenticated Host range against selected live Q=1 Triton decode rows."""

from contextlib import contextmanager

import torch
import triton
import triton.language as tl

from owner_proof import SharedBlock, shared_blocks
from step_read_plan import StepRead


@triton.jit
def live_row(index, R0, R1, R2, R3):
    return tl.where(index < 2, tl.where(index == 0, R0, R1), tl.where(index == 2, R2, R3))


@triton.jit(do_not_specialize=["R0", "R1", "R2", "R3"])
def pack_queries(Q, Packed, R0, R1, R2, R3,
                 COUNT: tl.constexpr, QH: tl.constexpr, G: tl.constexpr,
                 PITCH: tl.constexpr, D: tl.constexpr):
    h = tl.program_id(0)
    d = tl.arange(0, D)
    kh, local = h // PITCH, h % PITCH
    row = live_row(local // G, R0, R1, R2, R3)
    head = kh * G + local % G
    q = tl.load(Q + (row * QH + head) * D + d, local < COUNT * G, other=0.)
    tl.store(Packed + h * D + d, q)


@triton.jit(do_not_specialize=["R0", "R1", "R2", "R3"])
def merge_queries(Out, LSE, Part, PartLSE, R0, R1, R2, R3,
                  QH: tl.constexpr, G: tl.constexpr, PITCH: tl.constexpr, D: tl.constexpr):
    local, head = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, D)
    row = live_row(local, R0, R1, R2, R3)
    dst = row * QH + head
    src = (head // G) * PITCH + local * G + head % G
    a, b = tl.load(LSE + dst), tl.load(PartLSE + src)
    peak = tl.maximum(a, b)
    x, y = tl.exp(a - peak), tl.exp(b - peak)
    value = tl.load(Out + dst * D + d) * (x / (x + y))
    value += tl.load(Part + src * D + d) * (y / (x + y))
    tl.store(Out + dst * D + d, value)
    tl.store(LSE + dst, peak + tl.log(x + y))


def _checked_rows(block, live_rows):
    if not isinstance(block, SharedBlock) or block.state != "planned":
        return ()
    rows = tuple(live_rows.get(p.rid) for p in block.owners)
    if (not 2 <= len(rows) <= 4 or any(type(row) is not int or row < 0 for row in rows)
            or len(set(rows)) != len(rows)):
        return ()
    for proven in shared_blocks(block.owners):
        if proven.owners != block.owners or not proven.begin <= block.begin < block.end <= proven.end:
            continue
        start, stop = block.begin - proven.begin, block.end - proven.begin
        if block.addresses == tuple(bank[start:stop] for bank in proven.addresses):
            return rows
    return ()


def _reap_completed_reads(owners):
    for block in {prior for owner in owners for prior in owner.pending}:
        if isinstance(block, StepRead):
            if block.completed():
                block.finish()
            continue
        fences = set(block.uses.values())
        if block.state == "reading" and fences and None not in fences and all(f.query() for f in fences):
            # Match the SharedBlock terminal bookkeeping after nonblocking
            # checks. An unfinished block remains pending for owner close.
            block.state = "finished"
            for proof in block.owners:
                proof.pending.remove(block)


@contextmanager
def consume_shared_decode(block, live_rows, *, enabled, pipeline, address_table,
                          packed_scratch, attend, grouped_head_tile, local_slots, offsets, splits,
                          step_read=None, layer_id=None, attend_rows=None):
    """Yield a per-layer consumer or None to use the caller's private path.

    The worker owns the pipeline and dedicated pointer/packed views in its
    leases until this dispatch completes. Call and consume on one compute
    stream and worker thread. 'attend' is the ordinary grouped Triton stage1
    and LSE reducer for packed Q, with leased intermediate split state.
    Reap completed proofs on the next shared dispatch. Owner close retains
    the SharedBlock fence for any outstanding dispatch.
    """
    if enabled and step_read is not None:
        rows = block.rows
        if step_read.plan is not block or rows != tuple(live_rows.get(p.rid) for p in block.owners):
            raise RuntimeError("cached shared Host range belongs to another live batch")
    else:
        rows = _checked_rows(block, live_rows) if enabled else ()
    if not rows:
        yield None
        return

    device = address_table.device if attend_rows is not None else packed_scratch[0].device
    pages = block.end - block.begin
    if (pipeline.ranges[-1][1] != pages or address_table.shape != (2, pages)
            or address_table.dtype != torch.int64 or address_table.device != device
            or not address_table.is_contiguous()):
        raise ValueError("shared Host range does not fit its leased pipeline")

    compute = torch.cuda.current_stream(device)
    previous = pipeline.addresses
    if step_read is None:
        _reap_completed_reads(block.owners)
        block.begin_read()
    else:
        step_read.begin_read(compute, layer_id, _reap_completed_reads)
    try:
        # Update once per decode batch. The existing copy stream sees the new
        # table only after past reads and the current compute-stream write.
        staged_addresses = torch.tensor(block.addresses, dtype=torch.int64, pin_memory=True)
        address_table.copy_(staged_addresses, non_blocking=True)
        if pipeline.stream is not None:
            pipeline.stream.wait_stream(compute)
        pipeline.addresses = address_table

        if attend_rows is not None:
            # The partial plan already keeps every row's original block
            # boundaries. Share its decoded bytes, then keep that row's
            # split count and accumulation rather than using the lead's.
            def consume_rows(layer, q, output, lse):
                with pipeline.blocks(layer) as chunks:
                    for count, work in chunks:
                        attend_rows(count, work)

            yield consume_rows
            return

        q_buf, out_buf, lse_buf = packed_scratch
        row_args = rows + (0,) * (4 - len(rows))
        kv_heads, width = pipeline.work.shape[-2:]

        def consume(layer, q, output, lse):
            if (q.ndim != 3 or q.size(0) <= max(rows) or q.size(2) != width
                    or q.size(1) % kv_heads or triton.next_power_of_2(width) != width
                    or output.shape != q.shape or lse.shape != q.shape[:2]
                    or q.dtype != torch.bfloat16 or output.dtype != torch.float32 or lse.dtype != torch.float32
                    or any(t.device != device or not t.is_contiguous() for t in (q, output, lse))):
                raise ValueError("live Q=1 rows do not fit the shared decode geometry")
            q_heads = q.size(1)
            group = q_heads // kv_heads
            pitch = triton.cdiv(len(rows) * group, grouped_head_tile) * grouped_head_tile
            heads = kv_heads * pitch
            if (q_buf.shape[0] != 1 or q_buf.shape[2] != width or q_buf.shape[1] < heads
                    or out_buf.shape != q_buf.shape or lse_buf.shape != q_buf.shape[:2]
                    or q_buf.dtype != torch.bfloat16 or out_buf.dtype != torch.float32 or lse_buf.dtype != torch.float32
                    or any(t.device != device or not t.is_contiguous() for t in packed_scratch)):
                raise ValueError("packed GQA workspace is too small for live consumers")
            packed, part, part_lse = q_buf[:, :heads], out_buf[:, :heads], lse_buf[:, :heads]
            pack_queries[(heads,)](q, packed, *row_args, len(rows), q_heads, group, pitch, width)
            with pipeline.blocks(layer) as chunks:
                for count, work in chunks:
                    k, v = (bank.view(-1, kv_heads, width) for bank in work)
                    attend(packed, k, v, part, part_lse, offsets[count], local_slots[:k.shape[0]], splits)
                    merge_queries[(len(rows), q_heads)](
                        output, lse, part, part_lse, *row_args, q_heads, group, pitch, width)

        yield consume
    finally:
        pipeline.addresses = previous
        if pipeline.stream is not None:
            compute.wait_stream(pipeline.stream)
        if step_read is None:
            fence = torch.cuda.Event()
            fence.record(compute)
            for proof in block.owners:
                block.record_fence(proof, fence)
        else:
            step_read.record_fence(compute, torch.cuda.Event)
