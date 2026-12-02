"""Keep a bounded subset of authenticated HICHQ4 frames in the existing GG slab."""

import triton
import triton.language as tl

from missing_suffix.geometry import FRAME_BYTES, align


def target_pages(free, largest, table, reserve, frame, source_pages, remaining):
    from_bytes = max(0, min(largest, free - reserve) - table) // (2 * frame)
    # Eight pages per fill, with at least one subsequent use of each tranche.
    return min(source_pages, from_bytes, max(0, remaining - 1) * 8)

FILL_PAGES = 8
MIN_PAGES = 4
MIN_REMAINING = 16


@triton.jit(do_not_specialize=["start", "count", "pages", "stride"])
def _publish_frames(TABLE, DST, start, count, pages, stride,
                    frame_bytes: tl.constexpr, batch: tl.constexpr):
    bank = tl.program_id(0)
    page = start + tl.arange(0, batch)
    frame = DST + (bank * pages + page) * frame_bytes
    tl.store(TABLE + bank * stride + page, frame.to(tl.int64), page < start + count)


class PackedFrames:
    """The table and all frame copies share one allocation and one producer stream."""

    def __init__(self, owner, source, lease, pages, resident, host_frames, first_page):
        if len(host_frames) != 2 or any(len(bank) != source.size(1) - first_page for bank in host_frames):
            raise ValueError('retention differs from the verified Host frame ordering')
        self.host_frames = host_frames
        self.fill_events = []
        self.owner, self.source, self.lease, self.pages = owner, source, lease, pages
        self.resident = resident
        self.first_page = first_page
        self.mapped_pages = source.size(1) - first_page
        self.stream = owner.batch._strict_copy
        self.table = lease.view(0, source.numel() * 8).view(source.dtype).view(source.shape)
        self.frames = lease.view(align(source.numel() * 8), 2 * pages * FRAME_BYTES)
        self.filled = 0

    def fill(self):
        import torch

        if self.filled == self.pages:
            return 0
        count = min(self.pages - self.filled, FILL_PAGES)
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        with torch.cuda.stream(self.stream):
            begin.record(self.stream)
            if self.filled == 0:
                self.table.copy_(self.source)
            for bank, frames in enumerate(self.host_frames):
                for page in range(self.filled, self.filled + count):
                    offset = (bank * self.pages + page) * FRAME_BYTES
                    target = self.frames.narrow(0, offset, FRAME_BYTES)
                    target.copy_(frames[page], non_blocking=True)
            _publish_frames[(2,)](self.table[:, self.first_page:], self.frames, self.filled, count, self.pages,
                                   self.table.stride(0), FRAME_BYTES, FILL_PAGES, num_warps=1)
            end.record(self.stream)
        self.fill_events.append((begin, end))
        self.filled += count
        return count

    def close(self, reason):
        arena = self.owner.batch
        try:
            self.lease.release(arena._record(self.stream))
        except BaseException as error:
            arena._quarantine(error)
            raise
        self.owner._packed_frames = None
        self.resident.write("missing_suffix_packed_retention_release", rid=self.owner.rid,
                            reason=reason, retained_pages=self.filled, arena=arena.snapshot(),
                            fill_cuda_ms=[begin.elapsed_time(end) for begin, end in self.fill_events])


def maybe_fill(entry, layer, rows, resident):
    obj = entry.obj
    owner = obj["arena_owner"]
    arena = owner.batch
    if layer.layer_id != obj["layers"][0] or len(arena.owners) != 1:
        return
    state = getattr(owner, "_packed_frames", None)
    if state is None:
        steps = obj.get("strict_multi_steps", {}).get("decode", 0)
        # Only borrow on actual mixed decode, after prefill scratch is retired.
        if (rows < 2 or owner.shape.query_bound != 1 or steps < 2
                or getattr(owner, "_packed_attempted", False)):
            return
        first_page = entry.reuse.pages if entry.reuse is not None else 0
        source = obj["addresses"]
        if source.stride(1) != 1 or source.shape != (2, obj["shape"].missing_pages):
            raise RuntimeError("packed retention requires the live signed Host table")
        # The decode-step path normally has ample time to amortize small
        # tranches. A previously completed short reader never gets here.
        remaining = obj["packed_max_new_tokens"] - 1 - steps
        table_bytes = align(source.numel() * 8)
        space = arena.snapshot()
        pages = target_pages(space['free_bytes'], space['largest_free_block'], table_bytes,
                             align(arena.ordinary_reserve), FRAME_BYTES,
                             source.size(1) - first_page, remaining)
        if remaining < MIN_REMAINING or pages < MIN_PAGES:
            return
        owner._packed_attempted = True
        while pages >= MIN_PAGES:
            lease = arena._lease_class.try_acquire(
                arena.backup, table_bytes + 2 * pages * FRAME_BYTES, arena.ordinary_reserve)
            if lease is not None:
                break
            pages -= min(FILL_PAGES, max(1, pages - MIN_PAGES))
        else:
            return
        # Publish the lease before any launch so failures can quarantine it.
        try:
            state = owner._packed_frames = PackedFrames(owner, source, lease, pages, resident, tuple(bank[first_page:] for bank in obj['packed_host_frames']), first_page)
        except BaseException:
            lease.release()
            raise
        resident.write("missing_suffix_packed_retention_acquire", rid=obj["id"],
                       arena_lease_bytes=lease.lease.size, target_pages=pages,
                       ordinary_frame_reserve_bytes=arena.ordinary_reserve,
                       native_slot_charge=0, mixed_rows=rows, decode_steps=steps,
                       arena=arena.snapshot())
    try:
        filled = state.fill()
    except BaseException as error:
        arena._quarantine(error)
        raise
    if filled:
        resident.write("missing_suffix_packed_retention_fill", rid=obj["id"],
                       copied_pages=filled, retained_pages=state.filled,
                       mapped_pages=state.mapped_pages - state.filled,
                       copied_frame_bytes=2 * filled * FRAME_BYTES, mixed_rows=rows)
