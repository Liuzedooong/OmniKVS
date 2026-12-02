"""Bounded two-slot Host expansion and the pinned Triton attention primitives."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from itertools import accumulate

import torch

import resident
from missing_suffix.geometry import PAGE, HEADS, WIDTH, QUERY_HEADS, align

BLOCK_PAGES = 32
EVENT = "missing_suffix_triton_blocks"
MAX_ROWS = 64


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


@dataclass(frozen=True)
class Slab:
    block_pages: int
    slots: int
    workspace: int
    pointer: int
    state: int
    prefix: int
    outputs: int
    lse: int
    output_bytes: int
    lse_bytes: int
    size: int


def scratch_bytes(queries):
    return 2 * queries * QUERY_HEADS * WIDTH * 4, 2 * queries * QUERY_HEADS * 4


def slab_layout(shape, state_bytes, frame, capacity):
    pages = min(BLOCK_PAGES, shape.missing_pages)
    slots = 1 if shape.missing_pages <= pages else 2
    # Two banks and BF16 element size.
    work = slots * pages * PAGE * HEADS * WIDTH * 4
    pointers = align(2 * shape.missing_pages * 8)
    outputs, lse = scratch_bytes(shape.query_bound)
    prefix_size = align(shape.endpoint * 8)
    separate = work + pointers + align(state_bytes) + prefix_size + align(outputs) + align(lse)
    if separate + align(frame) <= capacity:
        pointer = work
        state = pointer + pointers
        prefix = state + align(state_bytes)
    else:
        pointer = max(work, align(state_bytes))
        state = 0
        prefix = pointer + pointers
    out = prefix + prefix_size
    return Slab(pages, slots, work, pointer, state, prefix, out, out + align(outputs),
                outputs, lse, out + align(outputs) + align(lse))


def scratch(lease, offset, queries):
    out_bytes, lse_bytes = scratch_bytes(queries)
    out = lease.view(offset, out_bytes).view(torch.float32)
    lse = lease.view(offset + align(out_bytes), lse_bytes).view(torch.float32)
    return out.view(2, queries, QUERY_HEADS, WIDTH), lse.view(2, queries, QUERY_HEADS)


def intervals(pages, cap):
    require(pages > 0 and 0 < cap <= BLOCK_PAGES, "invalid Host rolling block geometry")
    return tuple((lo, min(lo + cap, pages)) for lo in range(0, pages, cap))


class BlockPipeline:
    """Expanded slots live in the primary GG lease and retain both stream fences."""

    def __init__(self, obj, lease, layout):
        self.obj, self.lease, self.layout = obj, lease, layout
        self.capacity = obj["shape"].query_bound
        self.work = lease.view(0, layout.workspace).view(torch.bfloat16).view(
            layout.slots, 2, layout.block_pages, PAGE, HEADS, WIDTH)
        self.ranges = intervals(obj["shape"].missing_pages, layout.block_pages)
        self.stream = torch.cuda.Stream(device=self.work.device) if layout.slots == 2 else None
        self.ready = tuple(torch.cuda.Event() for _ in range(layout.slots)) if self.stream else ()
        self.used = tuple(torch.cuda.Event() for _ in range(layout.slots)) if self.stream else ()
        self.has_use = [False] * layout.slots
        self.copy_tail = torch.cuda.Event() if self.stream else None
        self.copy_started = False
        self.initial = None
        self.retire_event = None
        self.error = None

    def record_use(self):
        use = self.obj["last_use"]
        stream = torch.cuda.current_stream(self.work.device)
        event = use.get(stream.cuda_stream)
        if event is None:
            event = use[stream.cuda_stream] = torch.cuda.Event()
        event.record(stream)

    def _submit(self, block, layer, expand):
        lo, hi = self.ranges[block]
        slot = block % self.layout.slots
        if self.stream is None:
            expand(self.obj["addresses"][:, lo:hi], layer, self.work[slot, :, :hi - lo])
        else:
            with torch.cuda.stream(self.stream):
                if self.has_use[slot]:
                    self.stream.wait_event(self.used[slot])
                try:
                    expand(self.obj["addresses"][:, lo:hi], layer, self.work[slot, :, :hi - lo])
                    self.ready[slot].record(self.stream)
                finally:
                    self.copy_tail.record(self.stream)
                    self.copy_started = True

    @contextmanager
    def blocks(self, layer):
        from missing_suffix.mapped import expand

        require(self.error is None, "rolling attention lease is poisoned")
        compute = torch.cuda.current_stream(self.work.device)
        if self.stream is not None and self.initial is None:
            self.initial = torch.cuda.Event()
            self.initial.record(compute)
            self.stream.wait_event(self.initial)

        def consume():
            for i, (lo, hi) in enumerate(self.ranges):
                slot = i % self.layout.slots
                if self.stream is not None:
                    compute.wait_event(self.ready[slot])
                    if i + 1 < len(self.ranges):
                        self._submit(i + 1, layer, expand)
                try:
                    yield hi - lo, self.work[slot, :, :hi - lo]
                finally:
                    if self.stream is not None:
                        self.used[slot].record(compute)
                        self.has_use[slot] = True

        iterator = consume()
        try:
            self._submit(0, layer, expand)
            yield iterator
        except BaseException as exc:
            self.error = exc
            raise
        finally:
            iterator.close()
            self.record_use()

    def finish_copy(self):
        if self.copy_started:
            self.copy_tail.synchronize()
        if self.error is not None:
            raise RuntimeError("failed private rolling attention read") from self.error

    def release(self):
        # Copy stream reads and writes are fenced by finish_copy. The original
        # Owner releases the only primary lease and borrowed Host frame ticket.
        pass

    def quarantine(self, error):
        self.error = error

    def output_scratch(self, count, decode):
        stream = torch.cuda.current_stream(self.work.device)
        for owner_stream, event in self.obj["last_use"].items():
            if owner_stream != stream.cuda_stream:
                stream.wait_event(event)
        if decode and self.capacity > 1:
            if self.retire_event is None:
                signaled = torch.cuda.Event()
                signaled.record(stream)
                self.retire_event = signaled
            if self.retire_event.query():
                out, lse = scratch_bytes(1)
                new_size = self.layout.outputs + align(out) + align(lse)
                backup = self.lease.backup
                with backup._gpu_cv:
                    old = self.lease.lease
                    self.lease.lease = backup.gpu_temp.shrink(old, new_size)
                    backup._gpu_cv.notify_all()
                self.capacity = 1
                resident.write("missing_suffix_triton_prefill_workspace_returned", rid=self.obj["id"],
                    previous_gg_bytes=old.size, decode_gg_bytes=self.lease.lease.size,
                    freed_gg_bytes=old.size - self.lease.lease.size)
        require(0 < count <= self.capacity and (not decode or count == 1),
                "Triton private query workspace exceeded the charged extent")
        # Every Q=1 read uses the small layout even before the fence releases the tail.
        partial, lse = scratch(self.lease, self.layout.outputs, 1 if decode else self.capacity)
        return partial[:, :count], lse[:, :count]


@dataclass(frozen=True)
class NativeSpan:
    low: int
    high: int
    first: int
    last: int
    indices: torch.Tensor
    offsets: torch.Tensor
    query_offsets: torch.Tensor | None
    query_counts: tuple


@dataclass(frozen=True)
class Plan:
    row: int
    slot: int
    live_queries: int
    obj: dict
    first: int
    last: int
    real_prefix: torch.Tensor
    native_offsets: torch.Tensor
    query_offsets: torch.Tensor
    rolling_offsets: tuple
    local_slots: torch.Tensor
    peers: tuple


def cumsum(lengths):
    return tuple(accumulate(lengths, initial=0))


def bind(backend, batch, phase):
    rows = batch.batch_size
    slots = getattr(batch, "req_pool_indices_cpu", None)
    require(slots is not None and slots.device.type == "cpu" and slots.shape == (rows,),
            "missing live scheduler request-slot mirror")
    host_slots = slots.tolist()
    owners = [(row, slot) for row, slot in enumerate(host_slots) if slot in resident.ACTIVE]
    if not owners:
        return False
    require(len(owners) == len(resident.ACTIVE) == 1 and len(set(host_slots)) == rows
            and 0 < rows <= MAX_ROWS and batch.spec_info is None,
            "unsupported Triton mixed ownership or speculation")
    [owned] = owners
    row, slot = owned
    obj = resident.ACTIVE[slot]
    shape = obj.get("shape")
    require(obj.get("host") and shape is not None and obj["status"] == "compressed"
            and obj.get("metadata_binding") == (slot, obj["id"], shape.endpoint),
            "missing certified private owner and signed Host endpoint")
    if phase == "decode":
        require(batch.seq_lens_cpu is not None and batch.seq_lens_cpu.device.type == "cpu",
                "private graph decode lost the live CPU sequence lengths")
        query_counts = (1,) * rows
        prefix_counts = tuple(batch.seq_lens_cpu.tolist())  # Decode CSR includes the just-written token.
    else:
        query_counts = tuple(batch.extend_seq_lens_cpu or ())
        prefix_counts = tuple(batch.extend_prefix_lens_cpu or ())
    require(len(prefix_counts) == len(query_counts) == rows and min(prefix_counts) >= 0
            and min(query_counts) > 0 and prefix_counts[row] >= shape.endpoint,
            "Triton private/peer boundaries disagree with the live ForwardBatch")
    md = backend.forward_metadata
    kv, ptr = md.kv_indices, md.kv_indptr
    require(md.custom_mask is None and ptr.numel() >= rows + 1,
            "private path requires ordinary static Triton CSR")
    qends, kends = cumsum(query_counts), cumsum(prefix_counts)
    require(kv.numel() >= kends[-1] and batch.out_cache_loc.shape == (qends[-1],)
            and batch.req_pool_indices.shape[:1] == (rows,),
            "Triton CSR or append slots disagree with live row geometry")
    p_cpu = torch.tensor(kends, device=kv.device, dtype=ptr.dtype)
    mirrored = slots.to(device=kv.device, non_blocking=True)
    torch._assert_async(((ptr[:rows + 1] == p_cpu).all() & (batch.req_pool_indices == mirrored).all()),
                        "Triton live scheduler device mirrors drifted")
    qo = None
    if phase == "extend":
        qo = md.qo_indptr
        require(qo.numel() >= rows + 1, "Triton private prefill lost its live query CSR")
        torch._assert_async((qo[:rows + 1] == torch.tensor(qends, device=kv.device, dtype=qo.dtype)).all(),
                            "Triton live query CSR disagrees with the scheduler")
    all_indices = backend.req_to_token
    require(all(0 <= number < all_indices.shape[0] for number in host_slots),
            "scheduler private/peer slot outside physical request map")
    start, stop = qends[row:row + 2]
    end = prefix_counts[row]
    prefix = kv[kends[row]:kends[row + 1]]
    native = torch.cat((prefix[:shape.head], prefix[shape.endpoint:]))
    gap = prefix[shape.head:shape.endpoint]
    upper = backend.token_to_kv_pool.size + PAGE
    append = batch.out_cache_loc
    actual = (all_indices[slot, end - 1:end] if phase == "decode"
              else all_indices[slot, end:end + stop - start])
    require(actual.numel() == stop - start and native.numel() > 0,
            "private request has no authoritative real Device span")
    torch._assert_async(((prefix == all_indices[slot, :end]).all()
                         & (gap >= 0).all() & (gap < PAGE).all()
                         & (native >= PAGE).all() & (native < upper).all()
                         & (append >= PAGE).all() & (append < upper).all()
                         & (append[start:stop] == actual).all()),
                        "missing signed Host dummy span, real Device prefix/tail, or physical append row")
    peers = []
    for lo, hi in ((0, row), (row + 1, rows)):
        if lo == hi:
            continue
        real = kv[kends[lo]:kends[hi]]
        torch._assert_async(((real >= PAGE).all() & (real < upper).all()),
                            "private dummy entered ordinary Triton peer CSR")
        peers.append(NativeSpan(lo, hi, qends[lo], qends[hi], real,
            ptr[lo:hi + 1] - kends[lo], qo[lo:hi + 1] - qends[lo] if qo is not None else None,
            query_counts[lo:hi]))
    pipeline = obj["block_pipeline"]
    block_counts = tuple(sorted({hi - lo for lo, hi in pipeline.ranges}))
    values = [(0, native.numel()), (0, stop - start), *((0, p * PAGE) for p in block_counts)]
    integers = torch.tensor(values, device=kv.device, dtype=ptr.dtype)
    return Plan(row, slot, qends[-1], obj, start, stop, native, integers[0], integers[1],
                tuple(zip(block_counts, integers[2:])),
                torch.arange(pipeline.layout.block_pages * PAGE, dtype=kv.dtype, device=kv.device), tuple(peers))


def triton_extend(backend, layer, q, k, v, o, kcache, vcache, qptr, ptr, slots, counts, **options):
    backend.extend_attention_fwd(q, k.contiguous(), v.contiguous(), o, kcache, vcache,
        qptr, ptr, slots, None, True, None, max(counts), 1., 1.,
        sm_scale=layer.scaling, page_size=PAGE, extend_seq_lens_cpu=counts, **options)


def triton_decode(backend, layer, q, o, kcache, vcache, offsets, slots, lo, hi, lse=None, *, native_splits=None):
    metadata = backend.forward_metadata
    split_lse = metadata.attn_lse[lo:hi]
    if lse is not None:
        split_lse.fill_(-torch.inf)
    backend.decode_attention_fwd(q, kcache, vcache, o, offsets, slots,
        metadata.attn_logits[lo:hi], split_lse,
        metadata.num_kv_splits[lo:hi] if native_splits is None else native_splits, backend.max_kv_splits,
        layer.scaling, 1., 1., has_mla=False, use_pdl=backend.use_pdl, page_size=PAGE)
    if lse is not None:
        torch.logsumexp(split_lse, dim=-1, out=lse)


def private_attention(backend, layer, plan, phase, q, k, v, output, kcache, vcache):
    from sglang.kernels.ops.attention.merge_state import merge_state_triton

    pipe = plan.obj["block_pipeline"]
    row_start, row_stop = plan.first, plan.last
    queries = q[row_start:row_stop].contiguous()
    ks, vs = k[row_start:row_stop], v[row_start:row_stop]
    partial, lse = pipe.output_scratch(row_stop - row_start, phase == "decode")
    block_count = dict(plan.rolling_offsets)
    layer_index = plan.obj["layers"].index(layer.layer_id)
    with pipe.blocks(layer_index) as blocks:
        if phase == "decode":
            triton_decode(backend, layer, queries, partial[0], kcache, vcache,
                          plan.native_offsets, plan.real_prefix, plan.row, plan.row + 1, lse=lse[0])
        else:
            triton_extend(backend, layer, queries, ks, vs, partial[0], kcache, vcache,
                          plan.query_offsets, plan.native_offsets, plan.real_prefix, (len(queries),),
                          lse_extend=lse[0])
        for pages, work in blocks:
            left, right = (bank.view(-1, HEADS, WIDTH) for bank in work)
            if phase == "decode":
                triton_decode(backend, layer, queries, partial[1], left, right,
                              block_count[pages], plan.local_slots[:pages * PAGE], plan.row, plan.row + 1,
                              lse=lse[1])
            else:
                triton_extend(backend, layer, queries, ks[:0], vs[:0], partial[1], left, right,
                              plan.query_offsets, block_count[pages], plan.local_slots[:0], (len(queries),),
                              lse_extend=lse[1], skip_extend=True, identity_kv_indices=True)
            merge_state_triton(partial[0], lse[0], partial[1], lse[1], output=partial[0], output_lse=lse[0])
        output[row_start:row_stop].copy_(partial[0])


def forward_if_private(phase, backend, q, k, v, layer, batch, save, options, write_loc):
    from os import environ
    if environ.get('OSDI_STRICT_MULTI_OWNER') == '1' and resident.ACTIVE:
        from multi_worker import forward
        return forward(phase, backend, q, k, v, layer, batch, save, options, write_loc)
    if not resident.ACTIVE:
        return None
    attribute = "_osdi_rolling_triton_" + phase
    plan = getattr(batch, attribute, None)
    if plan is None:
        plan = bind(backend, batch, phase)
        setattr(batch, attribute, plan)
    if plan is False:
        return None
    require(resident.ACTIVE.get(plan.slot) is plan.obj and k is not None and v is not None
            and save and all(value is None for value in options) and not layer.is_cross_attention
            and layer.attn_type.value == "decoder" and layer.sliding_window_size in (None, -1)
            and layer.logit_cap == 0 and layer.scaling == WIDTH ** -0.5 and layer.xai_temperature_len <= 0
            and layer.k_scale is None and layer.v_scale is None
            and (layer.tp_q_head_num, layer.tp_k_head_num, layer.tp_v_head_num, layer.qk_head_dim, layer.v_head_dim)
                == (QUERY_HEADS, HEADS, HEADS, WIDTH, WIDTH)
            and not backend.use_mla and backend.dcp_size == 1 and not backend.enable_deterministic
            and backend.page_size == PAGE and not backend.use_sliding_window_kv_pool
            and not backend.kv_index_translator.is_translating
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and (not q.is_cuda or not torch.cuda.is_current_stream_capturing()),
            "unsupported private Triton layer, dtype, attention flags or capture")
    real = plan.live_queries
    require(len(q) == len(k) == len(v) == real and batch.out_cache_loc.numel() == real,
            "private attention must receive the unpadded live queries")
    q = q.contiguous().view(real, QUERY_HEADS, WIDTH)
    k = k.view(real, HEADS, WIDTH)
    v = v.view(real, HEADS, WIDTH)
    existing = getattr(batch, "_attn_output", None) if phase == "extend" else None
    output = torch.empty_like(q) if existing is None else existing.view_as(q)
    md = backend.forward_metadata
    require(md.swa_out_cache_loc is None and md.out_cache_loc_full_physical is None,
            "Triton private append must use the native nontranslated FULL physical slot")
    backend._set_kv_buffer(batch, layer, write_loc(batch.out_cache_loc, None), k, v)
    kcache, vcache = backend.token_to_kv_pool.get_kv_buffer(layer.layer_id)
    require(kcache.shape == vcache.shape and kcache.shape[-2:] == (HEADS, WIDTH)
            and kcache.dtype == vcache.dtype == q.dtype, "wrong native Triton K/V backing")
    private_attention(backend, layer, plan, phase, q, k, v, output, kcache, vcache)
    for span in plan.peers:
        sl = slice(span.first, span.last)
        if phase == "decode":
            triton_decode(backend, layer, q[sl], output[sl], kcache, vcache,
                          span.offsets, span.indices, span.low, span.high)
        else:
            triton_extend(backend, layer, q[sl], k[sl], v[sl], output[sl], kcache, vcache,
                          span.query_offsets, span.offsets, span.indices, span.query_counts)
    if phase == "decode":
        resident.COUNTS["decode"] += 1
        resident.COUNTS["mixed_decode"] += bool(plan.peers)
        resident.COUNTS["materialized_decode"] += 1
    else:
        resident.COUNTS["triton_prefill"] += 1
        resident.COUNTS["mixed_triton_prefill"] += bool(plan.peers)
    if layer.layer_id == plan.obj["layers"][0]:
        pipe = plan.obj["block_pipeline"]
        steps = plan.obj.setdefault("rolling_steps", {})
        step = steps[phase] = steps.get(phase, 0) + 1
        state = plan.obj.setdefault("rolling_sampled", set())
        frame = (phase, batch.batch_size, plan.row)
        if frame not in state or step in (1, 2, 8, 16, 31):
            state.add(frame)
            resident.write(EVENT, rid=plan.obj["id"], phase=phase, step=step,
                           rows=batch.batch_size, private_row=plan.row, request_slot=plan.slot,
                           native_peer_rows=batch.batch_size - 1, backend=type(backend).__name__,
                           private_query_rows=plan.last - plan.first, blocks=len(pipe.ranges),
                           block_pages=pipe.layout.block_pages, missing_pages=plan.obj["shape"].missing_pages,
                           rolling_slots=pipe.layout.slots, rolling_workspace_bytes=pipe.layout.workspace,
                           cuda_copy_stream=pipe.stream is not None, host_route="mapped_authenticated_hichq")
    return output.view(real, QUERY_HEADS * WIDTH)
