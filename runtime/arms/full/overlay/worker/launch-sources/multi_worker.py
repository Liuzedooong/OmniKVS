"""Live strict Triton multi-owner forwarding with independently verified Host ranges."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from itertools import accumulate
from math import prod
from os import environ

_SMOKE_PEER_NUMERICS = environ.get("OSDI_TP8_SHARED_NUMERICS") == "1"

_HISTORY_DISPATCH_PROFILE = environ.get("OSDI_HISTORY_DISPATCH_PROFILE")
_TP8_NUMERICS = environ.get('OSDI_TP8_SHARED_NUMERICS') == '1'

import torch
import triton

from batch_workspace import BLOCK_PAGES
from missing_suffix.geometry import HEADS, PAGE, QUERY_HEADS, WIDTH, align
from owner_proof import shared_blocks
from mixed_page_runtime import IndexState
from shared_page_layout import reserve_prefix
from page_plan import build as certify_shared_page_slots
from rolling_workspace import query_scratch, rolling_blocks
from shared_decode import consume_shared_decode
from step_read_plan import StepRead, bind_step_reads
from history_ranges import choose as choose_history_range, usable as history_range_usable

MAX_ROWS = 64


@dataclass(frozen=True)
class Row:
    slot: int
    obj: dict | None
    low: int
    high: int
    indices: torch.Tensor
    offsets: torch.Tensor
    queries: torch.Tensor | None
    reuse: object = None

    @property
    def borrowed(self):
        if self.reuse is None:
            return None
        if self.reuse.preserve_order or self.reuse.sponsor_rid != self.obj["id"]:
            return self.reuse
        return None

    @property
    def native_prefix_pages(self):
        return self.retained_pages if self.borrowed is None else 0

    @property
    def retained_pages(self):
        return self.reuse.pages if self.reuse is not None else 0


@dataclass(frozen=True)
class Plan:
    rows: tuple
    indices: torch.Tensor
    offsets: torch.Tensor
    local_slots: torch.Tensor
    block_offsets: dict
    step_reads: tuple | None
    page_state: IndexState = field(default_factory=IndexState)
    history_range: object = None
    native_decode_splits: torch.Tensor | None = None


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def bind(backend, batch, active, phase):
    rows = batch.batch_size
    slots = getattr(batch, "req_pool_indices_cpu", None)
    require(slots is not None and slots.device.type == "cpu" and slots.shape == (rows,),
            "strict multi-owner batch requires the scheduler slot mirror")
    slot_ids = slots.tolist()
    if not any(slot in active for slot in slot_ids):
        return None
    require(len(set(slot_ids)) == rows and 0 < rows <= MAX_ROWS and batch.spec_info is None,
            "unsupported strict packed batch topology")
    if phase == "decode":
        lens = batch.seq_lens_cpu
        require(lens is not None and lens.device.type == "cpu", "missing live decode lengths")
        lengths, queries = tuple(lens.tolist()), (1,) * rows
    else:
        lengths = tuple(batch.extend_prefix_lens_cpu or ())
        queries = tuple(batch.extend_seq_lens_cpu or ())
    require(len(lengths) == len(queries) == rows and min(lengths) >= 0 and min(queries) > 0,
            "strict packed CSR sizes disagree with live batch")

    md = backend.forward_metadata
    kv, ptr = md.kv_indices, md.kv_indptr
    require(md.custom_mask is None and ptr.numel() >= rows + 1
            and kv.is_contiguous() and kv.dtype in (torch.int32,torch.int64)
            and ptr.dtype in (torch.int32,torch.int64), "unsupported strict packed CSR")
    ends, qends = tuple(accumulate(lengths, initial=0)), tuple(accumulate(queries, initial=0))
    require(kv.numel() >= ends[-1] and batch.out_cache_loc.shape == (qends[-1],)
            and batch.req_pool_indices.shape == (rows,), "inconsistent strict packed CSR extent")
    def ints(values):
        return torch.tensor(values, device=kv.device, dtype=ptr.dtype)
    torch._assert_async(((ptr[:rows+1] == ints(ends)).all()
                         & (batch.req_pool_indices == slots.to(kv.device, non_blocking=True)).all()),
                        "strict multi-owner scheduler mirrors changed")
    if phase == "extend":
        require(md.qo_indptr.numel() >= rows + 1, "missing strict query offsets")
        torch._assert_async((md.qo_indptr[:rows+1] == ints(qends)).all(), "strict query mirrors changed")
    physical = backend.req_to_token
    upper = backend.token_to_kv_pool.size + PAGE
    out_slots = batch.out_cache_loc
    torch._assert_async(((out_slots >= PAGE) & (out_slots < upper)).all(), "invalid native append")
    owners = []
    for row, slot in enumerate(slot_ids):
        require(0 <= slot < physical.shape[0], "invalid strict live request slot")
        obj = active.get(slot)
        begin, end = ends[row:row+2]
        lo, hi = qends[row:row+2]
        length = lengths[row]
        require(phase == "extend" or length > 0, "strict decode row has no native append")
        raw = kv[begin:end]
        wrote = (physical[slot,length-1:length] if phase == "decode"
                 else physical[slot,length:length + hi-lo])
        require(wrote.numel() == hi-lo, "strict physical append extent changed")
        torch._assert_async(((raw == physical[slot,:length]).all() & (out_slots[lo:hi] == wrote).all()),
                            "strict request ownership or append changed")
        reuse = None
        if obj is not None:
            shape = obj["shape"]
            require(obj.get("arena_owner") is not None and obj.get("host") and obj["status"] == "compressed"
                    and obj.get("metadata_binding") == (slot,obj["id"],shape.endpoint)
                    and length >= shape.endpoint and shape.missing > 0,
                    "strict owner has no signed Host span")
            gap = raw[shape.head:shape.endpoint]
            torch._assert_async(((gap >= 0) & (gap < PAGE)).all(), "invalid signed Host gap")
            reuse = obj.get("native_reuse") if phase == "decode" else None
            native_segments = (raw[:shape.head], raw[shape.endpoint:])
            if reuse is not None:
                require(environ.get("OSDI_STRICT_MULTI_SHARE") == "1"
                        and environ.get("OSDI_STRICT_STEP_READ_PLAN") == "1",
                        "borrowed native pages require the attested per-step read planner")
                reuse.assert_reader(obj, check_live=True)
                borrowed = reuse.slots
                require(type(reuse.pages) is int and 0 < reuse.pages < shape.missing_pages
                        and shape.head % PAGE == 0 and shape.missing == shape.missing_pages * PAGE
                        and borrowed.shape == (reuse.pages * PAGE,) and borrowed.dtype == torch.int64
                        and borrowed.device == kv.device and borrowed.is_contiguous(),
                        "invalid borrowed native page geometry")
                compute = torch.cuda.current_stream(kv.device)
                reuse.wait(compute)
                try:
                    raw = (torch.cat((native_segments[0], borrowed.to(kv.dtype), native_segments[1]))
                           if reuse.sponsor_rid == obj["id"] and not reuse.preserve_order else torch.cat(native_segments))
                finally:
                    # Keep the borrowed index storage alive even if this bind fails.
                    reuse.use(compute)
            else:
                raw = torch.cat(native_segments)
        torch._assert_async(((raw >= PAGE) & (raw < upper)).all(), "dummy reached native Triton")
        owners.append(Row(slot,obj,lo,hi,raw,ints((0,raw.numel())),
                          ints((0,hi-lo)) if phase == "extend" else None,reuse))
    # Native CSR can exceed unique physical slots when rows share a head, and
    # remains read-only. Only active Host holes are removed.
    native = torch.cat(tuple(r.indices for r in owners)) if phase == "decode" else None
    native_offsets = ints(tuple(accumulate((r.indices.numel() for r in owners), initial=0)))
    local = torch.arange(BLOCK_PAGES*PAGE,dtype=kv.dtype,device=kv.device)
    remaining = {r.obj["shape"].missing_pages - r.native_prefix_pages for r in owners if r.obj is not None}
    block_sizes = {min(n, BLOCK_PAGES) for n in remaining} | {n % BLOCK_PAGES for n in remaining}
    step_reads = history_range = None
    if (phase == "decode" and environ.get("OSDI_STRICT_MULTI_SHARE") == "1"
            and environ.get("OSDI_STRICT_STEP_READ_PLAN") == "1"):
        private = {entry.obj["id"]: (row, entry.obj)
                   for row, entry in enumerate(owners) if entry.obj is not None}
        # ModelRunner already agreed on the ordered owner set across TP.
        # A single owner has no cross-reader range and needs no second vote.
        step_reads = ()
        if len(private) >= 2:
            retained = {entry.obj["id"]: entry.reuse for entry in owners if entry.native_prefix_pages}
            step_reads = bind_step_reads(private, PAGE, retained)
            if environ.get("OSDI_STRICT_PARTIAL_SHARED_RANGE") == "1":
                history_range = choose_history_range(private, retained, step_reads, PAGE, BLOCK_PAGES)
                if history_range is not None:
                    step_reads += (history_range.step,)
                    block_sizes.update(history_range.sizes)
            from full_tp import sync_reads
            step_reads, history_range = sync_reads(batch, step_reads, history_range)
    bound = Plan(tuple(owners),native,native_offsets,local,{n:ints((0,n*PAGE)) for n in block_sizes if n},
                 step_reads, history_range=history_range)
    if phase == "decode":
        lead = next(row.obj for row in owners if row.obj is not None)
        object.__setattr__(bound, "_osdi_joint_decode_step", lead.get("strict_multi_steps", {}).get("decode", 0) + 1)
        object.__setattr__(bound, "_osdi_joint_step_lead", lead["id"])
    return bound


class ArenaPipe:
    """Expose the existing shared-consumer interface over actual GG slot scopes."""
    def __init__(self, obj, compute, reads, skip=0, use_packed=False, count=None, borrowed=None, banks=None):
        self.borrowed, self.banks, self.skip = borrowed, banks, skip
        self.borrowed_pages = min(max(0, borrowed.pages - skip), count if count is not None
                                  else obj["shape"].missing_pages - skip) if borrowed is not None else 0
        remaining = obj["shape"].missing_pages - skip
        pages = remaining if count is None else count
        require(type(skip) is int and type(pages) is int and skip >= 0 and 0 < pages <= remaining,
                "rolling pointer slice exceeds the verified Host span")
        self.packed_pages = 0
        self.addresses = obj["addresses"][:, skip:skip + pages]
        if use_packed:
            state = getattr(obj["arena_owner"], "_packed_frames", None)
            if state is not None and state.filled:
                self.addresses = state.table[:, skip:skip + pages]
                self.packed_pages = retained_overlap(skip, pages, self.borrowed_pages,
                                                     state.first_page, state.filled)
        self.reads = reads
        self.owner = obj["arena_owner"]
        self.stream = self.owner.batch._strict_copy
        self.compute = compute
        require(self.addresses.shape == (2, pages), "rolling pointer table differs from its retained span")
        self.ranges = tuple((lo, min(lo + BLOCK_PAGES, pages)) for lo in range(0, pages, BLOCK_PAGES))
        self.work = self.owner.batch.expansion.view(0,self.owner.batch.expansion.lease.requested).view(
            torch.bfloat16).view(2,2,BLOCK_PAGES,PAGE,HEADS,WIDTH)

    @contextmanager
    def blocks(self, layer):
        callback = self.expand_with_view if self.borrowed_pages else None
        with rolling_blocks(self.owner,self.addresses,layer,self.stream,self.compute,expand_range=callback) as active:
            def measured():
                if self.packed_pages:
                    self.reads[2] += self.packed_pages
                for (lo, hi), (pages, work) in zip(self.ranges, active, strict=True):
                    host_pages = hi-max(lo,min(hi,self.borrowed_pages))
                    self.reads[0] += host_pages
                    self.reads[1] += host_pages > 0
                    yield pages, work

            yield measured()


    @contextmanager
    def attention_blocks(self, layer, index_dtype, *, direct=False, page_plan=False, instrument=None):
        """Yield (pages, staged BF16 banks, native tokens, optional page bases)."""
        index = None
        bases = None
        if direct and self.borrowed is not None and self.borrowed.decode_indices is not None:
            # Stock decode and split-graph replay build the CSR independently.
            # The real page allocator already owns contiguous int64 token indices.
            if index_dtype == torch.int64 and self.borrowed.slots.dtype == torch.int64:
                index = self.borrowed.slots
                bases = getattr(self.borrowed, "decode_bases_wide", None) if page_plan else None
            else:
                index = self.borrowed.decode_indices
                bases = self.borrowed.decode_bases if page_plan else None
        limit = 0
        if (index is not None and index.dtype == index_dtype
                and (not page_plan or (bases is not None and bases.dtype == index_dtype))):
            # A queued view keeps the original block and merge order. A
            # partial first cold block uses the existing split source copy.
            limit = self.borrowed_pages // BLOCK_PAGES * BLOCK_PAGES
        if not limit:
            with self.blocks(layer) as blocks:
                yield ((n, target, None, None) for n, target in blocks)
            return

        from missing_suffix.mapped import expand
        native_begin = self.skip
        native_end = native_begin + limit
        require(index.is_contiguous() and index.numel() >= native_end * PAGE,
                "direct native token indices lost their lease geometry")
        if bases is not None:
            require(bases.is_contiguous() and bases.numel() >= native_end,
                    "direct native page bases lost their lease geometry")
        cold_ranges = self.ranges[limit // BLOCK_PAGES:]

        def cold_expand(addresses, layer_index, target, lo, hi):
            lo, hi = lo + limit, hi + limit

            def submit():
                if lo < self.borrowed_pages:
                    self.expand_with_view(addresses, layer_index, target, lo, hi)
                else:
                    expand(addresses, layer_index, target)

            if instrument is None:
                submit()
            else:
                instrument(submit)

        def ordered(cold):
            if self.packed_pages:
                self.reads[2] += self.packed_pages
            for start in range(native_begin, native_end, BLOCK_PAGES):
                stop = start + BLOCK_PAGES
                self.reads[3] += BLOCK_PAGES
                yield BLOCK_PAGES, None, index[start*PAGE:stop*PAGE], (
                    bases[start:stop] if bases is not None else None)
            for (lo, hi), (n, target) in zip(cold_ranges, cold, strict=True):
                host_pages = hi - max(lo, min(hi, self.borrowed_pages))
                self.reads[0] += host_pages
                self.reads[1] += host_pages > 0
                yield n, target, None, None

        # Entering launches the first cold/mixed block on the producer before
        # the first native attention launch. The direct blocks need no slots,
        # copy-stream events or per-block ready/use fences.
        if cold_ranges:
            with rolling_blocks(self.owner, self.addresses[:, limit:], layer, self.stream, self.compute,
                                expand_range=cold_expand) as cold:
                yield ordered(cold)
        else:
            yield ordered(())

    def expand_with_view(self, addresses, layer, target, lo, hi):
        # Preserve the original K/V blocks, attention kernels and merge
        # order. Only the source of each BF16 page changes.
        from missing_suffix.mapped import expand

        view_pages = max(0,min(hi,self.borrowed_pages)-lo)
        if view_pages:
            self.borrowed.wait(self.stream)
            start = (self.skip+lo)*PAGE
            slots = self.borrowed.slots[start:start+view_pages*PAGE]
            for bank, block in zip(self.banks, target, strict=True):
                torch.index_select(bank,0,slots,out=block[:view_pages].view(-1,HEADS,WIDTH))
            self.borrowed.use(self.stream)
        if view_pages < hi-lo:
            expand(addresses[:,view_pages:],layer,tuple(block[view_pages:] for block in target))


@contextmanager
def layer_workspace(arena, q, max_splits):
    """One charged Q=1 scratch allocation, pooled until the last arena owner closes."""
    state = getattr(arena, "_strict_decode_scratch", None)
    if state is None:
        fp = torch.float32
        max_pages = 1024
        specs = (((MAX_ROWS,QUERY_HEADS,WIDTH),fp), ((MAX_ROWS,QUERY_HEADS),fp),
                 ((2,max_pages),torch.int64))
        cursor, layout = 0, []
        for shape, dtype in specs:
            count = prod(shape)*dtype.itemsize
            layout.append((cursor,count,dtype,shape))
            cursor += align(count)
        lease = arena._lease_class.try_acquire(arena.backup,cursor,arena.ordinary_reserve)
        if lease is None:
            yield None
            return
        state = arena._strict_decode_scratch = (lease,max_splits,layout,{})
    lease, splits, layout, tails = state
    require(splits == max_splits,"same strict arena changed split geometry")
    compute = torch.cuda.current_stream(q.device)
    for stream, event in tails.items():
        if stream != compute.cuda_stream:
            compute.wait_event(event)
    try:
        yield tuple(lease.view(off,n).view(dtype).view(shape) for off,n,dtype,shape in layout)
    finally:
        try:
            tails[compute.cuda_stream] = arena._record(compute)
        except BaseException as error:
            lease.quarantine(error)
            arena._quarantine(error)
            raise


def attend(stock, reducer, layer, q, k, v, out, norm, offsets, indices, cuts, tiles, den, use_pdl, bases=None, local_identity=False):
    b,h,d = q.shape
    if bases is None and not local_identity:
        stock._decode_grouped_att_m_fwd(q,k,v,tiles,den,offsets,indices,cuts,tiles.shape[2],
                                       layer.scaling,0.,use_pdl=use_pdl,page_size=PAGE)
    else:
        stock._decode_grouped_att_m_fwd(q,k,v,tiles,den,offsets,indices,cuts,tiles.shape[2],
                                       layer.scaling,0.,use_pdl=use_pdl,page_size=PAGE,
                                       page_bases=bases,local_identity=local_identity)
    reducer[(b,h)](tiles,den,out,norm,1.,offsets,cuts,None,
        tiles.stride(0),tiles.stride(1),tiles.stride(2),out.stride(0),out.stride(1),
        MAX_KV_SPLITS=tiles.shape[2],MIN_BLOCK_KV=stock._MIN_BLOCK_KV,BLOCK_DV=d,Lv=d,
        HAS_SINK=False,USE_PDL=use_pdl,FORCED_KV_SPLITS=0,num_warps=4,num_stages=2,
        **({"launch_pdl": True} if use_pdl else {}))


def decode(backend, layer, plan, q, out, kcache, vcache, stock, reducer, workspace, compute, reads, forward_iter):
    from sglang.kernels.ops.attention.merge_state import merge_state_triton
    from rolling_private import triton_decode

    md = backend.forward_metadata
    private = {r.obj["id"]:(row,r) for row,r in enumerate(plan.rows) if r.obj is not None}
    from mixed_page_runtime import page_views, record
    native_bases, rolling_bases = page_views(plan, private, workspace)

    def partial_attention(row, k, v, dest, lse, offs, indices, bases=None):
        view = slice(row,row+1)
        attend(stock,reducer,layer,q[view],k,v,dest,lse,offs,indices,md.num_kv_splits[view],
               md.attn_logits[view],md.attn_lse[view],backend.use_pdl,bases)

    def independent(row, entry, accumulator, lse, part, part_lse, skip=None, count=None):
        start = entry.native_prefix_pages if skip is None else skip
        pipe = ArenaPipe(entry.obj,compute,reads,skip=start,use_packed=True,count=count,
                         borrowed=entry.borrowed,banks=(kcache,vcache))
        direct = (len(private) == 1 and skip is None and count is None and entry.borrowed is not None
                  and entry.borrowed.preserve_order
                  and environ.get("OSDI_CEILING_DIRECT_VIEW", "1") == "1"
                  and kcache.ndim == vcache.ndim == 3
                  and kcache.is_contiguous() and vcache.is_contiguous())
        if entry.borrowed is not None and layer.layer_id == entry.obj["layers"][0]:
            view_key = (entry.borrowed.lease_id, direct, str(plan.local_slots.dtype), rolling_bases is not None)
            if entry.obj.get("_direct_view_witness") != view_key:
                import resident
                resident.write("native_view_decode_binding", rid=entry.obj["id"], lease_id=entry.borrowed.lease_id,
                               eligible=direct, index_dtype=str(plan.local_slots.dtype),
                               physical_slots_dtype=str(entry.borrowed.slots.dtype),
                               bases_required=rolling_bases is not None, metadata=entry.borrowed.decode_metadata is not None,
                               contiguous_banks=kcache.is_contiguous() and vcache.is_contiguous(),
                               retained_pages=entry.borrowed.pages)
                entry.obj["_direct_view_witness"] = view_key
        with pipe.attention_blocks(entry.obj["layers"].index(layer.layer_id), plan.local_slots.dtype,
                                   direct=direct, page_plan=rolling_bases is not None) as blocks:
            for count, chunk, native_ids, native_bases in blocks:
                if native_ids is not None:
                    partial_attention(row,kcache,vcache,part,part_lse,plan.block_offsets[count],native_ids,native_bases)
                else:
                    k,v = (bank.view(-1,HEADS,WIDTH) for bank in chunk)
                    partial_attention(row,k,v,part,part_lse,plan.block_offsets[count],plan.local_slots[:count*PAGE],rolling_bases)
                merge_state_triton(accumulator,lse,part,part_lse,output=accumulator,output_lse=lse)

    if workspace is None:
        # Maintain the authoritative strict row partition even if additional
        # optional batch scratch is unavailable.
        for row, entry in enumerate(plan.rows):
            sl = slice(row,row+1)
            if entry.obj is None:
                cuts = None if plan.native_decode_splits is None else plan.native_decode_splits[sl]
                triton_decode(backend,layer,q[sl],out[sl],kcache,vcache,entry.offsets,entry.indices,
                              row,row+1,native_splits=cuts)
            else:
                owner = entry.obj["arena_owner"]
                with owner.scratch(compute):
                    part,norm = query_scratch(owner,1)
                    partial_attention(row,kcache,vcache,part[0],norm[0],entry.offsets,entry.indices)
                    independent(row,entry,part[0],norm[0],part[1],norm[1])
                    out[sl].copy_(part[0])
        record(plan, private, layer, native_bases, rolling_bases)
        return (0,len(private))

    accum,lse,address = workspace
    shared_page_enabled = (environ.get("OSDI_UNIFIED_SHARED_PAGE_INDEX") == "1"
                           and len(private) >= 2 and plan.step_reads is not None)
    region = reserve_prefix(plan,address.numel(),PAGE) if shared_page_enabled else None
    if region is not None:
        start,count = region
        native_bases = certify_shared_page_slots(plan.offsets,plan.indices,address.flatten().narrow(0,start,count))
    if layer.layer_id == next(iter(private.values()))[1].obj['layers'][0]:
        trace = getattr(plan, '_page_witness_emitted', False)
        if not trace and shared_page_enabled:
            object.__setattr__(plan, '_page_witness_emitted', True)
            counts = next(iter(private.values()))[1].obj.get('strict_multi_steps', {}).get('decode',0)
            if counts in (0,1,6,15,30,63,127,255):
                import resident
                resident.write('shared_page_address_layout', owners=len(private),rows=len(plan.rows),
                    checked=region is not None, address_slots=address.numel(),region=region,
                    native_slots=plan.indices.numel(), groups=len(plan.step_reads or ()))
    n = q.size(0)
    accum,lse = accum[:n],lse[:n]
    attend(stock,reducer,layer,q,kcache,vcache,accum,lse,plan.offsets,plan.indices,
           md.num_kv_splits[:n] if plan.native_decode_splits is None else plan.native_decode_splits,
           md.attn_logits[:n],md.attn_lse[:n],backend.use_pdl,native_bases)


    def accumulate_private(entries, tails, segment):
        for (row, entry), intervals in zip(entries, tails, strict=True):
            skip, count = intervals[segment]
            if count:
                temp, norm = query_scratch(entry.obj["arena_owner"], 1)
                independent(row,entry,accum[row:row+1],lse[row:row+1],temp[1],norm[1],skip,count)

    handled = set()
    sharing = environ.get("OSDI_STRICT_MULTI_SHARE") == "1"
    groups = plan.step_reads if plan.step_reads is not None else (
        shared_blocks(tuple(entry.obj.get("host_read_proof") for _,entry in private.values())) if sharing else ())
    for group in groups:
        mark = None
        step_read = group if isinstance(group, StepRead) else None
        if step_read is not None:
            group = step_read.plan
        ids = tuple(p.rid for p in group.owners)
        if any(rid in handled for rid in ids):
            continue
        range_choice = plan.history_range
        partial_range = range_choice is not None and step_read is range_choice.step
        if partial_range and any(rid not in private for rid in ids):
            continue
        selected = [private[rid] for rid in ids]
        entries = [entry for _,entry in selected]
        if partial_range:
            if not history_range_usable(range_choice, layer.layer_id, entries, private):
                continue
        elif step_read is not None:
            require(all(e.obj.get("host_read_proof") is proof
                        for e, proof in zip(entries, group.owners, strict=True)),
                    "live owner replaced its cached Host proof")
        elif not all(
                group.begin == e.obj["shape"].head//PAGE and group.end == e.obj["shape"].endpoint//PAGE
                and e.obj["layers"] == entries[0].obj["layers"] for e in entries):
            continue
        pages = group.end-group.begin
        if 2*pages > address.numel():
            continue
        lead_row, lead = selected[0]
        start = group.begin - lead.obj["shape"].head // PAGE
        if not partial_range:
            require(start == lead.native_prefix_pages and all(
                entry.native_prefix_pages == lead.native_prefix_pages for entry in entries),
                    "shared Host plan disagrees with readers' native coverage")
        profile = None
        if _HISTORY_DISPATCH_PROFILE:
            from dispatch_gate import startup_profile
            profile = startup_profile(_HISTORY_DISPATCH_PROFILE, __file__, backend, stock, q.device)
        if profile is not None:
            from dispatch_gate import allow_group
            if not allow_group(profile, backend, plan, step_read, group, entries, stock,
                               page_size=PAGE, block_pages=BLOCK_PAGES, kv_heads=HEADS, q_heads=q.size(1)):
                continue
        if step_read is not None:
            from joint_runtime import host_range, host_result
            import resident
            action, mark = host_range(plan, group, step_read, resident.write)
            if action == "rolling":
                host_result(plan, resident.write, mark, "rolling", "independent_expansion", group)
                continue
        with ExitStack() as scope:
            for entry in entries:
                scope.enter_context(entry.obj["arena_owner"].scratch(compute))
            pipeline = ArenaPipe(lead.obj,compute,reads,skip=start,count=pages if partial_range else None)
            table = address.flatten()[:2*pages].view(2,pages)
            live = {rid:row for rid,(row,_) in private.items()}

            def attend_partial_rows(count, work):
                k, v = (bank.view(-1,HEADS,WIDTH) for bank in work)
                for row, entry in selected:
                    temp, norm = query_scratch(entry.obj["arena_owner"],1)
                    part, part_lse = temp[1], norm[1]
                    acc, log_norm = accum[row:row+1], lse[row:row+1]
                    partial_attention(row,k,v,part,part_lse,plan.block_offsets[count],
                                      plan.local_slots[:count*PAGE],rolling_bases)
                    if _TP8_NUMERICS:
                        from osdi_tp8_live import verify_shared
                        verify_shared(layer, group, selected, row, q[row:row+1], k, v, part, part_lse, md.num_kv_splits,
                                      forward_iter, len(plan.rows) - len(private))
                    merge_state_triton(acc,log_norm,part,part_lse,output=acc,output_lse=log_norm)

            with consume_shared_decode(group,live,enabled=True,pipeline=pipeline,address_table=table,
                        packed_scratch=None,attend=None,grouped_head_tile=None,
                        local_slots=None,offsets=None,splits=None,
                        step_read=step_read, layer_id=layer.layer_id,
                        attend_rows=attend_partial_rows) as consumer:
                if consumer is not None:
                    if partial_range:
                        accumulate_private(selected, range_choice.tails, 0)
                    consumer(lead.obj["layers"].index(layer.layer_id),q,accum,lse)
                    if partial_range:
                        accumulate_private(selected, range_choice.tails, 1)
                    handled.update(ids)
                    if partial_range and layer.layer_id == group.layers[0]:
                        steps = lead.obj.get("strict_multi_steps", {}).get("decode", 0)
                        if steps in (0, 1, 6, 15, 30, 63, 127, 255):
                            import resident
                            resident.write("partial_shared_host_range", owners=ids, begin=group.begin, end=group.end,
                                saved_pages=range_choice.saved_pages, saved_expansions=range_choice.saved_expansions,
                                query_blocks=range_choice.query_blocks, step=steps)
        if mark is not None:
            if consumer is None:
                host_result(plan, resident.write, mark, "rolling", "shared_consumer_declined", group)
            else:
                host_result(plan, resident.write, mark, "shared_range", "committed", group)

    for rid,(row,entry) in private.items():
        if rid not in handled:
            owner = entry.obj["arena_owner"]
            with owner.scratch(compute):
                temp,temp_lse = query_scratch(owner,1)
                independent(row,entry,accum[row:row+1],lse[row:row+1],temp[1],temp_lse[1])
    out.copy_(accum)
    record(plan, private, layer, native_bases, rolling_bases)
    return (len(handled),len(private)-len(handled))


def extend(backend,layer,plan,q,k,v,out,kcache,vcache,compute,reads):
    from sglang.kernels.ops.attention.merge_state import merge_state_triton
    from rolling_private import triton_extend
    for entry in plan.rows:
        sl = slice(entry.low,entry.high)
        count = entry.high-entry.low
        if entry.obj is None:
            triton_extend(backend,layer,q[sl],k[sl],v[sl],out[sl],kcache,vcache,
                          entry.queries,entry.offsets,entry.indices,(count,))
        else:
            owner = entry.obj["arena_owner"]
            with owner.scratch(compute):
                partial,lse = query_scratch(owner,count)
                triton_extend(backend,layer,q[sl],k[sl],v[sl],partial[0],kcache,vcache,entry.queries,
                              entry.offsets,entry.indices,(count,),lse_extend=lse[0])
                pipe = ArenaPipe(entry.obj,compute,reads)
                with pipe.blocks(entry.obj["layers"].index(layer.layer_id)) as blocks:
                    for pages, work in blocks:
                        left,right = (bank.view(-1,HEADS,WIDTH) for bank in work)
                        triton_extend(backend,layer,q[sl],k[:0],v[:0],partial[1],left,right,
                                      entry.queries,plan.block_offsets[pages],plan.local_slots[:0],(count,),
                                      lse_extend=lse[1],skip_extend=True,identity_kv_indices=True)
                        merge_state_triton(partial[0],lse[0],partial[1],lse[1],output=partial[0],output_lse=lse[0])
                out[sl].copy_(partial[0])


def forward(phase,backend,q,k,v,layer,batch,save,options,write_loc):
    import resident
    from importlib import import_module
    key = "_osdi_rolling_triton_" + phase
    plan = getattr(batch,key,None)
    if plan is None:
        plan = bind(backend,batch,resident.ACTIVE,phase) or False
        if plan and phase == "decode":
            _osdi_prime_native_decode_splits(backend, batch, plan)
        setattr(batch,key,plan)
    if plan is False:
        return None
    require(k is not None and v is not None and save and all(value is None for value in options)
            and not layer.is_cross_attention and layer.attn_type.value == "decoder"
            and layer.sliding_window_size in (None,-1) and layer.logit_cap == 0
            and layer.scaling == WIDTH**-.5 and layer.xai_temperature_len <= 0 and layer.k_scale is None
            and layer.v_scale is None and not backend.use_mla and backend.dcp_size == 1
            and not backend.enable_deterministic and backend.page_size == PAGE
            and not backend.use_sliding_window_kv_pool and not backend.kv_index_translator.is_translating
            and q.dtype == k.dtype == v.dtype == torch.bfloat16 and not torch.cuda.is_current_stream_capturing(),
            "unsupported strict multi-owner Triton layer")
    require((layer.tp_q_head_num,layer.tp_k_head_num,layer.tp_v_head_num,layer.qk_head_dim,layer.v_head_dim)
            == (QUERY_HEADS,HEADS,HEADS,WIDTH,WIDTH),"strict multi-owner head layout drift")
    owners = tuple(r for r in plan.rows if r.obj is not None)
    require(all(resident.ACTIVE.get(r.slot) is r.obj for r in owners), "strict owner changed during forward")
    arena = owners[0].obj["arena_owner"].batch
    require(all(r.obj["arena_owner"].batch is arena for r in owners),"multiple strict arenas in one forward")
    real = plan.rows[-1].high
    require(len(q) == len(k) == len(v) == real and batch.out_cache_loc.numel() == real,
            "strict multi-owner forward requires the unpadded live batch")
    from full_tp import SIZE, verify_attention
    verify_attention(SIZE, kv_heads=layer.tp_k_head_num, query_heads=layer.tp_q_head_num,
                     width=layer.qk_head_dim, layers=len(next(iter(owners)).obj["layers"]))
    q,k,v = q.contiguous().view(real,QUERY_HEADS,WIDTH),k.view(real,HEADS,WIDTH),v.view(real,HEADS,WIDTH)
    existing = getattr(batch,"_attn_output",None) if phase=="extend" else None
    output = torch.empty_like(q) if existing is None else existing.view_as(q)
    md = backend.forward_metadata
    require(md.swa_out_cache_loc is None and md.out_cache_loc_full_physical is None,
            "strict append requires native nontranslated FULL slot")
    backend._set_kv_buffer(batch,layer,write_loc(batch.out_cache_loc,None),k,v)
    kcache,vcache = backend.token_to_kv_pool.get_kv_buffer(layer.layer_id)
    require(kcache.shape==vcache.shape and kcache.shape[-2:]==(HEADS,WIDTH) and kcache.dtype==vcache.dtype==q.dtype,
            "invalid strict native K/V backing")
    compute = torch.cuda.current_stream(q.device)
    reads = [0, 0, 0, 0]
    if phase == "decode":
        stock = import_module("sglang.kernels.ops.attention.decode_attention")
        reducers = import_module("multi_epilogue")
        for entry in owners:
            owner = entry.obj["arena_owner"]
            owner.decode_ready = True
            owner.try_retire_prefill()
        if len(owners) == 1 and environ.get("OSDI_PACKED_FRAME_RETENTION") == "1":
            from packed_retention import maybe_fill
            maybe_fill(owners[0], layer, len(plan.rows), resident)
        retained = tuple(entry for entry in owners if entry.reuse is not None)
        for entry in retained:
            require(entry.obj.get("native_reuse") is entry.reuse, "native lease replaced after decode bind")
            entry.reuse.assert_reader(entry.obj)
        leases = tuple({id(entry.reuse): entry.reuse for entry in retained}.values())
        for lease in leases:
            lease.wait(compute)
        try:
            with layer_workspace(arena,q,backend.max_kv_splits) as work:
                shared,separate = decode(
                    backend,layer,plan,q,output,kcache,vcache,stock,reducers.reduce_with_lse,work,compute,reads,batch.forward_iter)
        finally:
            for lease in leases:
                lease.use(compute)
        if _SMOKE_PEER_NUMERICS:
            from osdi_tp8_live import verify_native_peers
            verify_native_peers(backend, layer, batch, plan, q, kcache, vcache, output)
        resident.COUNTS["decode"] += 1
        resident.COUNTS["mixed_decode"] += len(plan.rows)>1
        resident.COUNTS["materialized_decode"] += 1
        resident.COUNTS["multi_shared_rows"] = resident.COUNTS.get("multi_shared_rows",0) + shared
        resident.COUNTS["multi_private_rows"] = resident.COUNTS.get("multi_private_rows",0) + len(owners)
    else:
        extend(backend,layer,plan,q,k,v,output,kcache,vcache,compute,reads)
        resident.COUNTS["triton_prefill"] += 1
        resident.COUNTS["mixed_triton_prefill"] += len(plan.rows)>1
        shared,separate = 0,len(owners)
    for entry in owners:
        use = entry.obj["last_use"]
        fence = use.get(compute.cuda_stream)
        if fence is None:
            fence = use[compute.cuda_stream] = torch.cuda.Event()
        fence.record(compute)
    lead = owners[0].obj
    if layer.layer_id == lead["layers"][0]:
        progress = lead.setdefault("strict_multi_steps", {})
        step = progress[phase] = progress.get(phase, 0) + 1
        _history_plan_id = None
        if phase == "decode":
            from progress_runtime import cohort_executed
            _history_plan_id = cohort_executed(plan, reads, step, batch.history_plan_attempts or (), resident.write)
        retained_by_reader = {entry.obj["id"]: entry.retained_pages for entry in owners if entry.reuse is not None}
        previous = progress.get("native_reuse_readers", {})
        changed = phase == "decode" and previous != retained_by_reader
        if changed:
            progress["native_reuse_readers"] = retained_by_reader
        joint_witness = getattr(plan, "_osdi_joint_witness", ())
        if _history_plan_id or joint_witness or changed or step in (1, 2, 8, 16, 31) or (shared and len(plan.rows) > len(owners) and environ.get('OSDI_TP8_SHARED_NUMERICS') == '1'):
            resident.write("missing_suffix_strict_multi_forward", phase=phase, step=step,
                           forward_iter=batch.forward_iter,
                           history_plan_id=_history_plan_id,
                           history_plan_nonce=id(plan) if _history_plan_id else None,
                           history_plan_step_lead=lead["id"] if _history_plan_id else None,
                           joint_history_batch_nonce=id(plan) if joint_witness else None,
                           joint_history_decision_ids=joint_witness,
                           joint_history_step_lead=lead["id"] if joint_witness else None,
                           batch_rows=len(plan.rows), private_rids=[r.obj["id"] for r in owners],
                           ordinary_rows=len(plan.rows)-len(owners), shared_rows=shared,
                           independent_private_rows=separate,
                           host_expanded_pages=reads[0], host_expansion_launches=reads[1],
                           packed_cache_gpu_source_pages=reads[2],
                           native_direct_pages=reads[3],
                           packed_cache_host_source_pages=reads[0]-reads[2],
                           native_reuse_pages_by_rid=retained_by_reader,
                           native_reuse_unique_pages=sum({id(entry.reuse): entry.retained_pages
                                                         for entry in owners if entry.reuse is not None}.values()),
                           native_csr_dtype=str(md.kv_indices.dtype), use_pdl=backend.use_pdl,
                           shared_expansion_bytes=arena.expansion.lease.size,
                           ordinary_frame_reserve_bytes=arena.ordinary_reserve)
    return output.view(real,QUERY_HEADS*WIDTH)


def _osdi_prime_native_decode_splits(backend, batch, plan):
    from missing_decode_graph import REPLAY_MISSING

    frame = REPLAY_MISSING.get()
    if (frame is None or frame.batch is not batch or frame.triton is not backend
            or len(frame.owners) != 1 or len(plan.rows) <= 1
            or backend.static_kv_splits or backend.enable_deterministic):
        return
    ordinary = tuple(i for i, row in enumerate(plan.rows) if row.obj is None)
    if len(ordinary) != len(plan.rows) - 1:
        return
    runner = frame.native_split_runner
    real = len(ordinary)
    if runner.disable_padding:
        bucket = real if real in runner.capture_bs else None
    else:
        bucket = runner._pad_to_bucket(real, runner.capture_bs)
    if bucket is None or not real <= bucket <= frame.graph_bs:
        return
    lengths = batch.seq_lens_cpu.tolist()
    padded = [lengths[i] for i in ordinary] + [int(runner.seq_len_fill_value)] * (bucket - real)
    stock_splits = backend.forward_metadata.num_kv_splits
    staged = stock_splits.new_empty((bucket,))
    native_lengths = torch.tensor(padded, device=stock_splits.device, dtype=batch.seq_lens.dtype)
    rows = torch.tensor(ordinary, device=stock_splits.device, dtype=torch.int64)
    backend.get_num_kv_splits(staged, native_lengths)
    # The split replay has live views of stock graph buffers. Leave them
    # untouched, including the private owner's original split count.
    selected = stock_splits[:len(plan.rows)].clone()
    selected.index_copy_(0, rows, staged[:real])
    # Bind adds live owner witnesses to this exact Plan object.
    object.__setattr__(plan, "native_decode_splits", selected)

def retained_overlap(start, count, native, offset, filled):
    return max(0, min(start + count, offset + filled) - max(start + native, offset))
