"""Own one page-aligned native allocation shared by authenticated P readers."""

from dataclasses import dataclass, field
from math import ceil


PAGE = 256
from osdi_tp8_geometry import profile_geometry
_g = profile_geometry()
LAYERS = len(_g.dense_ids)


@dataclass
class NativeLease:
    allocator: object
    slots: object
    pages: int
    ready: object
    key: tuple
    emit: object
    lease_id: int
    sponsor_rid: str
    readers: dict = field(default_factory=dict)
    uses: dict = field(default_factory=dict)
    closed: bool = False
    preserve_order: bool = False
    decode_indices: object = None
    decode_bases: object = None
    decode_bases_wide: object = None
    decode_metadata: object = None

    def attach(self, obj):
        proof = obj["host_read_proof"]
        ticket = proof.owner.ticket
        self.readers[proof.rid] = obj, proof, ticket, ticket.pin, proof.pages, proof.owner.prepared.plan
        obj["native_reuse"] = proof.owner.native_reuse = self
        self.emit("partial_native_attach", rid=proof.rid, lease_id=self.lease_id,
                  pages=self.pages, live_readers=list(self.readers))

    def assert_reader(self, obj, *, check_live=False):
        proof = obj["host_read_proof"]
        entry = self.readers.get(proof.rid)
        if (self.closed or obj["status"] != "compressed" or entry is None or entry[0] is not obj
                or entry[1] is not proof or entry[2] is not proof.owner.ticket
                or entry[3] is not proof.owner.ticket.pin or entry[4] is not proof.pages
                or entry[5] is not proof.owner.prepared.plan or proof.closing
                or (check_live and not proof.live())):
            raise RuntimeError("native reuse lost its live reader binding")

    def wait(self, stream):
        stream.wait_event(self.ready)

    def use(self, stream):
        import torch

        stream_id = stream.device, stream.cuda_stream
        event = self.uses.get(stream_id)
        if event is None:
            event = self.uses[stream_id] = torch.cuda.Event()
        event.record(stream)

    def detach(self, owner):
        rid = owner.host_read_proof.rid
        entry = self.readers.get(rid)
        if entry is None or entry[1].owner is not owner or entry[0].get("native_reuse") is not self:
            raise RuntimeError("native reuse returned by the wrong owner")
        obj, *_ = self.readers.pop(rid)
        del obj["native_reuse"]
        owner.native_reuse = None
        self.emit("partial_native_detach", rid=rid, lease_id=self.lease_id, live_readers=list(self.readers))
        if self.readers:
            return
        try:
            self.ready.synchronize()
            for event in self.uses.values():
                event.synchronize()
        except BaseException as error:
            if self.decode_metadata is not None:
                self.decode_metadata.quarantine(error)
            raise
        if self.decode_metadata is not None:
            self.decode_metadata.release()
            self.decode_indices = self.decode_bases = self.decode_bases_wide = self.decode_metadata = None
        self.allocator.free(self.slots)
        self.closed = True
        self.emit("partial_native_free", lease_id=self.lease_id, pages=self.pages,
                  free_tokens=self.allocator.available_size())

    def reclaim(self, reason, rid, demand_tokens, available_tokens):
        self.emit("partial_native_reclaim", reason=reason, rid=rid, lease_id=self.lease_id,
                  demand_tokens=demand_tokens, available_tokens=available_tokens)
        for obj, proof, *_ in tuple(self.readers.values()):
            obj["native_reuse_reclaimed"] = True
            self.detach(proof.owner)


def _signature(obj, pages):
    proof = obj.get("host_read_proof")
    shape = obj["shape"]
    if (proof is None or not proof.live() or len(obj["layers"]) != LAYERS
            or not 0 < pages < shape.missing_pages or len(proof.pages) != shape.missing_pages
            or proof.pages[0].position * PAGE != shape.head
            or proof.pages[-1].position + 1 != shape.endpoint // PAGE):
        return None
    return tuple(e.version for e in proof.pages[:pages])


def _reserve(scheduler, requests):
    remaining = sum(ceil(max(0, r.sampling_params.max_new_tokens - len(r.output_ids)) / PAGE) * PAGE
                    for r in requests.values() if not r.finished())
    imminent = scheduler.running_batch.new_tokens_required_next_decode()
    return max(remaining, imminent)


def update(scheduler, batch, active, emit, pages, *, minimum_free=0, queue_proof=None):
    import torch
    import full_tp
    from missing_suffix.mapped import expand

    requests = {r.rid: r for r in (*scheduler.running_batch.reqs, *batch.reqs)}
    candidates = [obj for obj in active.values()
                  if obj["id"] in requests and not requests[obj["id"]].finished()
                  and obj.get("native_reuse") is None and not obj.get("native_reuse_reclaimed")]
    scope = full_tp.cohort_scope(batch)
    ids = tuple(obj["id"] for obj in candidates)
    if full_tp.common("native_view_queue", scope,
                      (ids, pages, scheduler.chunked_req is not None, queue_proof)) is None:
        return
    if not candidates or scheduler.chunked_req is not None:
        return
    allocator = scheduler.token_to_kv_pool_allocator
    if allocator.page_size != PAGE:
        raise RuntimeError("partial native reuse requires the original page allocator")
    growth = _reserve(scheduler, requests)
    reserve = max(growth, minimum_free)
    leases = {obj["native_reuse"].key: obj["native_reuse"] for obj in active.values() if obj.get("native_reuse")}
    for obj in candidates:
        mark = None
        key = _signature(obj, pages)
        prior = leases.get(key) if key is not None else None
        operation = None
        if key is not None:
            operation = ("attach", full_tp.lease_key(prior)) if prior is not None else ("build", pages)
        common = full_tp.common("native_view_span", (*scope, obj["id"]), operation)
        if common is None:
            continue
        if key not in leases:
            # The qualification spends one shared allocation at once. Different sources
            # keep their original rolling path and never consume an independent slab.
            if full_tp.wait_branch("native_view_other_lease", (*scope, obj["id"]), bool(leases)):
                continue
            free_before = allocator.available_size()
            def queue_current():
                if queue_proof is None:
                    return not scheduler.waiting_queue
                from elastic_prefix import queued_view_state
                room, witness = queued_view_state(scheduler,batch,obj,allocator.available_size(),growth)
                return witness == queue_proof and pages * PAGE <= room

            fit = full_tp.unanimous("native_view_free_budget", (*scope, obj["id"]),
                                    free_before >= reserve + pages * PAGE and queue_current())
            if not fit:
                if not obj.get("native_reuse_capacity_logged"):
                    emit("partial_native_capacity_declined", rid=obj["id"], pages=pages,
                         free_tokens=free_before, reserve_tokens=reserve)
                    obj["native_reuse_capacity_logged"] = True
                continue
            from joint_runtime import materialized, result, view_build
            allow, mark = view_build(scheduler, batch, active, obj, key, pages, reserve, emit,
                                     _signature, queue_proof=queue_proof)
            ready = allow and queue_current() and _signature(obj, pages) == key
            if not full_tp.unanimous("native_view_plan", (*scope, obj["id"]), ready):
                result(emit, mark, None, "peer_rank_declined")
                continue
            slots = allocator.alloc(pages * PAGE)
            if not full_tp.unanimous("native_view_debit", (*scope, obj["id"]), slots is not None):
                if slots is not None:
                    allocator.free(slots)
                result(emit, mark, None, "allocator_declined")
                continue
            addresses = obj["addresses"][:, :pages]
            stream = torch.cuda.current_stream(slots.device)
            pool = allocator.get_kvcache()
            failure = None
            decode_indices = decode_bases = decode_bases_wide = decode_metadata = None
            try:
                if slots.ndim != 1 or slots.dtype != torch.int64 or slots.numel() != pages * PAGE:
                    raise RuntimeError("invalid real native slots")
                for offset, layer in enumerate(obj["layers"]):
                    expand(addresses, offset, pool.get_kv_buffer(layer), slots)
                if queue_proof is not None and pages >= 32 and allocator.size + PAGE <= 2**31:
                    # Keep original GG allowance, including ordinary frame
                    # headroom. Compact indices and both widths of page
                    # bases share one fenced lease. Wide token slots alias the allocator.
                    arena = obj["arena_owner"].batch
                    indices_bytes, bases_bytes = slots.numel() * 4, pages * 4
                    decode_metadata = arena._lease_class.try_acquire(
                        arena.backup, indices_bytes + 3 * bases_bytes + 7, arena.ordinary_reserve)
                    if decode_metadata is not None:
                        decode_indices = decode_metadata.view(0, indices_bytes).view(torch.int32)
                        decode_bases = decode_metadata.view(indices_bytes, bases_bytes).view(torch.int32)
                        # The paged allocator supplied aligned pages and
                        # increasing token slots within each page.
                        wide_offset = (indices_bytes + bases_bytes + 7) // 8 * 8
                        decode_bases_wide = decode_metadata.view(wide_offset, 2*bases_bytes).view(torch.int64)
                        decode_bases_wide.copy_(slots[::PAGE])
                        decode_indices.copy_(slots)
                        decode_bases.copy_(decode_indices[::PAGE])
                ready = torch.cuda.Event()
                ready.record(stream)
            except Exception as exc:
                failure = exc
            if not full_tp.unanimous("native_view_staged", (*scope, obj["id"]), failure is None):
                try:
                    stream.synchronize()
                except BaseException as error:
                    if decode_metadata is not None:
                        decode_metadata.quarantine(error)
                    raise
                if decode_metadata is not None:
                    decode_metadata.release()
                allocator.free(slots)
                if failure is not None:
                    raise failure
                raise RuntimeError("other rank could not build the native view")
            if queue_proof is not None and pages >= 32 and not full_tp.unanimous(
                    "native_view_direct_metadata", (*scope, obj["id"]), decode_metadata is not None):
                if decode_metadata is not None:
                    decode_metadata.release(ready)
                decode_indices = decode_bases = decode_bases_wide = decode_metadata = None
            lease_id = getattr(scheduler, "_partial_native_lease_id", 0) + 1
            scheduler._partial_native_lease_id = lease_id
            leases[key] = NativeLease(allocator, slots, pages, ready, key, emit, lease_id, obj["id"],
                                      preserve_order=queue_proof is not None, decode_indices=decode_indices,
                                      decode_bases=decode_bases, decode_bases_wide=decode_bases_wide, decode_metadata=decode_metadata)
            emit("partial_native_allocated", rid=obj["id"], lease_id=lease_id, pages=pages,
                 free_before_tokens=free_before, free_after_tokens=allocator.available_size(), reserve_tokens=reserve,
                 waiting_count=len(scheduler.waiting_queue), keeps_host_merge_order=queue_proof is not None,
                 direct_metadata_gg_bytes=decode_metadata.lease.size if decode_metadata is not None else 0)
        leases[key].attach(obj)
        if mark is not None:
            materialized(obj, leases[key], emit, mark, "build")


def recall_boundary(raw, capacity, needed, tokens, reason):
    if reason == "full_promotion":
        crosses = (raw < needed <= raw + tokens
                   or capacity < needed <= capacity + tokens)
        return needed <= capacity + tokens, crosses
    if reason == "native_load_back":
        return needed <= raw + tokens, raw < needed <= raw + tokens
    return needed < capacity + tokens, capacity <= needed < capacity + tokens


def reclaim_for_capacity(active, req, available, needed, reason, *, evictable=0):
    import full_tp

    leases = {id(lease): lease for obj in active.values()
              if (lease := obj.get("native_reuse")) is not None}
    lease = next(iter(leases.values())) if len(leases) == 1 else None
    candidate = (None, False, False)
    if lease is not None and not lease.closed and lease.allocator.free_group is None:
        free_before = lease.allocator.available_size()
        # Adder capacity already includes evictable leaves and native budget
        # offsets. Promotion alone supplies its separate read-only estimate.
        projected_supply = available + evictable
        possible, crosses = recall_boundary(free_before, projected_supply, needed, lease.pages * PAGE, reason)
        candidate = (full_tp.lease_key(lease), possible, crosses)
    votes = full_tp.gather("native_view_reclaim", (full_tp.request(req), reason), candidate)
    key = votes[0][0]
    if (key is None or not all(row[0] == key and row[1] for row in votes)
            or not any(row[2] for row in votes)):
        return False
    raw = lease.allocator.available_size()
    lease.reclaim(reason, req.rid, needed, available)
    actual = lease.allocator.available_size()
    if actual - raw != lease.pages * PAGE:
        raise RuntimeError("native reuse reclaimed without returning its physical pages")
    lease.emit("partial_native_recall_capacity", rid=req.rid, reason=reason, lease_id=lease.lease_id,
               raw_before=raw, raw_after=actual, needed_tokens=needed,
               observed_capacity=available, separate_evictable_tokens=evictable)
    return True
