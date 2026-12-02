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
        self.ready.synchronize()
        for event in self.uses.values():
            event.synchronize()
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


def update(scheduler, batch, active, emit, pages):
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
                      (ids, pages, scheduler.chunked_req is not None)) is None:
        return
    if not candidates or scheduler.chunked_req is not None:
        return
    allocator = scheduler.token_to_kv_pool_allocator
    if allocator.page_size != PAGE:
        raise RuntimeError("partial native reuse requires the original page allocator")
    reserve = _reserve(scheduler, requests)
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
            fit = full_tp.unanimous("native_view_free_budget", (*scope, obj["id"]),
                                    free_before >= reserve + pages * PAGE)
            if not fit:
                if not obj.get("native_reuse_capacity_logged"):
                    emit("partial_native_capacity_declined", rid=obj["id"], pages=pages,
                         free_tokens=free_before, reserve_tokens=reserve)
                    obj["native_reuse_capacity_logged"] = True
                continue
            from joint_runtime import materialized, result, view_build
            allow, mark = view_build(scheduler, batch, active, obj, key, pages, reserve, emit, _signature)
            if not full_tp.unanimous("native_view_plan", (*scope, obj["id"]), allow):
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
            try:
                if slots.ndim != 1 or slots.dtype != torch.int64 or slots.numel() != pages * PAGE:
                    raise RuntimeError("invalid real native slots")
                for offset, layer in enumerate(obj["layers"]):
                    expand(addresses, offset, pool.get_kv_buffer(layer), slots)
                ready = torch.cuda.Event()
                ready.record(stream)
            except Exception as exc:
                failure = exc
            if not full_tp.unanimous("native_view_staged", (*scope, obj["id"]), failure is None):
                stream.synchronize()
                allocator.free(slots)
                if failure is not None:
                    raise failure
                raise RuntimeError("other rank could not build the native view")
            lease_id = getattr(scheduler, "_partial_native_lease_id", 0) + 1
            scheduler._partial_native_lease_id = lease_id
            leases[key] = NativeLease(allocator, slots, pages, ready, key, emit, lease_id, obj["id"])
            emit("partial_native_allocated", rid=obj["id"], lease_id=lease_id, pages=pages,
                 free_before_tokens=free_before, free_after_tokens=allocator.available_size(), reserve_tokens=reserve)
        leases[key].attach(obj)
        if mark is not None:
            materialized(obj, leases[key], emit, mark, "build")


def reclaim_for_capacity(active, req, available, needed, reason):
    # All entries in the current qualification refer to one charged allocation.
    lease = next((obj["native_reuse"] for obj in active.values() if obj.get("native_reuse")), None)
    import full_tp
    candidate = None
    if lease is not None and lease.allocator.free_group is None:
        projected = available + lease.pages * PAGE
        if (available < needed <= projected if reason == "full_promotion" else available <= needed < projected):
            candidate = full_tp.lease_key(lease)
    if full_tp.common("native_view_reclaim", (full_tp.request(req), reason), candidate) is None:
        return False
    free_before = lease.allocator.available_size()
    lease.reclaim(reason, req.rid, needed, available)
    if lease.allocator.available_size() - free_before != lease.pages * PAGE:
        raise RuntimeError("native reuse reclaimed without returning its physical pages")
    return True
