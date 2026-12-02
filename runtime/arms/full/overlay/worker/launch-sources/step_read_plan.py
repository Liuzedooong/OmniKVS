"""One ForwardBatch's read ranges and their owner-close fence."""
from dataclasses import dataclass

from owner_proof import shared_blocks


@dataclass(frozen=True)
class OwnerBinding:
    proof: object
    pages: tuple
    ticket: object
    pin: object
    plan: object

    @classmethod
    def capture(cls, proof):
        owner = proof.owner
        return cls(proof, proof.pages, owner.ticket, owner.ticket.pin, owner.prepared.plan)

    def live(self):
        owner = self.proof.owner
        return (self.proof.pages is self.pages and owner.ticket is self.ticket
                and owner.ticket.pin is self.pin and owner.prepared.plan is self.plan and self.proof.live())


@dataclass(frozen=True)
class ReadPlan:
    begin: int
    end: int
    owners: tuple
    addresses: tuple
    rows: tuple
    layers: tuple
    bindings: tuple


class StepRead:
    """Register one immutable plan and keep the latest read fence for the step.

    Binding and dispatch are on the worker's ordered model-forward thread. The
    original per-owner pins remain held by Owner.close. Per layer, recheck
    backing and leases in place without rebuilding the version intersection.
    """

    def __init__(self, plan):
        self.plan = plan
        self._stream = None
        self._fence = None
        self._last_layer = -1
        self._in_layer = False
        self._finished = False

    def validate(self, layer):
        position = self.plan.layers.index(layer)
        if (self._finished or self._in_layer or position <= self._last_layer
                or not all(binding.live() for binding in self.plan.bindings)):
            raise RuntimeError("cached shared Host range is no longer live for this layer")
        return position

    def begin_read(self, stream, layer, reap=None):
        position = self.validate(layer)
        cookie = (stream.device, stream.cuda_stream)
        if self._stream is None:
            self._stream = cookie
            if reap is not None:
                reap(self.plan.owners)
            for proof in self.plan.owners:
                proof.pending.add(self)
        elif cookie != self._stream:
            raise RuntimeError("cached shared Host range crossed compute streams")
        self._last_layer = position
        self._in_layer = True

    def record_fence(self, stream, new_event):
        if not self._in_layer or (stream.device, stream.cuda_stream) != self._stream:
            raise RuntimeError("cached shared Host range lacks its actual compute stream")
        if self._fence is None:
            self._fence = new_event()
        self._fence.record(stream)
        self._in_layer = False

    def completed(self):
        return not self._in_layer and self._fence is not None and self._fence.query()

    def finish(self):
        if self._finished:
            return
        if self._in_layer or self._fence is None:
            raise RuntimeError("cached shared Host range still lacks its latest reader fence")
        self._fence.synchronize()
        if not self.completed():
            raise RuntimeError("cached shared Host range still has an outstanding reader")
        self._finished = True
        for proof in self.plan.owners:
            proof.pending.remove(self)


def bind_step_reads(private, page_size, retained=None):
    """Crop a verified full range only after grouping by actual native lease."""
    retained = retained or {}
    by_lease = {}
    for rid, (_, obj) in private.items():
        proof = obj.get("host_read_proof")
        if proof is not None:
            if proof.rid != rid:
                raise RuntimeError("Host proof was attached to a different live row")
            lease = retained.get(rid)
            by_lease.setdefault(id(lease), []).append(proof)

    reads = []
    blocks = (block for owners in by_lease.values() if len(owners) >= 2 for block in shared_blocks(owners))
    for block in blocks:
        selected = [private[p.rid] for p in block.owners]
        objects = [obj for _, obj in selected]
        layers = tuple(objects[0]["layers"])
        if not all(block.begin == obj["shape"].head // page_size
                   and block.end == obj["shape"].endpoint // page_size
                   and layers == tuple(obj["layers"]) for obj in objects):
            continue
        reuse = retained.get(block.owners[0].rid)
        skip = reuse.pages if reuse is not None else 0
        if not 0 <= skip < block.end - block.begin:
            raise RuntimeError("borrowed native prefix exceeds the verified Host span")
        plan = ReadPlan(block.begin + skip, block.end, block.owners,
                        tuple(bank[skip:] for bank in block.addresses),
                        tuple(row for row, _ in selected), layers,
                        tuple(OwnerBinding.capture(p) for p in block.owners))
        reads.append(StepRead(plan))
    return tuple(reads)
