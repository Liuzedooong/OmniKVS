"""Read-side version proof for the frozen strict-Triton P stage."""

from dataclasses import dataclass, field
from hashlib import sha256
import re

from sealed_backing import AcknowledgedRead, authorize
from published_history import published_read


STRICT_EXECUTION_SHA = "b69c23b18e54ea8cdf590f8f3a2252c8703e409a3a08a6166620f64b71962dc8"
from osdi_tp8_geometry import profile_geometry
_g = profile_geometry()
PAGE, LAYERS = 256, len(_g.dense_ids)
CODEC = "HICHQ4-v1"
MAX_OWNERS = 4
MAX_PAGES = 1024


def _valid_model_epoch(model_epoch):
    return isinstance(model_epoch, str) and re.fullmatch(r"[0-9a-f]{64}", model_epoch)


def _ptr_signature(tensor):
    return tensor.data_ptr(), tensor.nbytes


@dataclass(frozen=True)
class _Page:
    version: tuple
    addresses: tuple
    leases: tuple
    position: int


@dataclass(eq=False)
class OwnerProof:
    owner: object
    rid: str
    pages: tuple
    pending: set = field(default_factory=set, repr=False)
    closing: bool = False

    def live(self):
        plan = self.owner.prepared.plan
        return (not self.closing and plan.started and not plan.done and
                self.owner.ticket.pin is not None and all(
                    (lease.live() if isinstance(lease, AcknowledgedRead)
                     else lease._dma_started and not lease._released and not lease._quarantined)
                    for page in self.pages for lease in page.leases))

    def receipt(self):
        records = []
        for page in self.pages:
            records.append((page.position, tuple(
                (lease.backing.capture, lease.backing.generation) if isinstance(lease, AcknowledgedRead)
                else (lease.ticket_id, lease.generation) for lease in page.leases)))
        return dict(verified_pages=len(self.pages),
                    post_ack_pages=sum(all(isinstance(lease, AcknowledgedRead) for lease in page.leases)
                                       for page in self.pages),
                    version_digest=sha256(repr(records).encode()).hexdigest(),
                    read_ticket_digest=sha256(str(id(self.owner.ticket)).encode()).hexdigest())

    def before_close(self):
        self.closing = True
        for block in tuple(self.pending):
            block.finish()


def stage_owner(owner, req, proposal, kv, banks, aliases, v9, model_epoch):
    """Call just after strict stage has claimed the ticket and checked mappings.

    The launcher supplies a measured, fixed model/weights/activation namespace.
    This accepts only the stage's actual binding and never obtains a lease.
    Missing provenance leaves the owner's existing private read path available.
    """
    if not _valid_model_epoch(model_epoch):
        return None
    try:
        ticket, prepared = owner.ticket, owner.prepared
        plan = prepared.plan
        tree = owner.tree
        native_cache = tree.tree_core
        restore = owner.restore
        registry = restore._rev15_shared.registry
        shape = proposal.shape
        if (len(ticket.key) != 4 or ticket.key[0] != req.rid or ticket.key[1] != proposal.anchor
                or ticket.key[3] != proposal.attempt or proposal.attempt != req.cache_request_handle
                or proposal.attempt.rid != req.rid
                or ticket.anchor != proposal.anchor or ticket.pin is None
                or ticket.future.result() is not prepared or restore.pending.get(ticket.key) is not None
                or plan.host_guard is not prepared.guard or not plan.started or plan.done
                or plan.context != dict(rid=req.rid, attempt_id=proposal.attempt.attempt_id,
                                        anchor=proposal.anchor)
                or not plan.ready() or set(ticket.key[2]) != prepared.keys()
                or tree.cache_controller.l2_transfer_engine.rev9_restore is not restore
                or not 0 < shape.missing_pages <= MAX_PAGES or shape.head % PAGE
                or shape.missing != shape.missing_pages * PAGE):
            return None
        namespace = (req.extra_key, req.cache_salt, req.lora_id)
        if any(value is not None and type(value) is not str for value in namespace):
            return None
        if (tuple(kv.nodes_to_load) != proposal.host_nodes or len(proposal.host_slots) != shape.missing
                or tuple(kv.host_indices.tolist()) != proposal.host_slots):
            return None
        from missing_suffix.source import device_ancestry
        prefix = device_ancestry(native_cache, proposal.device_node, shape.head)
        if prefix is None:
            return None
        # The shared root has no namespace and stores no data. Authenticate
        # every Host node and, when present, the actual Device ancestor.
        source_nodes = (proposal.device_node, *proposal.host_nodes) if shape.head else proposal.host_nodes
        for node in source_nodes:
            _, _, extra_key, cache_salt, _, _ = native_cache._binding.rev15_conflict_node(node)
            if (extra_key, cache_salt) != namespace[:2]:
                return None
        for node in proposal.host_nodes:
            if list(native_cache.get_prefix_hash_values(node)) != prefix:
                return None
            prefix.extend(native_cache.get_hash_values(node))
        if len(prefix) != shape.endpoint // PAGE or prefix[-1] != proposal.anchor_hash:
            return None
        pool = tree.cache_controller.mem_pool_host.entry_map[kv.name].host_pool
        groups = tuple(v9.rows_for(pool, kv.host_indices))
        slots = [i // PAGE for i in proposal.host_slots[::PAGE]]
        if (len(groups) != 2 or len(banks) != 2 or len(aliases) != 2 or len(slots) != shape.missing_pages
                or any(list(group.slots) != slots or group.page_size != PAGE or group.code != 1
                       for group in groups)
                or any(len(bank) != len(slots) for bank in (*banks, *aliases))):
            return None
        plan_entries = {id(frame) for frame in plan.sources}
        pages = []
        for index, slot in enumerate(slots):
            position = shape.head // PAGE + index
            ancestry = prefix[position]
            if not isinstance(ancestry, (str, bytes, int)) or not ancestry:
                return None
            versions, addresses, leases = [], [], []
            for component, group, tensors, mapped in zip(("k", "v"), groups, banks, aliases, strict=True):
                key = v9.frame_key(group, slot)
                frame = prepared[key]
                info, lease = frame.request, frame.lease
                identity = (id(pool), key)
                if (id(frame) not in plan_entries or frame.key != identity or info.key != identity
                        or info.pool is not pool or frame.representation != "int4" or info.code != group.code
                        or info.raw_bytes != group.raw_bytes or type(mapped[index]) is not int
                        or mapped[index] <= 0):
                    return None
                view = _ptr_signature(tensors[index])
                if (view[0] != key or view != _ptr_signature(frame.value)
                        or view != _ptr_signature(info.sealed)):
                    return None
                if lease is None:
                    lease = authorize(registry, pool, slot, frame, component)
                    if lease is None:
                        lease = published_read(plan, registry, pool, slot, frame, component)
                    if lease is None:
                        break
                    backing = lease.backing
                    version = (identity, backing.capture, backing.generation, info.code, backing.slot, view)
                else:
                    if (lease._registry is not registry or lease.source != "sealed" or lease.key != identity
                            or not lease._dma_started or lease._released or lease._quarantined):
                        return None
                    meta = lease.metadata
                    if (not isinstance(meta, dict) or meta.get("layout") != "layer_major"
                            or meta.get("layers") != LAYERS or meta.get("page_size") != PAGE
                            or view != _ptr_signature(lease.value)):
                        return None
                    version = (identity, lease.ticket_id, lease.generation, info.code, view)
                versions.append(version)
                addresses.append(mapped[index])
                leases.append(lease)
            if len(leases) != 2:
                continue
            version = (id(native_cache), id(registry), model_epoch, namespace,
                       position, ancestry, CODEC, tuple(versions), tuple(addresses))
            pages.append(_Page(version, tuple(addresses), tuple(leases), position))
        return OwnerProof(owner, req.rid, tuple(pages)) if pages else None
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
        return None


@dataclass(eq=False)
class SharedBlock:
    """A contiguous Host range, kept live through all consumers' read fences."""

    begin: int
    end: int
    owners: tuple
    addresses: tuple
    uses: dict = field(default_factory=dict, repr=False)
    state: str = "planned"

    def begin_read(self):
        if self.state != "planned" or not all(proof.live() for proof in self.owners):
            raise RuntimeError("shared Host source no longer live")
        self.state = "reading"
        for proof in self.owners:
            proof.pending.add(self)
            self.uses[proof] = None

    def record_fence(self, proof, event):
        if (self.state != "reading" or proof not in self.uses or self.uses[proof] is not None
                or not callable(getattr(event, "query", None))
                or not callable(getattr(event, "synchronize", None))):
            raise ValueError("each consumer requires one real completion fence")
        self.uses[proof] = event

    def finish(self):
        if self.state == "finished":
            return
        if self.state != "reading" or any(event is None for event in self.uses.values()):
            raise RuntimeError("shared Host block still lacks a consumer fence")
        for event in self.uses.values():
            event.synchronize()
            if not event.query():
                raise RuntimeError("shared Host block consumer still executing")
        self.state = "finished"
        for proof in self.owners:
            proof.pending.remove(self)


def shared_blocks(proofs):
    """Return only overlapping verified pages from distinct staged owners.

    Call on the worker launch thread. The caller brackets the actual reads and
    leaves unproven or private pages on their existing per-owner route.
    """
    proofs = tuple(proof for proof in proofs if proof is not None)
    if (len(proofs) > MAX_OWNERS or len({p.rid for p in proofs}) != len(proofs)
            or len({id(p.owner.ticket) for p in proofs}) != len(proofs)):
        raise ValueError("expected at most four distinct admitted owner tickets")
    pages = {}
    for proof in proofs:
        if proof.live():
            for page in proof.pages:
                pages.setdefault(page.version, []).append((proof, page))
    matches = []
    for items in pages.values():
        if len(items) >= 2:
            owners, sources = zip(*items)
            lease_ids = {id(lease) for page in sources for lease in page.leases}
            if len(lease_ids) == 2*len(owners):
                matches.append((sources[0], owners))
    runs = []
    for page, owners in sorted(matches, key=lambda candidate: candidate[0].position):
        if runs and runs[-1][0] == owners and runs[-1][1][-1].position + 1 == page.position:
            runs[-1][1].append(page)
        else:
            runs.append((owners, [page]))
    return tuple(SharedBlock(pages[0].position, pages[-1].position + 1, owners,
                             tuple(zip(*(page.addresses for page in pages))))
                 for owners, pages in runs)


def patch_strict_stage(source, model_epoch):
    """Generate an isolated stage/close overlay for the exact audited P source."""
    if not _valid_model_epoch(model_epoch):
        raise ValueError("a pinned immutable worker model epoch is required")
    if sha256(source.encode()).hexdigest() != STRICT_EXECUTION_SHA:
        raise ValueError("strict P staging source fingerprint changed")
    anchors = {
        "    def close(self):\n        try:\n":
            "    def close(self):\n        try:\n"
            "            proof = getattr(self, 'host_read_proof', None)\n"
            "            if proof is not None:\n"
            "                proof.before_close()\n",
        "    owner.observation = obj['observation'] = OwnerWindow()\n":
            "    owner.observation = obj['observation'] = OwnerWindow()\n"
            "    from owner_proof import stage_owner\n"
            "    owner.host_read_proof = obj['host_read_proof'] = stage_owner(\n"
            f"        owner, req, proposal, kv, banks, aliases, v9, {model_epoch!r})\n"
            "    if owner.host_read_proof is not None:\n"
            "        resident.write('missing_suffix_host_version_bound', rid=req.rid,\n"
            "                       **owner.host_read_proof.receipt())\n",
    }
    for anchor, replacement in anchors.items():
        if source.count(anchor) != 1:
            raise ValueError("strict P staging anchor changed")
        source = source.replace(anchor, replacement)
    return source
