"""Version evidence for detached GG frames already verified by a guarded restore."""

from dataclasses import dataclass
from weakref import ref

from sealed_backing import AcknowledgedRead


@dataclass(frozen=True)
class PublishedSlot:
    number: int
    frame_crc32: int
    payload_crc32: int


@dataclass(frozen=True)
class PublishedBacking:
    identity: tuple
    capture: int
    generation: int
    component: str
    slot: PublishedSlot


@dataclass(eq=False, frozen=True)
class PublishedRead(AcknowledgedRead):
    plan_ref: ref
    observer: object
    registration: tuple
    source_id: int

    def live(self):
        plan = self.plan_ref()
        backing = self.backing
        # As with the ordinary acknowledged proof, the caller's native pin
        # keeps the physical slot fixed through use. Revocation only drops
        # the exact registration and can never revive this capability.
        return (plan is not None and plan.started and not plan.done
                and plan._osdi_published_hq_reads.get(backing.identity) is self
                and self.observer.by_frame.get(backing.identity) is self.registration
                and backing.identity not in self.registry._current
                and self.registry._generation.get(backing.identity) == backing.generation)


def bind_verified(observer, plan, source, registration, payload_crc):
    """Project one already-validated Observer.bind match under its existing locks."""
    commit, member = registration
    info = source.request
    component = member['component']
    bank = 'full' if component in ('k', 'v') else 'mamba'
    if (component not in ('k', 'v', 'temporal') or source.lease is not None
            or source.representation != 'int4' or (info.code != 1 and bank == 'full')
            or not info.code or source.key in observer.registry._current
            or info.key != source.key or id(info.pool) != observer.pool_ids[bank]
            or source.key[0] != id(info.pool) or info.sealed.data_ptr() != source.key[1]
            or info.sealed.nbytes != source.value.nbytes or payload_crc is None):
        return None
    slot = PublishedSlot(member['host_slot'], member['published_crc32'], payload_crc)
    backing = PublishedBacking(source.key, commit['commit_sequence'], member['generation'], component, slot)
    return PublishedRead(observer.registry, backing, ref(plan), observer, registration, id(source))


def published_read(plan, registry, pool, slot, source, component):
    """Borrow an identity from this exact plan. The native ticket keeps ownership."""
    claim = getattr(plan, '_osdi_published_hq_reads', {}).get(source.key)
    if (claim is None or claim.source_id != id(source) or claim.registry is not registry
            or source.request.pool is not pool or claim.backing.slot.number != slot
            or claim.backing.component != component or not claim.live()):
        return None
    return claim
