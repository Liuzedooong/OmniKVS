"""Bounded, independently reclaimable offset leases for a caller-owned Host slab.

This module allocates no memory for the slab and never assumes a DMA has
finished. A caller must quarantine a lease with uncertain device/CPU access,
and may only resolve it after independently proving quiescence.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
import threading
import uuid


@dataclass(frozen=True)
class Lease:
    pool_id: str
    lease_id: int
    generation: int
    offset: int
    requested: int
    size: int


@dataclass(frozen=True)
class LeaseRef:
    pool_id: str
    lease_id: int
    generation: int
    ref_id: int


@dataclass
class _Entry:
    lease: Lease
    refs: set = None
    quarantined: bool = False
    reason: str | None = None


class HostLeasePool:
    def __init__(self, capacity_bytes, alignment=4096):
        if type(capacity_bytes) is not int or type(alignment) is not int or alignment <= 0 or capacity_bytes <= 0 or capacity_bytes % alignment:
            raise ValueError('capacity must be positive and alignment-divisible')
        self.capacity = capacity_bytes
        self.alignment = alignment
        self.pool_id = uuid.uuid4().hex
        self._lock = threading.RLock()
        self._free = [(0, capacity_bytes)]  # sorted, disjoint half-open intervals
        self._entries = {}
        self._next_id = 1
        self._next_ref = 1
        self._generation = 0
        self._return_epoch = 0
        self._used = 0
        self._peak = 0
        self._poison = None
        self._rejected = 0

    def _entry(self, lease):
        if not isinstance(lease, (Lease,LeaseRef)) or lease.pool_id != self.pool_id:
            raise ValueError('foreign or invalid lease')
        entry = self._entries.get(lease.lease_id)
        if entry is None or entry.lease.generation != lease.generation:
            raise ValueError('stale or invalid lease')
        if isinstance(lease,Lease) and entry.lease != lease:
            raise ValueError('invalid lease metadata')
        if isinstance(lease,LeaseRef) and lease.ref_id not in entry.refs:
            raise ValueError('stale or released lease reference')
        return entry

    def try_reserve_many(self, sizes):
        sizes = tuple(sizes)
        if not sizes or any(type(s) is not int or s <= 0 for s in sizes):
            raise ValueError('sizes must be nonempty positive integers')
        aligned = [((s + self.alignment - 1) // self.alignment) * self.alignment for s in sizes]
        with self._lock:
            if self._poison is not None:
                raise RuntimeError('lease pool poisoned') from self._poison
            free = list(self._free)
            placements = [None] * len(sizes)
            # Best fit, larger requests first, reduces avoidable fragmentation;
            # failure is conservative and never commits a partial reservation.
            for i in sorted(range(len(sizes)), key=lambda x: (-aligned[x], x)):
                candidates = [(end-start, j) for j, (start,end) in enumerate(free) if end-start >= aligned[i]]
                if not candidates:
                    self._rejected += 1
                    return None
                _, j = min(candidates)
                start, end = free[j]
                placements[i] = start
                if start + aligned[i] == end:
                    free.pop(j)
                else:
                    free[j] = (start + aligned[i], end)
            self._free = free
            leases = []
            for i, requested in enumerate(sizes):
                self._generation += 1
                lease = Lease(self.pool_id, self._next_id, self._generation, placements[i], requested, aligned[i])
                self._next_id += 1
                self._entries[lease.lease_id] = _Entry(lease, {0})
                leases.append(lease)
            self._used += sum(aligned)
            self._peak = max(self._peak, self._used)
            self._check()
            return tuple(leases)

    def retain(self, lease):
        with self._lock:
            entry = self._entry(lease)
            if entry.quarantined or not entry.refs:
                raise RuntimeError('cannot retain quarantined or released lease')
            ref_id=self._next_ref;self._next_ref+=1
            entry.refs.add(ref_id)
            return LeaseRef(self.pool_id,entry.lease.lease_id,entry.lease.generation,ref_id)

    def _free_entry(self, entry):
        lease = entry.lease
        del self._entries[lease.lease_id]
        self._used -= lease.size
        self._return_range(lease.offset,lease.offset+lease.size)

    def _return_range(self,start,end):
        self._free.append((start,end))
        self._free.sort()
        merged = []
        for start, end in self._free:
            if merged and start < merged[-1][1]:
                raise RuntimeError('overlapping free intervals')
            if merged and start == merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
            else:
                merged.append((start, end))
        self._free = merged
        self._return_epoch += 1
        self._check()

    def shrink(self,lease,requested):
        """Return an exclusive lease's now-idle trailing range."""
        if not isinstance(lease,Lease) or type(requested) is not int or not 0<requested<=lease.requested:
            raise ValueError('invalid exclusive lease shrink')
        retained = -(-requested//self.alignment)*self.alignment
        with self._lock:
            entry = self._entry(lease)
            if entry.refs!={0} or entry.quarantined or self._poison is not None:
                raise ValueError('lease is shared, quarantined or poisoned')
            updated = replace(lease,requested=requested,size=retained)
            entry.lease = updated
            if retained<lease.size:
                self._used -= lease.size-retained
                self._return_range(lease.offset+retained,lease.offset+lease.size)
            return updated

    def release(self, lease):
        with self._lock:
            entry = self._entry(lease)
            ref_id=lease.ref_id if isinstance(lease,LeaseRef) else 0
            if ref_id not in entry.refs:
                raise ValueError('lease reference already released')
            entry.refs.remove(ref_id)
            if not entry.refs and not entry.quarantined:
                self._free_entry(entry)
                return True
            return False

    def quarantine(self, lease, error):
        with self._lock:
            entry = self._entry(lease)
            if entry.quarantined:
                return False
            entry.quarantined = True
            entry.reason = repr(error)
            return True

    def resolve_quarantine(self, lease, *, safe_to_reuse=False):
        """Caller asserts all potential readers, writers, and DMA are quiescent."""
        if safe_to_reuse is not True:
            raise ValueError('explicit proof of quiescence required')
        with self._lock:
            entry = self._entry(lease)
            if not entry.quarantined or entry.refs:
                raise RuntimeError('quarantine requires zero remaining references')
            self._free_entry(entry)

    def poison(self, error):
        if not isinstance(error, BaseException):
            error = RuntimeError(str(error))
        with self._lock:
            if self._poison is None:
                self._poison = error

    def _check(self):
        if self._used != sum(e.lease.size for e in self._entries.values()):
            raise RuntimeError('lease used-byte accounting mismatch')
        if self._used + sum(end-start for start,end in self._free) != self.capacity:
            raise RuntimeError('lease free-byte accounting mismatch')

    def snapshot(self, persistent_leases=()):
        with self._lock:
            self._check()
            persistent=tuple(persistent_leases)
            if len(set(persistent)) != len(persistent):raise ValueError('duplicate persistent lease')
            pinned=[]
            for lease in persistent:
                if not isinstance(lease,Lease):raise ValueError('persistent entries must be owner leases')
                entry=self._entry(lease)
                if entry.quarantined or 0 not in entry.refs:raise RuntimeError('persistent owner missing or quarantined')
                pinned.append(entry)
            persistent_bytes=sum(e.lease.size for e in pinned)
            return {'pool_id': self.pool_id, 'capacity_bytes': self.capacity,
                    'alignment': self.alignment, 'used_bytes': self._used,
                    'free_bytes': self.capacity-self._used, 'peak_used_bytes': self._peak,
                    'active_leases': len(self._entries),
                    'persistent_lease_ids': [e.lease.lease_id for e in pinned],
                    'persistent_bytes': persistent_bytes,
                    'transient_active_leases': len(self._entries)-len(pinned),
                    'transient_reserved_bytes': self._used-persistent_bytes,
                    'active_references': sum(len(e.refs) for e in self._entries.values()),
                    'quarantined_leases': sum(e.quarantined for e in self._entries.values()),
                    'quarantined_bytes': sum(e.lease.size for e in self._entries.values() if e.quarantined),
                    'largest_free_block': max((end-start for start,end in self._free), default=0),
                    'free_blocks': len(self._free), 'reservation_rejections': self._rejected,
                    'poisoned': self._poison is not None}
