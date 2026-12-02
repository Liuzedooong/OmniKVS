"""Static Full/KV geometry and shared GG slab leases for a missing Host suffix."""
from dataclasses import dataclass
from os import environ
from osdi_tp8_geometry import profile_geometry
_g = profile_geometry()

PAGE = 256
HEADS = _g.kv_heads
WIDTH = _g.width
QUERY_HEADS = _g.q_heads
MAX_PREFILL_QUERY = 4096
LAYERS = len(_g.dense_ids)
_FRAME_VALUES = PAGE * HEADS * WIDTH * LAYERS
FRAME_BYTES = _g.frames()["k"]
PAGE_SIDE_BYTES = PAGE * HEADS * WIDTH * 2
GG_SLAB_BYTES = int(environ["OSDI_TP_STORAGE_GG_SLAB_MIB"]) * 2**20
ALIGN = 4096


def align(n, alignment=ALIGN):
    return -(-n // alignment) * alignment


@dataclass(frozen=True)
class Shape:
    head: int
    missing: int
    tail: int

    def __post_init__(self):
        if self.head < 0 or self.missing <= 0 or self.tail <= 0:
            raise ValueError('missing-span execution requires a valid Device prefix, Host span and new suffix')
        if self.head % PAGE or self.missing % PAGE:
            raise ValueError('Device head and missing Host span must be page aligned')

    @property
    def endpoint(self):
        return self.head + self.missing

    @property
    def missing_pages(self):
        return self.missing // PAGE

    @property
    def workspace_bytes(self):
        return self.missing_pages * PAGE_SIDE_BYTES * 2

    @property
    def query_bound(self):
        return min(self.tail, MAX_PREFILL_QUERY)

    @property
    def partial_output_bytes(self):
        return 3 * self.query_bound * QUERY_HEADS * WIDTH * 2

    @property
    def merge_lse_bytes(self):
        return 3 * self.query_bound * QUERY_HEADS * 4

    def packed_budget(self, native_demand):
        if native_demand < self.missing + self.tail:
            raise ValueError('native budget already discounts missing Host pages')
        return native_demand - self.missing


class SharedSlabLease:
    """An optional suballocation from the same pool as normal GG codec traffic."""
    def __init__(self, backup, lease):
        self.backup = backup
        self.lease = lease
        self.closed = False

    @classmethod
    def try_acquire(cls, backup, bytes_, max_normal_frame_bytes, *, observation=None):
        pool = backup.gpu_temp
        if (backup.config.mode != 'GG' or backup.gpu_slab is None or
                pool.capacity != GG_SLAB_BYTES or backup.gpu_slab.nbytes != pool.capacity):
            raise ValueError('missing-span execution requires the frozen GG slab')
        if bytes_ <= 0 or max_normal_frame_bytes <= 0:
            raise ValueError('invalid GPU slab demand')
        if align(bytes_) + align(max_normal_frame_bytes) > pool.capacity:
            if observation is not None:
                from concurrency_observer import slab_snapshot
                observation.update(slab_snapshot(backup, align(bytes_), align(max_normal_frame_bytes)))
            return None
        # Frozen HostLeasePool uses best fit per range. Simulate this one
        # allocation under its lock so the normal frame fit check does not
        # introduce a synthetic high-water entry.
        with backup._gpu_cv, pool._lock:
            if backup._error is not None:
                raise RuntimeError('shared GG GPU slab failed') from backup._error
            free = [end - start for start, end in pool._free]
            fitting = [i for i, count in enumerate(free) if count >= align(bytes_)]
            if not fitting:
                if observation is not None:
                    from concurrency_observer import slab_fit
                    observation.update(slab_fit(free, align(bytes_), align(max_normal_frame_bytes), pool.capacity))
                return None
            index = min(fitting, key=free.__getitem__)
            free[index] -= align(bytes_)
            if max(free, default=0) < align(max_normal_frame_bytes):
                if observation is not None:
                    from concurrency_observer import slab_fit
                    free[index] += align(bytes_)
                    observation.update(slab_fit(free, align(bytes_), align(max_normal_frame_bytes), pool.capacity))
                return None
            grant = pool.try_reserve_many((bytes_,))
            if grant is None:
                raise RuntimeError('shared GG slab changed under its allocation lock')
            return cls(backup, grant[0])

    def view(self, offset, length):
        if self.closed or not 0 <= offset < offset + length <= self.lease.requested:
            raise ValueError('scratch view exceeds live GG lease')
        return self.backup.gpu_slab.narrow(0, self.lease.offset + offset, length)

    def release(self, event=None):
        if self.closed:
            raise ValueError('GG slab lease already released')
        if event is not None:
            try:
                event.synchronize()
            except BaseException as error:
                self.quarantine(error)
                raise
        self.closed = True
        with self.backup._gpu_cv:
            self.backup.gpu_temp.release(self.lease)
            self.backup._gpu_cv.notify_all()

    def quarantine(self, error):
        if self.closed:
            raise ValueError('GG slab lease already closed')
        self.closed = True
        with self.backup._gpu_cv:
            pool = self.backup.gpu_temp
            pool.quarantine(self.lease, error)
            pool.release(self.lease)
            self.backup._gpu_cv.notify_all()
