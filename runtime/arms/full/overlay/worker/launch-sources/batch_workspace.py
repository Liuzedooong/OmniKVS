"""One real GG double-buffer shared by independently charged rolling owners."""

from contextlib import contextmanager
from threading import get_ident


from missing_suffix.geometry import PAGE, HEADS, WIDTH
SLOTS, BLOCK_PAGES = 2, 32
SLOT_BYTES = 2 * BLOCK_PAGES * PAGE * HEADS * WIDTH * 2
WORKSPACE_BYTES = SLOTS * SLOT_BYTES
ALIGNMENT = 4096
MAX_OWNERS = 4


def _key(stream):
    return getattr(stream, "cuda_stream", id(stream))


class BatchWorkspace:
    """Own the two offsets. All Python calls use one scheduler launch thread.

    Private and stage views apply only within their stream scopes. A block starts
    with an expansion on the nominated producer stream. Every attention reader
    obtains its view for its actual stream before enqueue.
    """

    def __init__(self, backup, ordinary_reserve, *, event_factory=None, lease_class=None, layout=None):
        if lease_class is None:
            from missing_suffix.geometry import SharedSlabLease as lease_class
        if layout is None:
            from rolling_private import slab_layout as layout
        if event_factory is None:
            from torch.cuda import Event as event_factory
        if (type(ordinary_reserve) is not int or not 0 < ordinary_reserve < backup.gpu_temp.capacity
                or backup.gpu_temp.alignment != ALIGNMENT):
            raise ValueError("invalid ordinary GG reserve")
        self.backup, self.ordinary_reserve = backup, ordinary_reserve
        self._layout, self._lease_class, self._event_factory = layout, lease_class, event_factory
        self._thread = get_ident()
        self.owners = {}
        self.expansion = None
        self._slots = [None] * SLOTS
        self._slot_tail = [()] * SLOTS
        self.quarantined = []
        self.failed = False

    def _check(self):
        if get_ident() != self._thread:
            raise RuntimeError("workspace must be accessed on its launch thread")
        if self.failed:
            raise RuntimeError("GG workspace has quarantined leases")

    def _record(self, stream):
        event = self._event_factory()
        event.record(stream)
        return event

    def _sync(self, events):
        try:
            for event in events:
                event.synchronize()
                if not event.query():
                    raise RuntimeError("GG reader did not quiesce after wait")
        except BaseException as error:
            self._quarantine(error)
            raise

    def _ready(self, events):
        try:
            return all(event.query() for event in events)
        except BaseException as error:
            self._quarantine(error)
            raise

    def _quarantine(self, error):
        self.failed = True
        allocations = [self.expansion]
        for owner in self.owners.values():
            allocations.append(owner.private)
            if owner.stage is not owner.private:
                allocations.append(owner.stage)
            packed = getattr(owner, "_packed_frames", None)
            if packed is not None:
                allocations.append(packed.lease)
        for lease in allocations:
            if lease is not None and not lease.closed:
                lease.quarantine(error)
                self.quarantined.append(lease.lease)

    def try_attach(self, rid, shape, *, state_bytes=0):
        self._check()
        if rid in self.owners:
            raise ValueError("duplicate rolling owner")
        if len(self.owners) >= MAX_OWNERS:
            return None
        if type(state_bytes) is not int or state_bytes < 0:
            raise ValueError("invalid per-owner state requirement")
        layout = self._layout(shape, 0, self.ordinary_reserve, self.backup.gpu_temp.capacity)
        if (layout.block_pages > BLOCK_PAGES or layout.slots > SLOTS
                or layout.pointer != layout.workspace or layout.state != layout.prefix):
            raise ValueError("strict rolling private offsets changed")
        sizes = {}
        if self.expansion is None:
            # Put the long-lived block first. Allocating the large Q>1 private
            # tail first can strand it behind the double-buffer after shrink.
            sizes["expansion"] = WORKSPACE_BYTES
        sizes["private"] = layout.size - layout.workspace
        if state_bytes:
            sizes["stage"] = state_bytes
        for owner in self.owners.values():
            packed = getattr(owner, "_packed_frames", None)
            if packed is not None:
                packed.close("other_p_owner")
        grants = {}
        # The real helper checks the largest remaining ordinary frame under
        # these same reentrant locks. No partial owner is published.
        with self.backup._gpu_cv, self.backup.gpu_temp._lock:
            try:
                for label, size in sizes.items():
                    lease = self._lease_class.try_acquire(self.backup, size, self.ordinary_reserve)
                    if lease is None:
                        if label == "stage" and state_bytes <= layout.output_bytes:
                            # The same owner's first attention pass starts after state restore.
                            # Leave the persistent pointer table and prefix indices untouched.
                            continue
                        return None
                    grants[label] = lease
                owner = OwnerWorkspace(self, rid, shape, layout, grants["private"], grants.get("stage"))
                if state_bytes and "stage" not in grants:
                    owner.borrow_output_for_stage(state_bytes)
                if "expansion" in grants:
                    self.expansion = grants["expansion"]
                self.owners[rid] = owner
                return owner
            finally:
                if rid not in self.owners:
                    for lease in reversed(tuple(grants.values())):
                        lease.release()

    @contextmanager
    def block(self, owner, slot, producer, pages):
        self._check()
        if (self.owners.get(owner.rid) is not owner or self.expansion is None
                or not 0 <= slot < SLOTS or not 0 < pages <= BLOCK_PAGES
                or self._slots[slot] is not None or owner.stage is not None):
            raise ValueError("unavailable rolling expansion slot")
        try:
            for event in (*self._slot_tail[slot], *owner._scratch_tails.values()):
                producer.wait_event(event)
        except BaseException as error:
            self._quarantine(error)
            raise
        block = BlockUse(self, owner, slot, producer, pages)
        self._slots[slot] = block
        try:
            yield block
        finally:
            block._close()

    def snapshot(self):
        return self.backup.gpu_temp.snapshot()


class OwnerWorkspace:
    def __init__(self, batch, rid, shape, layout, private, stage):
        self.batch, self.rid, self.shape, self.layout = batch, rid, shape, layout
        self.private, self.stage = private, stage
        self._stage_ready = None
        self._tails = {}
        self._scratch_tails = {}
        self._scratch_busy = False
        self._stage_busy = False

    def _check(self):
        self.batch._check()
        if self.batch.owners.get(self.rid) is not self:
            raise RuntimeError("rolling owner has released its workspace")

    def borrow_output_for_stage(self, length):
        offset = self.layout.outputs - self.layout.workspace
        if (self.stage is not None or not 0 < length <= self.layout.output_bytes
                or offset < 0 or offset + length > self.private.lease.requested):
            raise ValueError("invalid temporary use of a private output region")
        self.stage = self.private
        self._borrowed_state = (offset, length)

    @contextmanager
    def state_stage(self, stream):
        self._check()
        if self.stage is None or self._stage_ready is not None or self._stage_busy:
            raise ValueError("owner has no unused state allocation")
        self._stage_busy = True
        try:
            if self.stage is self.private:
                offset, length = self._borrowed_state
                print("OSDI_STATE_IN_PRIVATE_OUTPUT", self.rid, offset, length, flush=True)
                yield self.stage.view(offset, length)
            else:
                yield self.stage.view(0, self.stage.lease.requested)
        finally:
            try:
                self._stage_ready = self.batch._record(stream)
            except BaseException as error:
                self.batch._quarantine(error)
                raise
            finally:
                self._stage_busy = False

    def release_stage(self, *, wait=False):
        self._check()
        if self.stage is None:
            return True
        if self._stage_busy or self._stage_ready is None:
            raise RuntimeError("stage allocation has no completion fence")
        if not wait and not self.batch._ready((self._stage_ready,)):
            return False
        self.batch._sync((self._stage_ready,))
        if self.stage is not self.private:
            self.stage.release()
        self.stage = None
        return True

    @contextmanager
    def scratch(self, stream):
        self._check()
        if self.stage is self.private:
            raise RuntimeError("state recovery still owns private output")
        if self._scratch_busy:
            raise RuntimeError("private scratch cannot be borrowed twice")
        self._scratch_busy = True
        try:
            try:
                for key, event in self._tails.items():
                    if key != _key(stream):
                        stream.wait_event(event)
                if self._stage_ready is not None:
                    stream.wait_event(self._stage_ready)
            except BaseException as error:
                self.batch._quarantine(error)
                raise
            for name, (offset, length) in self.layout_ranges().items():
                if length <= 0 or offset < 0:
                    raise RuntimeError("invalid private scratch layout")
            yield self
        finally:
            try:
                if not self.batch.failed:
                    event = self.batch._record(stream)
                    self._tails[_key(stream)] = self._scratch_tails[_key(stream)] = event
            except BaseException as error:
                self.batch._quarantine(error)
                raise
            finally:
                self._scratch_busy = False

    def layout_ranges(self):
        obj = self.layout
        return {
            "addresses": (obj.pointer - obj.workspace, 2 * self.shape.missing_pages * 8),
            "prefix": (obj.prefix - obj.workspace, self.shape.endpoint * 8),
            "outputs": (obj.outputs - obj.workspace, obj.output_bytes),
            "lse": (obj.lse - obj.workspace, obj.lse_bytes),
        }

    def view(self, name):
        self._check()
        if not self._scratch_busy:
            raise RuntimeError("private scratch view is outside stream scope")
        return self.private.view(*self.layout_ranges()[name])

    def try_retire_prefill(self):
        """Return Q>1 accumulator space once all old owner transfers/reads finish."""
        self._check()
        if self.shape.query_bound == 1:
            return True
        if self.stage is not None or self._scratch_busy or any(
                block is not None and block.owner is self for block in self.batch._slots):
            return False
        if not self.batch._ready(self._tails.values()):
            return False
        self.batch._sync(tuple(self._tails.values()))
        shape = type(self.shape)(self.shape.head, self.shape.missing, 1)
        layout = self.batch._layout(shape, 0, self.batch.ordinary_reserve, self.batch.backup.gpu_temp.capacity)
        # Prefix and address positions survive the shrink. Old output views die
        # at their stream scope; the next borrow picks the new LSE offset.
        if (layout.pointer, layout.prefix) != (self.layout.pointer, self.layout.prefix):
            raise RuntimeError("strict owner prefix would move on shrink")
        backup = self.batch.backup
        with backup._gpu_cv:
            self.private.lease = backup.gpu_temp.shrink(self.private.lease, layout.size - layout.workspace)
            backup._gpu_cv.notify_all()
        self.shape, self.layout = shape, layout
        return True

    def close(self):
        """Close normally or cancel. Stop new launches before calling this."""
        self._check()
        if self._scratch_busy or self._stage_busy:
            raise RuntimeError("cannot close an owner inside its private or stage stream scope")
        if any(block is not None and block.owner is self for block in self.batch._slots):
            raise RuntimeError("close the owner's expansion scopes before release")
        events = tuple(self._tails.values())
        if self._stage_ready is not None:
            events += (self._stage_ready,)
        last = len(self.batch.owners) == 1
        if last:
            events += tuple(event for slot in self.batch._slot_tail for event in slot)
        self.batch._sync(events)
        packed = getattr(self, "_packed_frames", None)
        if packed is not None:
            packed.close("owner_workspace_close")
        if self.stage is not None:
            if self.stage is not self.private:
                self.stage.release()
            self.stage = None
        self.private.release()
        del self.batch.owners[self.rid]
        if last:
            self.batch.expansion.release()
            self.batch.expansion = None
            self.batch._slot_tail = [()] * SLOTS


class BlockUse:
    def __init__(self, batch, owner, slot, producer, pages):
        self.batch, self.owner, self.slot, self.producer, self.pages = batch, owner, slot, producer, pages
        self._ready = None
        self._consumers = {}
        self._closed = False

    def _view(self):
        self.batch._check()
        if self._closed:
            raise RuntimeError("expansion scope closed")
        # Retain full bank stride even when the final block has fewer pages.
        return self.batch.expansion.view(self.slot * SLOT_BYTES, SLOT_BYTES)

    def expansion_view(self):
        if self._ready is not None:
            raise RuntimeError("expansion already published")
        return self._view()

    def publish(self):
        if self._ready is not None or self._closed:
            raise RuntimeError("expansion already published or closed")
        try:
            self._ready = self.batch._record(self.producer)
        except BaseException as error:
            self.batch._quarantine(error)
            raise

    def consume(self, stream):
        if self._ready is None:
            raise RuntimeError("expansion has no producer fence")
        data = self._view()
        try:
            stream.wait_event(self._ready)
        except BaseException as error:
            self.batch._quarantine(error)
            raise
        self._consumers[_key(stream)] = stream
        return data

    def bf16(self, view):
        """Shape the real byte view like rolling_private.BlockPipeline.work."""
        import torch
        return view.view(torch.bfloat16).view(2, BLOCK_PAGES, PAGE, HEADS, WIDTH)[:, :self.pages]

    def _close(self):
        self._closed = True
        if self.batch.failed:
            return
        try:
            # Even a failed expansion callback may have enqueued a write.
            tails = {_key(self.producer): self.batch._record(self.producer)}
            for key, stream in self._consumers.items():
                tails[key] = self.batch._record(stream)
        except BaseException as error:
            self.batch._quarantine(error)
            raise
        self.owner._tails.update(tails)
        self.batch._slot_tail[self.slot] = tuple(tails.values())
        self.batch._slots[self.slot] = None
