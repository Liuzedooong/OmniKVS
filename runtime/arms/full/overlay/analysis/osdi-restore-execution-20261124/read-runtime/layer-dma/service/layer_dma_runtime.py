"""Optional request-private, decode-graph-only double buffering of sealed Host pages."""
from contextlib import contextmanager
import os
import time

import torch

import resident
from missing_suffix.geometry import HEADS, LAYERS, PAGE, WIDTH, SharedSlabLease
from missing_suffix.mapped import inverse
from layer_dma_plan import (BLOCK, STAGE_BLOCKS, VALUES, Frame, debit_bytes, encoded_payload_digest,
                            layer_ranges, payload_bytes, slot_bytes, storage_ranges,
                            scale_shift, source_payload_bytes)


ENABLE = os.environ.get('OSDI_LAYER_DMA', '0') == '1'
AUDIT_FRAMES = os.environ.get('OSDI_LAYER_DMA_AUDIT_FRAMES', '0') == '1'
WARM_QUALIFICATION = os.environ.get('OSDI_LAYER_DMA_WARM', '0') == '1'


def ms_since(started):
    return (time.perf_counter_ns()-started)/1e6


def source_ptrs(banks):
    return tuple(tuple(frame.data_ptr() for frame in bank) for bank in banks)


def effective_digest(banks):
    started = time.perf_counter_ns()
    buffers = tuple(tuple(memoryview(frame.view(torch.uint8).numpy()) for frame in bank) for bank in banks)
    return dict(sha256=encoded_payload_digest(buffers), digest_scope='hichq4-kv-symbols-and-scales',
                source_digest_bytes=source_payload_bytes(len(banks[0])),
                source_digest_host_ms=ms_since(started))


def handle(rid, banks, primary, normal, prepared):
    if AUDIT_FRAMES:
        if WARM_QUALIFICATION:
            source = getattr(prepared, 'layer_dma_digest', None)
            if source is None or source[0] != source_ptrs(banks):
                raise RuntimeError('effective digest was not bound to the actual ticket and K/V order')
            result = source[1]
        else:
            result = effective_digest(banks)
        resident.write('missing_suffix_dma_sealed_headers', rid=rid,
                       logical_pages=len(banks[0]), digest_on_prepare_worker=WARM_QUALIFICATION, **result)
    if not ENABLE:
        return None
    return create_dma(rid, banks, primary, normal, profile_first=WARM_QUALIFICATION)


def create_dma(rid, banks, primary, normal, *, profile_first=False, pointer_scratch=None):
    from sgl_kernel.kvcacheio import transfer_embedding_ranges_direct

    frames, storage = [], {}
    for bank in banks:
        rows = []
        for tensor in bank:
            raw = tensor.untyped_storage()
            base = raw.data_ptr()
            rows.append(Frame(base, raw.nbytes(), tensor.data_ptr() - base))
            storage[base] = raw
        frames.append(tuple(rows))
    try:
        groups = storage_ranges(tuple(frames))
        sources = {key: torch.empty(0, dtype=torch.uint8).set_(
                   storage[key], 0, (storage[key].nbytes() // BLOCK, BLOCK), (BLOCK, 1))
                   for key in groups}
        if not all(view.is_pinned() for view in sources.values()):
            raise ValueError('underlying storage is not page-locked')
    except (RuntimeError, ValueError) as error:
        resident.write('missing_suffix_dma_mapped_fallback', rid=rid, reason='source_storage',
                       detail=str(error))
        return None
    copies = tuple((view, tuple(layer_ranges(groups[key], idx) for idx in range(LAYERS)))
                   for key, view in sources.items())
    return LayerDMA(rid, primary, normal, len(banks[0]), copies, transfer_embedding_ranges_direct,
                    profile_first=profile_first, pointer_scratch=pointer_scratch)


@contextmanager
def execute_step(owner):
    dma = owner.get('layer_dma')
    if dma is None or not dma.begin():
        yield
        return
    try:
        yield
        if dma.next_layer != LAYERS:
            raise RuntimeError('decode graph did not consume all staged layers')
        dma.steps += 1
    except BaseException as error:
        dma.failed = error
        raise
    finally:
        dma.active = False


class LayerDMA:
    def __init__(self, rid, primary, normal, pages, copies, transfer, *, profile_first=False,
                 pointer_scratch=None):
        self.rid = rid
        self.primary = primary
        self.normal = normal
        self.pages = pages
        self.copies = copies
        self.transfer = transfer
        self.lease = None
        self.attempted = False
        self.active = False
        self.failed = None
        self.steps = 0
        self.copy_layers = 0
        self.tail_recorded = False
        self.pointer_ready = None
        self.profile_first = profile_first
        self.pointer_scratch = pointer_scratch
        self.pointer_lease = None
        self.timing = None

    def allocate(self):
        self.attempted = True
        backup = self.primary.backup
        returned = backup.gpu_temp._return_epoch
        lease = SharedSlabLease.try_acquire(backup, debit_bytes(self.pages), self.normal)
        if lease is None:
            self.phase_gg_declined_at = returned
            resident.write('missing_suffix_dma_mapped_fallback', rid=self.rid, reason='shared_slab',
                           primary_lease_id=self.primary.lease.lease_id, logical_pages=self.pages,
                           staging_bytes=debit_bytes(self.pages), ordinary_frame_bytes=self.normal,
                           slab=backup.gpu_temp.snapshot())
            return
        self.lease = lease
        pointer_bytes = 4 * self.pages * 8
        pointer_scratch = self.pointer_scratch
        if pointer_scratch is None:
            pointer_reservation = backup.pool.try_reserve_many((pointer_bytes,))
            if pointer_reservation is None:
                lease.release()
                self.lease = None
                resident.write('missing_suffix_dma_mapped_fallback', rid=self.rid, reason='host_pointer_slab',
                               primary_lease_id=self.primary.lease.lease_id, logical_pages=self.pages,
                               host_pointer_bytes=pointer_bytes, host=backup.pool.snapshot())
                return
            self.pointer_lease, = pointer_reservation
            pointer_scratch = backup.slab.narrow(0, self.pointer_lease.offset, pointer_bytes).view(torch.int64)
        device = backup.gpu_slab.device
        size = slot_bytes(self.pages)
        self.stream = torch.cuda.Stream(device=device)
        self.tail = torch.cuda.Event()
        self.ready = [torch.cuda.Event(), torch.cuda.Event()]
        self.used = [torch.cuda.Event(), torch.cuda.Event()]
        self.was_read = [False, False]
        self.slots = tuple(lease.view(i * size, size).view(-1, BLOCK) for i in (0, 1))
        self.addresses = lease.view(2 * size, pointer_bytes).view(torch.int64).view(2, 2, self.pages)
        stride = STAGE_BLOCKS * BLOCK
        addresses = [[stage.data_ptr() + i * stride for i in range(2 * self.pages)] for stage in self.slots]
        self.pointer_host = pointer_scratch.view(2, 2*self.pages)
        self.pointer_host.copy_(torch.tensor(addresses, dtype=torch.int64))
        self.pointer_host = self.pointer_host.view(2, 2, self.pages)
        self.addresses.copy_(self.pointer_host, non_blocking=True)
        self.pointer_ready = torch.cuda.Event()
        self.pointer_ready.record(torch.cuda.current_stream(device))
        if self.profile_first:
            self.timing = FirstLayerTiming()
        resident.write('missing_suffix_dma_leased', rid=self.rid, lease_id=lease.lease.lease_id,
                       primary_lease_id=self.primary.lease.lease_id, staging_bytes=lease.lease.size,
                       copy_payload_per_layer=payload_bytes(self.pages), logical_pages=self.pages,
                       k_v_banks=2, layers_per_step=LAYERS, source_storages=len(self.copies),
                       host_pointer_bytes=pointer_bytes,
                       host_pointer_lease_id=self.pointer_lease.lease_id if self.pointer_lease else None,
                       host_pointer_charged_bytes=self.pointer_lease.size if self.pointer_lease else 0,
                       native_pages_added=0, ordinary_frame_bytes=self.normal,
                       slab=self.primary.backup.gpu_temp.snapshot())

    def begin(self):
        try:
            if not self.attempted:
                started = time.perf_counter_ns()
                self.allocate()
                if self.timing is not None:
                    self.timing.cpu['allocate_ms'] = ms_since(started)
            if self.lease is None:
                return False
            if self.active or self.failed is not None:
                raise RuntimeError('duplicate or poisoned layered DMA replay')
            self.compute = torch.cuda.current_stream(self.addresses.device)
            self.active, self.next_layer = True, 0
            self.submit(0)
            self.submit(1)
            return True
        except BaseException as error:
            self.failed = error
            self.active = False
            raise

    def submit(self, layer):
        slot = layer % 2
        with torch.cuda.stream(self.stream):
            if self.was_read[slot]:
                self.stream.wait_event(self.used[slot])
            timing = self.timing if layer == 0 and self.copy_layers == 0 else None
            try:
                if timing is not None:
                    timing.copy_begin.record(self.stream)
                    started = time.perf_counter_ns()
                for input_, all_layers in self.copies:
                    self.transfer(input_, self.slots[slot], *all_layers[layer])
                if timing is not None:
                    timing.cpu['range_copy_submit_ms'] = ms_since(started)
                    timing.copy_end.record(self.stream)
                self.ready[slot].record(self.stream)
                self.copy_layers += 1
            finally:
                # Protect a source or destination even when the native operation
                # raised after accepting part of the batch.
                self.tail.record(self.stream)
                self.tail_recorded = True

    def expand(self, layer, output):
        if not self.active or layer != self.next_layer or (
                torch.cuda.current_stream(output.device).cuda_stream != self.compute.cuda_stream):
            raise RuntimeError('layered DMA lost its authoritative forward order or stream')
        slot = layer % 2
        timing = self.timing if layer == 0 and self.steps == 0 else None
        if timing is not None:
            timing.wait_begin.record(self.compute)
            started = time.perf_counter_ns()
        self.compute.wait_event(self.ready[slot])
        if timing is not None:
            timing.cpu['wait_enqueue_ms'] = ms_since(started)
            timing.wait_end.record(self.compute)
            started = time.perf_counter_ns()
        for bank, destination in zip(self.addresses[slot], output, strict=True):
            inverse[(VALUES // 256 // 4, self.pages)](
                bank, destination, None, 0, VALUES, VALUES, HEADS * WIDTH, PAGE, 4, False,
                scale_shift(layer), num_warps=4)
        if timing is not None:
            timing.cpu['inverse_submit_ms'] = ms_since(started)
            timing.inverse_end.record(self.compute)
        self.used[slot].record(self.compute)
        self.was_read[slot] = True
        self.next_layer += 1
        if layer + 2 < LAYERS:
            self.submit(layer + 2)

    def finish_copy(self):
        if self.pointer_ready is not None and not self.pointer_ready.query():
            self.pointer_ready.synchronize()
        if self.lease is not None and self.tail_recorded and not self.tail.query():
            self.tail.synchronize()
        if self.failed is not None:
            raise RuntimeError('unsafe layered DMA lifetime') from self.failed

    def quarantine(self, error):
        if self.lease is not None:
            self.lease.quarantine(error)
        if self.pointer_lease is not None:
            self.primary.backup.pool.quarantine(self.pointer_lease,error)
            self.primary.backup.pool.release(self.pointer_lease)

    def release(self):
        if self.lease is None:
            return
        self.lease.release()
        if self.pointer_lease is not None:
            self.primary.backup.pool.release(self.pointer_lease)
        if self.timing is not None:
            resident.write('missing_suffix_dma_first_layer_timing', rid=self.rid, **self.timing.result())
        resident.write('missing_suffix_dma_released', rid=self.rid,
                       lease_id=self.lease.lease.lease_id, primary_lease_id=self.primary.lease.lease_id, steps=self.steps,
                       layers=self.copy_layers, payload_bytes=self.copy_layers * payload_bytes(self.pages),
                       host_pointer_lease_id=self.pointer_lease.lease_id if self.pointer_lease else None,
                       host_pointer_returned_bytes=self.pointer_lease.size if self.pointer_lease else 0,
                       last_copy_seen=True, active_slab=self.primary.backup.gpu_temp.snapshot())


class FirstLayerTiming:
    def __init__(self):
        self.cpu = {}
        self.copy_begin, self.copy_end, self.wait_begin, self.wait_end, self.inverse_end = (
            torch.cuda.Event(enable_timing=True) for _ in range(5))

    def result(self):
        # The authoritative last-use and copy fences have already completed.
        if not self.copy_end.query() or not self.inverse_end.query():
            raise RuntimeError('first layer timing is still in flight')
        return dict(cpu_ms=self.cpu,
                    cuda_ms=dict(range_copy=self.copy_begin.elapsed_time(self.copy_end),
                                 wait=self.wait_begin.elapsed_time(self.wait_end),
                                 inverse=self.wait_end.elapsed_time(self.inverse_end)))

