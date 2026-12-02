"""One worker-startup DMA step using fixed HICHQ4 dummy pages and existing pools."""
import os
from pathlib import Path
import time
from zlib import crc32

import torch

import resident
from layer_dma_plan import BLOCK, FRAME_BYTES, LAYERS, SYMBOLS, VALUES, debit_bytes, payload_bytes
from layer_dma_runtime import WARM_QUALIFICATION, create_dma, effective_digest, execute_step, ms_since, source_ptrs
from missing_suffix.geometry import HEADS, PAGE, PAGE_SIDE_BYTES, WIDTH, SharedSlabLease
from rev3_int4_cpu import HEADER


WARM_RID = 'startup-dummy-layer-dma'
WARM_PAGES = 2
ORDINARY_RESERVE = 256 * 2**20


def install_live_digest(restore):
    """Certify the actual CRC-prepared ticket on its ordinary CPU preparation thread."""
    prepare = restore.prepare

    def with_digest(frames, context=None, *, bounded=False):
        prepared = prepare(frames, context, bounded=bounded)
        if not context or context.get('rid') != os.environ['MISSING_SUFFIX_TARGET_RID']:
            return prepared
        groups = {}
        for key, (_, rows, _) in frames.items():
            if rows.code == 1:
                value = prepared[key].value
                if prepared[key].representation != 'int4' or value.nbytes != FRAME_BYTES:
                    return prepared
                groups.setdefault(id(rows), []).append(value.reshape(-1))
        banks = tuple(groups.values())
        if len(banks) == 2 and len(banks[0]) == len(banks[1]):
            try:
                prepared.layer_dma_digest = source_ptrs(banks), effective_digest(banks)
            except BaseException:
                prepared.plan.cancel_before_dma()
                prepared.guard.finalize()
                raise
        return prepared

    restore.prepare = with_digest


def dummy_frames(source):
    source.zero_()
    end_symbols = BLOCK + LAYERS * SYMBOLS * BLOCK
    source[..., BLOCK:end_symbols].fill_(0x11)
    source[..., end_symbols:].view(torch.float32).fill_(1)
    payload = memoryview(source[0, 0, BLOCK:].numpy())
    elements = LAYERS * VALUES
    header = HEADER.pack(b'HICHQ4\0\0', 1, 256, 1, 0, 2*elements, elements,
                         payload.nbytes, crc32(payload))
    for bank in source:
        for frame in bank:
            memoryview(frame[:HEADER.size].numpy())[:] = header
    return tuple(tuple(bank) for bank in source)


def memory(device):
    free, total = torch.cuda.mem_get_info(device)
    return dict(device_used=total-free, reserved=torch.cuda.memory_reserved(device),
                allocated=torch.cuda.memory_allocated(device),
                max_reserved=torch.cuda.max_memory_reserved(device),
                max_allocated=torch.cuda.max_memory_allocated(device))


def warm_scheduler(scheduler, *, use_live_pointer_loan=False):
    restore = scheduler.tree_cache.cache_controller.l2_transfer_engine.rev9_restore
    backup = restore._rev15_shared
    device = backup.gpu_slab.device
    from full_tp import SIZE, trace_fields
    marker_name = 'dma-startup-complete'
    if SIZE > 1:
        marker_name += '-rank' + str(trace_fields()['tp_rank'])
    marker = Path(resident.ROOT / marker_name)
    if marker.exists():
        raise RuntimeError('startup prewarm marker already exists')
    started = time.perf_counter_ns()
    started_wall = time.time_ns()
    native_free = scheduler.token_to_kv_pool_allocator.available_size()
    host_before, gg_before = backup.pool.snapshot(), backup.gpu_temp.snapshot()
    mem_before = memory(device)
    src_bytes = 2 * WARM_PAGES * FRAME_BYTES
    pointer_bytes = 4 * WARM_PAGES * 8
    work_bytes = 2 * WARM_PAGES * PAGE_SIDE_BYTES
    host = backup.pool.try_reserve_many((src_bytes if use_live_pointer_loan else src_bytes+pointer_bytes,))
    if host is None:
        raise RuntimeError('no existing pinned Host scratch for startup prewarm')
    host, = host
    primary = SharedSlabLease.try_acquire(backup, work_bytes, ORDINARY_RESERVE)
    if primary is None:
        backup.pool.release(host)
        raise RuntimeError('no existing ordinary GG scratch for startup prewarm')
    dma = None
    done = torch.cuda.Event(enable_timing=True)
    issued = torch.cuda.Event(enable_timing=True)
    try:
        begin_source = time.perf_counter_ns()
        scratch = backup.slab.narrow(0, host.offset, host.requested)
        source = scratch[:src_bytes].view(2, WARM_PAGES, FRAME_BYTES)
        pointers = None if use_live_pointer_loan else scratch[src_bytes:].view(torch.int64)
        banks = dummy_frames(source)
        source_ms = ms_since(begin_source)
        dma = create_dma(WARM_RID, banks, primary, ORDINARY_RESERVE, profile_first=True,
                         pointer_scratch=pointers)
        if dma is None:
            raise RuntimeError('fixed registered startup source cannot use direct DMA')
        work = primary.view(0, work_bytes).view(torch.bfloat16).view(2, WARM_PAGES, PAGE, HEADS, WIDTH)
        compute = torch.cuda.current_stream(device)
        issued.record(compute)
        with execute_step({'layer_dma': dma}):
            for layer in range(LAYERS):
                dma.expand(layer, work)
        done.record(compute)
        done.synchronize()
        dma.finish_copy()
        if ((work[0, 0, 0, 0, 0].item(), work[0, 0, 0, 0, 1].item()) != (16, 0)
                or dma.steps != 1 or dma.copy_layers != LAYERS
                or use_live_pointer_loan != (dma.pointer_lease is not None)):
            raise RuntimeError('startup dummy inverse produced incorrect output or incomplete work')
        in_use = memory(device)
        copy_timing = dma.timing.result()
    except BaseException as exc:
        # Fail the worker without recycling any Host or GPU range an unknown CUDA op can use.
        if dma is not None:
            dma.quarantine(exc)
        primary.quarantine(exc)
        backup.pool.quarantine(host, exc)
        raise
    dma.release()
    primary.release()
    backup.pool.release(host)
    mem_after = memory(device)
    host_after, gg_after = backup.pool.snapshot(), backup.gpu_temp.snapshot()
    for before, after in ((host_before, host_after), (gg_before, gg_after)):
        if any(before[k] != after[k] for k in ('used_bytes', 'active_leases', 'quarantined_leases')):
            raise RuntimeError('startup prewarm did not return the same physical leases')
    if native_free != scheduler.token_to_kv_pool_allocator.available_size():
        raise RuntimeError('startup prewarm changed FULL capacity')
    if WARM_QUALIFICATION:
        install_live_digest(restore)
    pointer_loan = dma.pointer_lease
    pointer_charged = pointer_loan.size if pointer_loan else 0
    host_total = host.size + pointer_charged
    resident.write('missing_suffix_dma_startup_prewarmer', rid=WARM_RID,
                   pages_per_bank=WARM_PAGES, copies=dma.copy_layers, host_src_bytes=src_bytes,
                   host_pointer_bytes=pointer_bytes, host_loan_bytes=host_total, gg_work_bytes=work_bytes,
                   live_pointer_loan=use_live_pointer_loan,
                   host_pointer_lease_id=pointer_loan.lease_id if pointer_loan else None,
                   host_pointer_charged_bytes=pointer_charged, host_pointer_returned_bytes=pointer_charged,
                   gg_staging_bytes=debit_bytes(WARM_PAGES), ordinary_gg_reserve=ORDINARY_RESERVE,
                   physical_before=mem_before, physical_live=in_use, physical_after=mem_after,
                   returned_host_bytes=host_total, returned_gg_bytes=work_bytes+debit_bytes(WARM_PAGES),
                   warm_source='fixed HICHQ4 dummy', payload_bytes=LAYERS*payload_bytes(WARM_PAGES),
                   native_pages_added=0, prep_cpu_ms=source_ms, started_wall_ns=started_wall,
                   elapsed_host_ms=ms_since(started),
                   elapsed_cuda_ms=issued.elapsed_time(done), **copy_timing)
    marker.touch(exist_ok=False)
