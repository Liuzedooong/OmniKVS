"""Release the inactive Q>1 GG outputs after the first ordinary decode boundary."""
import os

import torch

import resident
from missing_suffix.geometry import QUERY_HEADS, WIDTH, align


ENABLED = os.environ.get('OSDI_GG_RETIRE_PREFILL_OUTPUT','0') == '1'
OUT_BYTES = 3*QUERY_HEADS*WIDTH*2
LSE_BYTES = 3*QUERY_HEADS*4
ONE_QUERY_BYTES = align(OUT_BYTES)+align(LSE_BYTES)


def remember(obj, lease, out_offset):
    if ENABLED and obj['shape'].query_bound>1:
        obj['prefill_query_workspace'] = lease,out_offset


def remember_dma_shortfall(obj, lease, out_offset):
    """Use the phase change only when it can unblock an otherwise oversized DMA."""
    from layer_dma_plan import debit_bytes

    dma = obj['layer_dma']
    if not ENABLED or dma is None or obj['shape'].query_bound <= 1:
        return
    original = lease.lease.size
    decode = align(out_offset + ONE_QUERY_BYTES)
    common = align(dma.normal) + debit_bytes(dma.pages)
    capacity = lease.backup.gpu_temp.capacity
    if decode + common <= capacity < original + common:
        remember(obj, lease, out_offset)
        obj['decode_dma_retry_on_gg_return'] = True


def retire(owner):
    """True when the old output tail is absent or safe to return to the pool."""
    phase = owner.get('prefill_query_workspace')
    if phase is None:
        return True
    lease, offset = phase
    event = owner.get('prefill_query_fence')
    if event is None:
        if not owner['last_use']:
            raise RuntimeError('Q=1 transition is missing actual prefill use')
        output = lease.view(offset,OUT_BYTES).view(torch.bfloat16).view(3,1,QUERY_HEADS,WIDTH)
        lse = lease.view(offset+align(OUT_BYTES),LSE_BYTES).view(torch.float32).view(3,1,QUERY_HEADS)
        stream = torch.cuda.current_stream(output.device)
        for finished in owner['last_use'].values():
            stream.wait_event(finished)
        event = torch.cuda.Event()
        event.record(stream)
        # Future eager or graphed decode also sees the single-query layout. The
        # tail stays reserved until the dedicated prefill fence has completed.
        owner['partial_out'],owner['merge_lse'] = output,lse
        owner['prefill_query_fence'] = event
    if not event.query():
        return False
    old = lease.lease
    backup = lease.backup
    with backup._gpu_cv:
        lease.lease = backup.gpu_temp.shrink(old,offset+ONE_QUERY_BYTES)
        backup._gpu_cv.notify_all()
    del owner['prefill_query_workspace'],owner['prefill_query_fence']
    resident.write('missing_suffix_prefill_workspace_returned',rid=owner['id'],lease_id=old.lease_id,
                   previous_gg_bytes=old.size,decode_gg_bytes=lease.lease.size,
                   freed_gg_bytes=old.size-lease.lease.size,one_query_bytes=ONE_QUERY_BYTES,
                   slab=backup.gpu_temp.snapshot())
    return True


def ready_for_dma(owner):
    if not retire(owner):
        return {}
    if not owner.get('decode_dma_retry_on_gg_return'):
        return owner
    dma = owner['layer_dma']
    declined_at = getattr(dma, 'phase_gg_declined_at', None)
    if declined_at is None or dma.lease is not None:
        return owner
    pool = dma.primary.backup.gpu_temp
    if pool._return_epoch == declined_at:
        return owner

    from layer_dma_plan import debit_bytes

    staging = debit_bytes(dma.pages)
    normal = align(dma.normal)
    with pool._lock:
        dma.phase_gg_declined_at = pool._return_epoch
        free = [end - start for start, end in pool._free]
        fitting = [index for index, length in enumerate(free) if length >= staging]
        if not fitting:
            return owner
        first = min(fitting, key=free.__getitem__)
        free[first] -= staging
        if max(free) < normal:
            return owner

    del owner['decode_dma_retry_on_gg_return']
    dma.attempted = False
    resident.write('missing_suffix_dma_rearmed', rid=owner['id'], primary_lease_id=dma.primary.lease.lease_id,
                   staging_bytes=staging, ordinary_frame_bytes=normal,
                   return_epoch=dma.phase_gg_declined_at)
    return owner
