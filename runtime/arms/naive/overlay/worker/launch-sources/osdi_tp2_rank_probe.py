"""Record per-shard allocator and HBM observations without any collectives."""
import json
import os
from pathlib import Path
import time


def record(scheduler, phase):
    if os.environ.get('OSDI_TP_STORAGE_SIZE') == '8':
        from osdi_tp8_live import record as record_tp8
        return record_tp8(scheduler, phase)
    import torch

    from sglang.srt.runtime_context import get_parallel

    parallel=get_parallel()
    rank=int(parallel.tp_rank)
    pool = scheduler.token_to_kv_pool_allocator.get_kvcache()
    dense = pool.full_kv_pool
    device = torch.cuda.current_device()
    free, total = torch.cuda.mem_get_info(device)

    def geometry(buffers):
        return [dict(shape=list(t.shape), dtype=str(t.dtype), bytes=t.numel()*t.element_size()) for t in buffers]

    info = dict(rank=rank, tp_size=int(parallel.tp_size), pid=os.getpid(), cuda_index=device,
                native_slots=int(scheduler.max_total_num_tokens),
                recurrent_slots=int(scheduler.req_to_token_pool.mamba_pool.size),
                k=geometry(dense.k_buffer), v=geometry(dense.v_buffer), phase=phase,
                free_bytes=free, total_bytes=total,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                monotonic_ns=time.monotonic_ns())
    import sys
    info["allocator_backend"] = torch.cuda.memory.get_allocator_backend()
    info["custom_native_modules"] = sorted(
        {"native_callback_dedup", "native_budget", "persistent_budget", "naive_rank_callback"} & sys.modules.keys()
    )
    directory = Path(os.environ["OSDI_TP2_RUN"])
    target = directory / f"rank-{rank}-{phase}.json"
    tmp = target.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(info, sort_keys=True))
    tmp.replace(target)
