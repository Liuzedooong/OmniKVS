"""Correctness-only demand on the real FULL and MAMBA allocators."""
from pathlib import Path
import os

from sglang.srt.mem_cache.base_prefix_cache import EvictParams

DONE = False


def maybe_evict(scheduler, running):
    global DONE
    if DONE or not (Path(os.environ["RESIDENT_RUN"]) / "evict-request").is_file():
        return
    if running is not None and any(not r.finished() for r in running.reqs):
        return
    import resident
    cache = scheduler.tree_cache
    assert not cache.is_chunk_cache()
    allocator = scheduler.token_to_kv_pool_allocator
    if cache.evictable_size() < 4096:
        return
    before = allocator.available_size()
    result = cache.evict(EvictParams(num_tokens=4096, mamba_num=1))
    available = allocator.available_size()
    resident.write("qualification_forced_evict", native_free_before=before,
                   native_free_after=available, returned_full=int(result.num_tokens_evicted),
                   returned_mamba=int(result.mamba_num_evicted))
    assert available - before == int(result.num_tokens_evicted) and result.num_tokens_evicted >= 4096
    DONE = True
    (Path(os.environ["RESIDENT_RUN"]) / "evict-complete").touch()
