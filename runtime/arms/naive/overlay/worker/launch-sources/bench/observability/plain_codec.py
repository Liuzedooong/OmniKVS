"""Use HICHQ4 from the archived HQ encoder with the historical native Host pool codec."""

from functools import wraps
from hashlib import sha256
import importlib.metadata
import os

import torch

import rev3_int4_cpu as cpu
import rev4_host_int4_paths as historical
from natural_pressure import hq_service as hq
from rev15_observability import trace


def install():
    if importlib.metadata.version("humming-kernels") != "0.1.12" or cpu.MAGIC != b"HICINT4\0":
        raise RuntimeError("unexpected HICHQ4 entry environment")
    cpu.MAGIC = hq.MAGIC
    encoders = {}

    def encode(source, target):
        key = (source.device.index, source.dtype)
        if key not in encoders:
            with torch.cuda.device(source.device):
                encoder = hq.HummingEncoder(source.dtype)
            encoders[key] = encoder
            trace("plain_hichq4_encoder", dtype=str(source.dtype), cubin_sha256=encoder.cubin_sha256)
        encoders[key].encode(source, target)

    def decode(source, target):
        return hq.decode_range(source, target, target.shape[1], 0, target.shape[1])

    historical.gpu4.encode_batch = encode
    historical.gpu4.decode_batch = decode
    historical.patch_sglang_host_pools()
    install_seed_ack_observer()
    trace("plain_native_hichq4_codec", format=hq.FORMAT, conv="raw_exact",
          policy="stock_init_load_back_and_l2_callbacks", transport="rev4_historical_sync_first_callback")


def install_seed_ack_observer():
    # Observe at most the two frozen initial endpoints. Native ACK and tree
    # mutation run in the original method before reading their published state.
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    targets = set(os.environ["OSDI_PLAIN_SEED_HASHES"].split(","))
    original = UnifiedRadixCache._finish_write_through_ack

    @wraps(original)
    def finish(tree, ack_id):
        pending = tree.ongoing_write_through.get(ack_id)
        nodes = tuple(dict.fromkeys((pending.node_id, *pending.publish_node_ids))) if pending else ()
        result = original(tree, ack_id)
        core = tree.tree_core
        for node in nodes:
            own = core.get_hash_values(node)
            if not own:
                continue
            digest = sha256(str(own[-1]).encode()).hexdigest()
            if digest not in targets:
                continue
            ancestors = core.get_prefix_hash_values(node)
            full, state = core._binding.rev15_pending_host_frames(node)
            trace("plain_native_seed_ack", ack_id=int(ack_id), node=int(node), endpoint_page_digest=digest,
                  depth=(len(ancestors)+len(own))*tree.page_size, host_full=full.numel() if full is not None else 0,
                  host_mamba=state.numel() if state is not None else 0, published=bool(core.is_backuped(node)))
        return result

    UnifiedRadixCache._finish_write_through_ack = finish
