"""TP2 storage checks at the replicated native cache boundaries."""
from __future__ import annotations

import hashlib
import json
import os


def active(tree=None):
    return os.getenv("OSDI_TP_STORAGE_SIZE") == "2" and (
        tree is None or tree.tp_world_size == 2
    )


def rank(controller=None):
    if not active():
        return {}
    if controller is not None:
        value = getattr(controller, "tp_rank", None)
        if type(value) is int and value in (0, 1):
            return {"tp_rank": value, "tp_size": 2}
    import torch.distributed as dist
    if dist.is_initialized() and dist.get_world_size() == 2:
        return {"tp_rank": dist.get_rank(), "tp_size": 2}
    return {}


def verify_group(tree):
    import torch.distributed as dist

    group = tree.tp_group
    if (
        not active(tree)
        or tree.pp_size != 1
        or tree.buffer_pipeline is not None
        or tree.linker is not None
        or tree.cache_controller.write_policy != "write_through"
        or group is None
        or dist.get_world_size(group) != 2
        or dist.get_backend(group) != "gloo"
    ):
        raise RuntimeError("TP2 storage requires one replicated Gloo scheduler cache group")
    cp_group = tree.attn_cp_group
    if cp_group is not None and dist.get_world_size(cp_group) != 1:
        raise RuntimeError("TP2 storage does not support context parallel cache groups")
    attn = tree.attn_tp_group
    if attn is not None and dist.get_world_size(attn) != 1:
        if dist.get_process_group_ranks(attn) != dist.get_process_group_ranks(group):
            raise RuntimeError("cache and attention groups have different TP ranks")
    if rank(tree.cache_controller) != {"tp_rank": dist.get_rank(group=group), "tp_size": 2}:
        raise RuntimeError("native cache rank differs from scheduler group rank")
    if not callable(getattr(tree.tree_core._binding, "rev15_conflict_node", None)):
        raise RuntimeError("native cache lacks exact logical endpoint identity")
    tree._osdi_tp_storage_group_verified = True
    return group


def endpoint(tree, node):
    # The native ABI validates each ancestor and namespace. Pool slots,
    # pointers, frame generation and format metadata are intentionally local.
    from rev15_lifecycle import _node_path
    return _node_path(tree.tree_core._binding, node)


def request_identity(req):
    if req is None:
        return None
    handle = req.cache_request_handle
    if handle is None or req.rid != handle.rid or type(handle.attempt_id) is not int:
        raise RuntimeError("TP2 load requires the native request attempt")
    return req.rid, handle.attempt_id


def transfer_shape(transfers):
    return sorted(
        (str(transfer.name), "" if transfer.indices_from_pool is None else str(transfer.indices_from_pool),
         -1 if transfer.host_indices is None else len(transfer.host_indices),
         -1 if transfer.device_indices is None else len(transfer.device_indices))
        for group in transfers.values() for transfer in group
    )


def _identity(site, evidence):
    encoded = json.dumps((site, evidence), separators=(",", ":"), allow_nan=False).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big") >> 1


def _votes(tree, site, evidence, value):
    import torch
    import torch.distributed as dist

    group = tree.tp_group if getattr(tree, "_osdi_tp_storage_group_verified", False) else verify_group(tree)
    # Per-collective sequence catches a rank using a different storage phase.
    seq = getattr(tree, "_osdi_tp_storage_sequence", 0)
    tree._osdi_tp_storage_sequence = seq + 1
    key = _identity(site, (seq, evidence))
    payload = torch.tensor([key, -key, value, -value], dtype=torch.int64, device="cpu")
    dist.all_reduce(payload, op=dist.ReduceOp.MIN, group=group)
    least_key, negmax_key, least, negmax = map(int, payload.tolist())
    if key != least_key or key != -negmax_key:
        raise RuntimeError(f"TP2 storage logical identity disagreement at {site} (sequence {seq})")
    return least, -negmax


def uniform(tree, site, evidence, value):
    if not active(tree):
        return value
    least, greatest = _votes(tree, site, evidence, int(value))
    if least != greatest:
        raise RuntimeError(f"TP2 storage cannot commit an asymmetric result at {site}")
    return value


def unanimous(tree, site, evidence, ready):
    if not active(tree):
        return ready
    return _votes(tree, site, evidence, int(ready))[0] == 1


def worst_status(tree, site, evidence, status):
    # 0=ready, 1=retry, 2=discard/bypass across both ranks. Never turn one
    # successful local CRC/verification into an all-rank ready receipt.
    if status not in (0, 1, 2):
        raise RuntimeError("invalid native restore status")
    return _votes(tree, site, evidence, status)[1]


def _ack_identity(tree, queue, count, writing):
    selected = queue[:count]
    if len(selected) != count:
        raise RuntimeError("TP2 native ACK prefix exceeds local queue")
    if writing:
        def owner(ack_id):
            item = tree.ongoing_write_through[ack_id]
            return endpoint(tree, item.node_id), [endpoint(tree, n) for n in item.publish_node_ids]
    else:
        def owner(ack_id):
            return endpoint(tree, tree.ongoing_load_back[ack_id].node_id)
    return [[owner(ack_id) for ack_id in ack.node_ids] for ack in selected]


def _verify_ssd(controller, emit):
    from sglang.srt.mem_cache.hicache_storage import PoolName

    storage = controller.storage_backend
    config = storage.storage_config
    rank_info = rank(controller)
    expected_rank = rank_info.get("tp_rank")
    if (
        expected_rank not in (0, 1)
        or config.tp_size != 2
        or config.tp_rank != expected_rank
        or config.is_mla_model
        or storage.backup_skip
        or storage.backend_selector.mem_type != "FILE"
        or not storage.needs_page_alignment
        or not storage.config_suffix.endswith(f"_{expected_rank}_2")
        or storage._l3_cleaner is None
        or storage._l3_cleaner.tp_rank != expected_rank
        or (storage._l3_cleaner._thread is not None) != (expected_rank == 0)
    ):
        raise RuntimeError("TP2 SSD rank key, O_DIRECT or unique cleaner contract failed")
    context = storage._hybrid_pool_ctx[PoolName.MAMBA]
    marker = "osdi_tp_storage_probe"
    keys = storage._get_key_list_from_meta([marker])
    keys.extend(storage._get_hybrid_component_keys([marker], PoolName.MAMBA, 2))
    if (
        not storage.is_zero_copy
        or not context.is_zero_copy
        or storage._get_hybrid_key_multiplier(PoolName.MAMBA, context.host_pool) != 2
        or len(set(keys)) != 4
        or any(not key.startswith(marker + storage.config_suffix + "_") for key in keys)
    ):
        raise RuntimeError("TP2 SSD requires distinct zero-copy KV, temporal and conv objects")
    emit("osdi_tp_storage_ssd_verified", **rank_info, key_suffix=storage.config_suffix,
         cleaner_owner=expected_rank == 0, persistent_components=["k", "v", "temporal", "conv"],
         component_key_examples=keys)


def install(config, emit):
    if not active():
        return
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import HybridCacheController
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    old_init = HybridCacheController.__init__
    old_sync = UnifiedRadixCache._sync_hicache_ready_counts

    def init(controller, *args, **kwargs):
        old_init(controller, *args, **kwargs)
        if set(str(getattr(name, "value", name)) for name in controller.mem_pool_host.entry_map) != {"kv", "mamba"}:
            raise RuntimeError("TP2 storage requires the native four-component KV/Mamba pool pair")
        if config.host_total_cap_bytes != 32 * 1024**3:
            raise RuntimeError("TP2 per-rank Host budget must be 32 GiB")
        _verify_ssd(controller, emit)
        engine = controller.l2_transfer_engine
        backup = getattr(engine, "rev9_backup", None)
        actual_slab = 0 if backup is None else backup.gpu_temp.capacity
        expected_slab = int(os.environ["OSDI_TP_STORAGE_GG_SLAB_MIB"])
        if actual_slab != expected_slab * 1024**2:
            raise RuntimeError("TP2 GG GPU slab differs from the sealed per-rank budget")
        emit("osdi_tp_storage_capacity", **rank(controller), mode=config.mode,
             host_local_cap_bytes=config.host_total_cap_bytes, ssd_shared_cap_gib=144,
             gg_gpu_slab_cap_mib=expected_slab,
             private_graph_cap_mib=int(os.environ["OSDI_TP_STORAGE_GRAPH_MIB"]),
             native_callback_allocator_cap_mib=int(os.environ["OSDI_TP_STORAGE_NAIVE_SCRATCH_MIB"]),
             restore_credit_mib=int(os.getenv("REV15_RESTORE_GPU_CREDIT_MB", "0")),
             exclusive_restore_wave_mib=128 if config.compressed else 0)

    def sync(tree):
        if not active(tree):
            raise RuntimeError("worker bypassed the sealed TP2 storage group")
        if not getattr(tree, "_osdi_tp_storage_group_verified", False):
            verify_group(tree)
        result = old_sync(tree)
        writes, loads, _, _ = result
        if config.compressed:
            synchronize_early_release(tree, writes, emit)
        if writes or loads:
            cc = tree.cache_controller
            evidence = (_ack_identity(tree, cc.ack_write_queue, writes, True),
                        _ack_identity(tree, cc.ack_load_queue, loads, False))
            uniform(tree, "native_ack_publish", evidence, True)
        return result

    HybridCacheController.__init__ = init
    UnifiedRadixCache._sync_hicache_ready_counts = sync


def rollback_backup(tree, node, device_indices, queue_before, host_indices):
    """Release the successful local half while the native op is unflushed."""
    from rev15_admission import rollback_uncommitted_write

    engine = tree.cache_controller.l2_transfer_engine
    pipeline = getattr(engine, "rev9_backup", None)
    admission = getattr(pipeline, "admission", None)
    if admission is not None:
        with admission._lock:
            intent = admission._active
            if intent is None or node not in intent["bound_nodes"]:
                raise RuntimeError("TP2 rollback lacks the bound native backup reservation")
            claims = {key: claim for key, claim in admission._bound.items()
                      if claim.node_id == node and claim.intent_id == intent["id"]}
            if len(claims) != len(intent["per_node"][node]):
                raise RuntimeError("TP2 rollback cannot account for all frame claims")
            rollback_uncommitted_write(tree, node, device_indices, queue_before, host_indices)
            for key, claim in claims.items():
                del admission._bound[key]
                shape = (key[0], claim.component, claim.staging_bytes)
                intent["available"][shape].append(claim.lease)
            intent["bound_nodes"].remove(node)
    else:
        rollback_uncommitted_write(tree, node, device_indices, queue_before, host_indices)


def preallocate_probe(tree, aux_transfers):
    """Snapshot component destinations owned by PrepareLoadBack before enqueue."""
    entries = tree.cache_controller.mem_pool_host.entry_map
    probes = []
    for transfer in aux_transfers:
        entry = entries[transfer.name]
        if transfer.indices_from_pool is not None or entry.device_indices_from_anchor_fn is not None:
            raise RuntimeError("TP2 cannot rollback derived sidecar device indices")
        probes.append((transfer, entry.device_free_fn or entry.device_pool.free, transfer.device_indices))
    return probes


def rollback_load(tree, node, host_indices, device_indices, queue_before, probes):
    """Undo only native load allocations that this unsubmitted op created."""
    cc = tree.cache_controller
    if len(cc.load_queue) != queue_before + 1:
        raise RuntimeError("TP2 load rollback must own one new unsubmitted queue entry")
    op = cc.load_queue[-1]
    if (
        list(op.node_ids) != [node] or op.host_indices is not host_indices
        or op.device_indices is not device_indices
        or tuple(id(t) for t in op.pool_transfers or ())
        != tuple(id(t) for t, _, _ in probes)
    ):
        raise RuntimeError("TP2 load rollback cannot prove the native operation identity")
    cc.load_queue.pop()
    for transfer, free, before in probes:
        if before is None and transfer.device_indices is not None:
            free(transfer.device_indices)
            transfer.device_indices = None
        elif transfer.device_indices is not before:
            raise RuntimeError("TP2 changed a preallocated destination")
    if host_indices.numel():
        allocator = cc.mem_pool_device_allocator
        getattr(allocator, "full_attn_allocator", allocator).free(device_indices)


def matching_pressure(tree, site, evidence, available, needed):
    """Avoid unequal local eviction plans while allowing equal or no pressure."""
    if not active(tree):
        return True
    least, greatest = _votes(tree, site, evidence, int(available))
    return least >= needed or least == greatest


def early_plan(coordinator, ack):
    from rev15_restore import _pending_snapshot
    import rev9_async_host

    tree = coordinator.tree
    finish = ack.finish_event
    capture = getattr(finish, "capture_future", None)
    if capture is None or not capture.done():
        return None
    details = capture.result()
    seq = details.get("sequence") if isinstance(details, dict) else None
    if type(seq) is not int:
        raise RuntimeError("TP2 capture does not identify its rank-local sequence")
    ids = ack.node_ids
    if all(key in coordinator.early for key in ids):
        return None
    if any(key in coordinator.early for key in ids):
        raise RuntimeError("TP2 early receipt was partially applied")
    registry = coordinator.shared()
    coordinator.sequence_acks.setdefault(seq, set()).update(ids)
    for ack_id in ids:
        if coordinator.ack_sequences.setdefault(ack_id, seq) != seq:
            raise RuntimeError("TP2 capture sequence changed for its ACK")
    if not registry.ticket_raw_ready(seq):
        raise RuntimeError("TP2 capture future completed before RAW_READY")
    keys = registry.ticket_keys(seq)
    entries = [(ack_id, tree.ongoing_write_through[ack_id]) for ack_id in ids]
    if any(item.lock_params is None or item.lock_params.node_id != item.node_id
           for _, item in entries):
        raise RuntimeError("TP2 capture lacks the original native source pin")
    nodes = {node for _, item in entries for node in (*item.publish_node_ids, item.node_id)}
    conflict, _ = coordinator._prior_io_conflicts(keys, nodes)
    if conflict or not coordinator._verify_coverage(entries, details)[0]:
        return None
    known, complete = _pending_snapshot(tree, rev9_async_host)
    if not complete or not keys.issubset(known):
        return None
    return seq, entries


def synchronize_early_release(tree, final_ready, emit):
    # Called on the original replicated scheduler ACK boundary. Both ranks
    # inspect the same FIFO before any Rust publish decision takes effect.
    from contextlib import ExitStack
    from rev13_cg_release import CaptureState

    coordinator = tree._rev15_lifecycle
    backup = tree.cache_controller.l2_transfer_engine.rev9_backup
    # The native flush can create a new receipt after the first poll.
    pending = list(tree.cache_controller.ack_write_queue)[final_ready:]
    endpoints = _ack_identity(tree, pending, len(pending), True)
    # One shaped rendezvous per scheduler step and one per pending batch.
    uniform(tree, "early_release_queue", endpoints, True)
    for index, ack in enumerate(pending):
        identity = endpoints[index]
        error = None
        try:
            plan = early_plan(coordinator, ack)
        except Exception as exc:
            error = exc
            plan = None
        status = worst_status(tree, "early_raw_ready", identity,
                              2 if error else 1 if plan is None else 0)
        if status == 2:
            raise RuntimeError("a TP2 capture could not certify its local RAW_READY state") from error
        if status != 0:
            continue
        seq, entries = plan
        with ExitStack() as checks:
            try:
                checks.enter_context(backup.workers.healthy_guard())
                if backup._error is not None or backup.pipeline._error is not None:
                    raise RuntimeError("rank-local capture pipeline poisoned")
            except Exception as exc:
                error = exc
            if not unanimous(tree, "early_pipeline_health", identity, error is None):
                raise RuntimeError("TP2 capture health gate rejected") from error
            prepared = {}
            try:
                for ack_id, item in entries:
                    prepared[ack_id] = coordinator._pin_nodes(sorted(set(item.publish_node_ids) | {item.node_id}))
            except Exception as exc:
                error = exc
            if not unanimous(tree, "early_host_pins", identity, error is None):
                for pins in prepared.values():
                    for node, ref in pins.items():
                        tree.dec_host_lock_ref(node, ref)
                raise RuntimeError("TP2 early Host pin failed") from error
            for ack_id, item in entries:
                coordinator.early[ack_id] = CaptureState(ack.finish_event, prepared[ack_id], item.node_id, seq)
                tree.ongoing_write_through[ack_id] = item._replace(lock_params=None)
                tree.dec_lock_ref(item.node_id, item.lock_params)
                emit("rev15_device_receipt_released_after_capture", ack_id=ack_id, node=item.node_id,
                     sequence=seq, **rank(tree.cache_controller), tp2_common=True)


def codec_partitions(cpu_ids, count):
    from rev15_config import cpus

    groups = tuple(cpus(item) for item in os.environ["OSDI_TP_STORAGE_CODEC_CPUSETS"].split(";"))
    if (
        len(groups) != 2 or any(len(group) != count for group in groups)
        or set(groups[0]) & set(groups[1]) or set(groups[0]) | set(groups[1]) != set(cpu_ids)
    ):
        raise RuntimeError("TP2 requires two disjoint physical codec CPU sets")
    return groups


def codec_cpus(cpu_ids, controller=None):
    if not active():
        return cpu_ids
    groups = codec_partitions(cpu_ids, int(os.environ["REV15_CPU_TOTAL_THREADS"]))
    current = rank(controller).get("tp_rank")
    if current is None:
        raise RuntimeError("TP2 codec worker started before its cache rank was initialized")
    return groups[current]
