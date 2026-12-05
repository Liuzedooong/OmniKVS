"""TP2 storage checks at the replicated native cache boundaries."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import os
import struct
import time


SIZE = int(os.getenv("OSDI_TP_STORAGE_SIZE", "0"))
if SIZE not in (0, 2, 8):
    raise ValueError("unsupported storage group size")


def active(tree=None):
    if not SIZE:
        return False
    if tree is not None and tree.tp_world_size != SIZE:
        raise RuntimeError("unexpected radix cache TP width")
    return True


def rank(controller=None):
    if not active():
        return {}
    if controller is not None:
        value = getattr(controller, "tp_rank", None)
        if type(value) is int and 0 <= value < SIZE:
            return {"tp_rank": value, "tp_size": SIZE}
    import torch.distributed as dist
    if dist.is_initialized() and dist.get_world_size() == SIZE:
        return {"tp_rank": dist.get_rank(), "tp_size": SIZE}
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
        or dist.get_world_size(group) != SIZE
        or dist.get_backend(group) != "gloo"
    ):
        raise RuntimeError("storage requires the replicated Gloo scheduler cache group")
    if SIZE == 8:
        from osdi_tp8_collective import verify_cpu_group
        verify_cpu_group(group)
    cp_group = tree.attn_cp_group
    if cp_group is not None and dist.get_world_size(cp_group) != 1:
        raise RuntimeError("TP2 storage does not support context parallel cache groups")
    attn = tree.attn_tp_group
    if attn is not None and dist.get_world_size(attn) != 1:
        if dist.get_process_group_ranks(attn) != dist.get_process_group_ranks(group):
            raise RuntimeError("cache and attention groups have different TP ranks")
    if rank(tree.cache_controller) != {"tp_rank": dist.get_rank(group=group), "tp_size": SIZE}:
        raise RuntimeError("native cache rank differs from scheduler group rank")
    if not callable(getattr(tree.tree_core._binding, "rev15_conflict_node", None)):
        raise RuntimeError("native cache lacks exact logical endpoint identity")
    tree._osdi_tp_storage_group_verified = True
    return group


_BACKUP_ENDPOINT_PLAN = ContextVar("tp_backup_endpoint_plan", default=None)


@contextmanager
def prepared_backup_endpoints(tree, nodes, identities):
    """One-use handoff to the native backup entry's existing identity vote.

    Admission has just read these logical paths. Between that read and the
    native entry there are only dependency votes, frame planning/reservation,
    and the Rev9 credit check; none mutates radix ancestry. The native entry
    consumes the complete list before allocation/eviction/commit can start.
    Later endpoint calls always reread the tree, even inside this context.
    """
    if len(nodes) != len(identities):
        raise RuntimeError("backup endpoint plan length mismatch")
    state = [tree, tuple(zip(nodes, identities)), 0]
    token = _BACKUP_ENDPOINT_PLAN.set(state)
    try:
        yield
    finally:
        # A credit refusal may consume none. No snapshot survives the action.
        _BACKUP_ENDPOINT_PLAN.reset(token)


def endpoint(tree, node):
    start = time.monotonic_ns() if os.environ.get("OSDI_H20_TIMING_DIR") else None
    reused = False
    result = None
    failed = True
    try:
        state = _BACKUP_ENDPOINT_PLAN.get()
        if state is not None and state[0] is tree and state[2] < len(state[1]):
            expected_node, result = state[1][state[2]]
            if node != expected_node:
                raise RuntimeError("backup entry endpoint order changed")
            state[2] += 1
            reused = True
        else:
            result = _fresh_endpoint(tree, node)
        failed = False
        return result
    finally:
        if start is not None:
            elapsed = time.monotonic_ns() - start
            from h20_timing import emit, _context
            emit("h20_endpoint_identity", elapsed_ns=elapsed, failed=failed,
                 mode="action_snapshot" if reused else "fresh",
                 path_tokens=None if result is None else result[2], **_context())


def _fresh_endpoint(tree, node):
    # This is the same fresh logical path used by _node_path, encoded before
    # the TP vote to avoid recursively JSON-encoding a long token history.
    # Never cache it across a radix mutation. Local frame generations and
    # leases remain checked by the lifecycle registry, not by this TP key.
    from rev15_lifecycle import NotReady
    getter = getattr(tree.tree_core._binding, "rev15_conflict_node", None)
    if not callable(getter):
        raise NotReady("production conflict snapshot ABI unavailable")
    reverse = []
    seen = set()
    cursor = node
    namespace = None
    length = 0
    while cursor is not None:
        if cursor in seen or len(seen) >= 65536:
            raise RuntimeError("invalid native ancestry")
        seen.add(cursor)
        parent, tokens, extra, salt, bigram, pending = getter(cursor)
        if type(bigram) is not bool or bigram:
            raise NotReady("bigram conflict identity not supported")
        if parent is not None:
            current = (extra, salt or None)
            if namespace is not None and namespace != current:
                raise RuntimeError("native namespace changed in path")
            namespace = current
            # The native tree key ABI is a signed-int64 token sequence.
            # Fixed little-endian encoding is independent of edge splits.
            reverse.append(struct.pack("<%dq" % len(tokens), *tokens))
            length += len(tokens)
        cursor = parent
    digest = hashlib.sha256()
    for chunk in reversed(reverse):
        digest.update(chunk)
    return "token-path-i64le-sha256-v1", namespace, length, digest.hexdigest()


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
    vote_start = time.monotonic_ns() if os.getenv("OSDI_TP_STORAGE_PROFILE_VOTES") == "1" else None
    if SIZE == 8:
        from osdi_tp8_collective import bounds
        least, greatest = bounds(group, "storage", site, (seq, evidence), value)
    else:
        key = _identity(site, (seq, evidence))
        payload = torch.tensor([key, -key, value, -value], dtype=torch.int64, device="cpu")
        dist.all_reduce(payload, op=dist.ReduceOp.MIN, group=group)
        least_key, negmax_key, least, negmax = map(int, payload.tolist())
        if key != least_key or key != -negmax_key:
            raise RuntimeError(f"TP2 storage logical identity disagreement at {site} (sequence {seq})")
        greatest = -negmax
    if vote_start is not None:
        votes = getattr(tree, "_osdi_tp_storage_vote_times", None)
        if votes is None:
            votes = tree._osdi_tp_storage_vote_times = {}
        count, total = votes.get(site, (0, 0))
        votes[site] = (count + 1, total + time.monotonic_ns() - vote_start)
    return least, greatest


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
        expected_rank not in range(SIZE)
        or config.tp_size != SIZE
        or config.tp_rank != expected_rank
        or config.is_mla_model
        or storage.backup_skip
        or storage.backend_selector.mem_type != "FILE"
        or not storage.needs_page_alignment
        or not storage.config_suffix.endswith(f"_{expected_rank}_{SIZE}")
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
        if config.compressed and getattr(controller, "enable_storage", False) and getattr(controller, "host_memory_mode", None) != "buffer_only":
            page = getattr(controller, "page_size", 256)
            percent = int(os.environ.get("OSDI_FULL_V5_PREFETCH_PERCENT", "39"))
            controller.prefetch_capacity_limit = controller.mem_pool_host.size * percent // 100 // page * page
        if set(str(getattr(name, "value", name)) for name in controller.mem_pool_host.entry_map) != {"kv", "mamba"}:
            raise RuntimeError("TP2 storage requires the native four-component KV/Mamba pool pair")
        if config.host_total_cap_bytes != int(os.getenv("OSDI_HOST_CAP_MIB", "32768")) * 1024**2:
            raise RuntimeError("unexpected per-rank Host budget")
        _verify_ssd(controller, emit)
        engine = controller.l2_transfer_engine
        backup = getattr(engine, "rev9_backup", None)
        actual_slab = 0 if backup is None else backup.gpu_temp.capacity
        expected_slab = int(os.environ["OSDI_TP_STORAGE_GG_SLAB_MIB"])
        if actual_slab != expected_slab * 1024**2:
            raise RuntimeError("TP2 GG GPU slab differs from the sealed per-rank budget")
        emit("osdi_tp_storage_capacity", **rank(controller), mode=config.mode,
             host_local_cap_bytes=config.host_total_cap_bytes, ssd_shared_cap_gib=int(os.getenv("OSDI_SSD_CAP_GIB", "144")),
             gg_gpu_slab_cap_mib=expected_slab,
             private_graph_cap_mib=int(os.environ["OSDI_TP_STORAGE_GRAPH_MIB"]),
             native_callback_allocator_cap_mib=int(os.environ["OSDI_TP_STORAGE_NAIVE_SCRATCH_MIB"]),
             restore_credit_mib=int(os.getenv("REV15_RESTORE_GPU_CREDIT_MB", "0")),
             exclusive_restore_wave_mib=int(os.getenv("OSDI_RESTORE_WAVE_MIB", "128")) if config.compressed else 0)

    def sync(tree):
        if not active(tree):
            raise RuntimeError("worker bypassed the sealed TP2 storage group")
        if not getattr(tree, "_osdi_tp_storage_group_verified", False):
            verify_group(tree)
        result = old_sync(tree)
        writes, loads, _, _ = result
        if writes or loads:
            cc = tree.cache_controller
            evidence = (_ack_identity(tree, cc.ack_write_queue, writes, True),
                        _ack_identity(tree, cc.ack_load_queue, loads, False))
            uniform(tree, "native_ack_publish", evidence, True)
            if writes:
                tree._osdi_tp_storage_write_epoch = getattr(tree, "_osdi_tp_storage_write_epoch", 0) + 1
        if config.compressed:
            if writes:
                register_final_ready(tree, cc.ack_write_queue[:writes], evidence[0], emit)
            if writes < tree._osdi_tp2_common_write_queue_size:
                synchronize_early_release(tree, writes, emit)
            else:
                tree._osdi_tp2_empty_early_polls = getattr(tree, "_osdi_tp2_empty_early_polls", 0) + 1
        votes = getattr(tree, "_osdi_tp_storage_vote_times", None)
        if votes:
            now = time.monotonic_ns()
            if now >= getattr(tree, "_osdi_tp_storage_next_vote_sample", 0):
                tree._osdi_tp_storage_next_vote_sample = now + 5_000_000_000
                emit("tp2_storage_vote_totals", **rank(tree.cache_controller), monotonic_ns=now,
                     counts_and_wall_ns=votes,
                     empty_early_polls=getattr(tree, "_osdi_tp2_empty_early_polls", 0))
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
    # The fixed scheduler boundary first agrees only on queue structure.
    # A capture that cannot commit must not walk and hash every ancestor.
    shape = tuple(len(ack.node_ids) for ack in pending)
    uniform(tree, "early_release_queue_shape", shape, True)
    for index, ack in enumerate(pending):
        capture = getattr(ack.finish_event, "capture_future", None)
        readiness = 1
        if capture is not None and capture.done():
            try:
                settled = [item in coordinator.early for item in ack.node_ids]
                if capture.exception() is not None or (any(settled) and not all(settled)):
                    readiness = 2
                elif not any(settled):
                    readiness = 0
            except Exception:
                readiness = 2
        status = worst_status(tree, "early_release_capture_ready", (index, shape[index]), readiness)
        if status == 2:
            raise RuntimeError("a TP2 capture failed before early source release")
        if status != 0:
            continue
        # No source coverage check or mutation may use structural identity.
        # The vote below still verifies the full exact rank-independent path.
        from round3_profile import record, stamp
        started = stamp()
        identity = _ack_identity(tree, [ack], 1, True)[0]
        record("early_release_ready_identity", started)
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
        len(groups) != SIZE or any(len(group) != count for group in groups)
        or len(set().union(*groups)) != SIZE * count or set().union(*groups) != set(cpu_ids)
    ):
        raise RuntimeError("codec CPU sets must be disjoint for every TP rank")
    return groups


def codec_cpus(cpu_ids, controller=None):
    if not active():
        return cpu_ids
    groups = codec_partitions(cpu_ids, int(os.environ["REV15_CPU_TOTAL_THREADS"]))
    current = rank(controller).get("tp_rank")
    if current is None:
        raise RuntimeError("TP2 codec worker started before its cache rank was initialized")
    return groups[current]


def allow_request_recurrent(tree, req, node, mamba_component):
    if not active(tree):
        return True
    logical = (request_identity(req), endpoint(tree, node))
    needs = (req is not None and not req.kv.holds_mamba
             and tree.tree_core.component_has_host_value_only(node, mamba_component))
    lo, hi = _votes(tree, "load_req_recurrent_needed", logical, int(needs))
    if lo != hi:
        return False
    if not needs:
        return True
    allocator = tree.req_to_token_pool.mamba_allocator
    return matching_pressure(tree, "load_req_recurrent_available", logical, allocator.available_size(), 1)


def allow_aux_placement(tree, site, transfers, *, device):
    if not active(tree):
        return True
    wanted = {}
    entries = tree.cache_controller.mem_pool_host.entry_map
    for transfer in transfers:
        if transfer.indices_from_pool is not None:
            raise RuntimeError("TP2 aux rollback only supports independent recurrent slots")
        source = transfer.host_indices if device else transfer.device_indices
        destination = transfer.device_indices if device else transfer.host_indices
        if source is not None and destination is None:
            wanted[transfer.name] = wanted.get(transfer.name, 0) + len(source)
    # One vote establishes shape before any pool-specific vote can branch.
    uniform(tree, f"{site}_shape", sorted((str(name), count) for name, count in wanted.items()), True)
    for name, count in sorted(wanted.items(), key=lambda item: str(item[0])):
        entry = entries[name]
        if device:
            allocator = (entry.device_alloc_fn.__self__
                         if entry.device_alloc_fn is not None else entry.device_pool)
        else:
            allocator = entry.host_pool
        if not matching_pressure(tree, site, (str(name), count), allocator.available_size(), count):
            return False
    return True


def ring_identity(loan):
    return loan.handle.rid, loan.handle.attempt_id, loan.depth, loan.digest


def ring_binding(ring, node, req, transfers, same_tensor):
    if req is None or len(transfers) != 2:
        return None
    owner, private = transfers
    source = owner.host_indices
    if (list(owner.nodes_to_load or ()) != [node] or private.nodes_to_load
            or owner.device_indices is None or not same_tensor(source, private.host_indices)
            or not same_tensor(private.device_indices, req.kv.mamba_pool_idx)):
        return None
    loan = ring.loans.get(int(source[0]))
    if loan is None or loan.handle != req.cache_request_handle or loan.owner is not None:
        return None
    core = ring.tree.tree_core
    keys = core.get_hash_values(node)
    if (not keys or keys[-1] != loan.digest
            or (len(keys) + len(core.get_prefix_hash_values(node))) * ring.tree.page_size != loan.depth):
        return None
    frames = core._binding.rev15_pending_host_frames(node)
    if frames is None or not same_tensor(source, frames[1]):
        return None
    return loan, source


def _serial_debt_chain(tree, inventory, start, batch_nodes, mamba):
    """Extend a ready head only along one contiguous, version-checked path."""
    node, _ = inventory[start]
    chain = [node]
    binding = tree.tree_core._binding
    for child, debt in inventory[start + 1:start + batch_nodes]:
        try:
            if tree.get_last_hash_value(child) != debt.digest:
                break
            frames = binding.rev15_pending_host_frames(child)
            if (frames is None or frames[0] is not None or child in tree.ongoing_write_through
                    or binding.rev15_conflict_node(child)[0] != chain[-1]
                    or tree.tree_core.is_full_device_evicted(child)):
                break
            device, transfers = tree.tree_core.build_backup_spec(child)
            if not len(device) or (debt.state and frames[1] is None and not transfers.get(mamba)):
                break
        except KeyError:
            break
        chain.append(child)
    return chain


def serial_publication_poll(tree, group, current_insert, original_backup, backup_action, mamba, emit, clock,
                            *, batch_nodes=1, safe_spill=False, urgent=False):
    pending = {} if group is None else group.pending
    # Insertions already agree on the pending inventory before it enters
    # this scheduler-owned queue. Every removal below is a common decision.
    # An empty queue and a replicated insertion need no storage rendezvous.
    if not pending or current_insert is not None:
        return
    # All TP ranks enter this scheduler boundary in the same order. The
    # shared ACK epoch lets a successful write wake retries immediately.
    write_epoch = getattr(tree, "_osdi_tp_storage_write_epoch", 0)
    remaining = getattr(group, "tp2_retry_polls", 0)
    if not urgent and remaining and write_epoch == group.tp2_retry_write_epoch:
        group.tp2_retry_polls = remaining - 1
        return
    group.tp2_retry_write_epoch = write_epoch
    group.tp2_retry_polls = 15
    now = clock()
    submitted = 0
    inventory = tuple(pending.items())
    for index, (node, item) in enumerate(inventory):
        if node not in pending:
            continue
        # Already submitted nodes retain their entries until the normal
        # completion path exposes their backed components. A later node can
        # still proceed when its own parent is genuinely ready.
        if uniform(tree, "serial_debt_inflight", item.digest, node in tree.ongoing_write_through):
            continue
        reason = None
        try:
            digest = tree.get_last_hash_value(node)
            frames = tree.tree_core._binding.rev15_pending_host_frames(node)
            node_snapshot = tree.tree_core._binding.rev15_conflict_node(node)
            parent = node_snapshot[0]
        except KeyError:
            digest, frames, parent = None, None, None
        if digest != item.digest or frames is None or parent is None:
            reason = "identity_lost"
        elif safe_spill and node_snapshot[5] is not None:
            reason = "awaiting_current"
        elif frames[0] is not None and (frames[1] is not None or not item.state):
            reason = "backed"
        elif parent in tree.ongoing_write_through:
            reason = "awaiting_parent"
        elif not tree.is_root(parent) and not tree.is_backuped(parent):
            if parent in pending:
                reason = "queued_parent"
            else:
                reason = "unbacked_parent"
        elif frames[0] is None and tree.tree_core.is_full_device_evicted(node):
            reason = "device_kv_lost"
        else:
            device, transfers = tree.tree_core.build_backup_spec(node)
            if (frames[0] is None and not len(device)) or (frames[1] is None and item.state and not transfers.get(mamba)):
                reason = "device_source_lost"
        # A structural discrepancy is evidence of native tree divergence,
        # never permission for one rank to enqueue an extra backup.
        uniform(tree, "serial_debt_candidate", (item.digest, reason), True)
        if reason == "awaiting_current":
            continue
        if reason == "awaiting_parent":
            if safe_spill:
                continue
            break
        if reason == "queued_parent":
            pending.move_to_end(node)
            if safe_spill:
                continue
            break
        if safe_spill and reason is not None:
            from eviction_safe_spill import enqueue_split_parent, retire
            if reason == "backed":
                retire(tree, group, node, emit)
                continue
            if reason == "unbacked_parent":
                uniform(tree, "spill_ancestor_identity", tree.get_last_hash_value(parent), True)
                enqueue_split_parent(tree, group, parent, item, emit)
                group.tp2_retry_polls = 0
                continue
            emit("osdi_frontier_debt_lost", node=node, reason=reason)
            raise RuntimeError(f"protected publication source lost: {reason}")
        if reason is not None:
            if reason != "backed":
                emit("osdi_frontier_debt_lost", node=node, reason=reason)
            del pending[node]
            continue
        chain = _serial_debt_chain(tree, inventory, index, min(batch_nodes, 8 - submitted), mamba)
        if batch_nodes > 1:
            uniform(tree, "serial_debt_chain", [pending[n].digest for n in chain], True)
        original_backup(tree, backup_action(node_ids=chain), write_back=False)

        def reached(n):
            frames = tree.tree_core._binding.rev15_pending_host_frames(n)
            return (n in tree.ongoing_write_through or
                    (frames is not None and frames[0] is not None and
                     (frames[1] is not None or not pending[n].state)))

        accepted = [n for n in chain if reached(n)]
        if len(chain) > 1:
            uniform(tree, "serial_debt_group_submitted", ([pending[n].digest for n in chain], accepted), True)
            if accepted != chain[:len(accepted)]:
                raise RuntimeError("TP2 debt submission skipped a parent")
            emit("osdi_frontier_debt_batch", nodes=chain, accepted=accepted)
            if not accepted:
                original_backup(tree, backup_action(node_ids=[node]), write_back=False)
                accepted = [node] if reached(node) else []
        if not uniform(tree, "serial_debt_submitted", item.digest, bool(accepted)):
            break
        submitted += len(accepted)
        if getattr(group, "tp2_reported_debt_head", None) != item.digest and now - item.started > 30:
            group.tp2_reported_debt_head = item.digest
            emit("osdi_frontier_debt_waiting", node=node, age_s=now-item.started,
                 queued_nodes=len(pending))
        if len(chain) > 1 or submitted == 8:
            break
    if not pending:
        emit("osdi_frontier_debt_empty", mode="serial")


"""Observation only. Preserve native storage/generation ownership and readiness."""
from hashlib import sha256
import json
import time


def _observe(tree, request, event, **fields):
    from rev15_observability import trace
    trace(event, **rank(tree.cache_controller), rid=request.rid, attempt_id=request.attempt_id,
          monotonic_ns=time.monotonic_ns(), **fields)


def committed(tree, request, operation, inserted_tokens, start):
    if inserted_tokens < 1:
        return
    page = tree.page_size
    # Logical key sequence is independent of the shard's physical locations.
    hashes = operation.hash_value[: operation.completed_tokens // page]
    if inserted_tokens % page or len(hashes) < inserted_tokens // page or type(start) is not int:
        _observe(tree, request, "tp2_ssd_observation_error", operation_id=operation.id,
                 reason="unknown_inserted_page_range")
        return
    suffix = list(hashes[-(inserted_tokens // page):])
    key_sha = sha256(json.dumps(suffix, separators=(",", ":"), default=str).encode()).hexdigest()
    _observe(tree, request, "tp2_ssd_native_host_commit",
             operation_id=operation.id, loaded_tokens=inserted_tokens,
             loaded_start=start, page_size=page, logical_keys_sha256=key_sha,
             native_completed_tokens=operation.completed_tokens,
             synchronized_aux_hits=operation.pool_storage_result.extra_pool_hit_pages)


def taken(tree, request, span):
    tokens, start, _ = span
    if tokens:
        _observe(tree, request, "tp2_ssd_native_span_taken", loaded_tokens=tokens, loaded_start=start)


def restore_intake(tree, req, node, route):
    if req is not None:
        _observe(tree, req.cache_request_handle, "tp2_native_restore_attempt",
                 node=node, route=route)


def restore_queued(tree, req, node, receipt, kv_tokens, aux):
    if req is not None:
        _observe(tree, req.cache_request_handle, "tp2_native_restore_queued", node=node,
                 receipt_id=id(receipt), kv_tokens=kv_tokens,
                 recurrent_source_refs=sum(len(x.host_indices) for x in aux
                                           if str(x.name) == "mamba" and x.host_indices is not None))


def restore_ack(tree, node, receipt):
    from rev15_observability import trace

    trace("tp2_native_restore_h2d_ack", **rank(tree.cache_controller), node=node,
          receipt_id=id(receipt), monotonic_ns=time.monotonic_ns())


def _sealed_ack_plan(coordinator, backup, ack, seen):
    """Return the ticket/ordered native owner ids while the exact ACK is still queued."""
    from rev15_lifecycle import Phase
    from rev15_pipeline import TicketAck

    finish = ack.finish_event
    if type(finish) is not TicketAck or not finish.query() or not finish.capture_future.done():
        raise RuntimeError("final-ready compressed ACK lacks a sealed Rev15 capture")
    details = finish.capture_future.result()
    seq = details.get("sequence") if isinstance(details, dict) else None
    ids = tuple(ack.node_ids)
    if type(seq) is not int or not ids or len(set(ids)) != len(ids) or seen.intersection(ids):
        raise RuntimeError("ambiguous merged Rev15 final ACK owners")
    seen.update(ids)

    pipeline = backup.pipeline
    with pipeline._cv:
        ticket = pipeline._tickets.get(seq)
        if (ticket is None or ticket.capture is not finish.capture_future or ticket.seal is not finish.ticket
                or ticket.state != "sealed" or details.get("frames") != len(ticket.frames)
                or details.get("destination_indices") is not ticket.destinations):
            raise RuntimeError("Rev15 final ACK does not own the original sealed capture")

    # Each claimed frame carries the original native backup node. Publish
    # fragments may have split since then, but the ACK/claim node is stable.
    specs = [frame.spec for frame in ticket.frames]
    if {spec.metadata["node_id"] for spec in specs} != set(ids):
        raise RuntimeError("Rev15 final ACK differs from its claimed native nodes")
    registry = backup.registry
    with registry._lock:
        registered = registry._tickets.get(seq)
        if (registered is None or registered.phase is not Phase.SEALED or len(registered.frames) != len(specs)
                or any(registry._current.get(s.key) != seq or registry._generation.get(s.key) != s.generation
                       or registered.frames.get(s.key) is None or registered.frames[s.key].spec is not s
                       for s in specs)):
            raise RuntimeError("Rev15 final ACK lost its sealed Host frame generation")

    old = coordinator.sequence_acks.get(seq)
    if old is not None and old != set(ids):
        raise RuntimeError("Rev15 final ACK changed the registered owner set")
    existing = tuple(coordinator.ack_sequences.get(ack_id) for ack_id in ids)
    if not (old is None and all(n is None for n in existing) or old is not None and all(n == seq for n in existing)):
        raise RuntimeError("Rev15 final ACK has a partial or conflicting prior registration")
    for ack_id in ids:
        item = coordinator.tree.ongoing_write_through.get(ack_id)
        early = coordinator.early.get(ack_id)
        if (item is None or item.node_id != ack_id
                or (early is None and (item.lock_params is None or item.lock_params.node_id != item.node_id))
                or (early is not None and (item.lock_params is not None or early.sequence != seq
                                           or early.finish_event is not finish or early.node != item.node_id))):
            raise RuntimeError("Rev15 final ACK lost its exact native source owner")
    return seq, ids, old is None


def register_final_ready(tree, queue, logical, emit):
    """Make the common ready prefix visible to the lifecycle before native pop."""
    controller = tree.cache_controller
    backup = controller.l2_transfer_engine.rev9_backup
    coordinator = tree._rev15_lifecycle
    error = None
    try:
        seen = set()
        plans = [_sealed_ack_plan(coordinator, backup, ack, seen) for ack in queue]
        if len({seq for seq, _, _ in plans}) != len(plans):
            raise RuntimeError("duplicate Rev15 capture ticket in the final-ready FIFO")
    except Exception as exc:
        error = exc
        plans = []
    if not unanimous(tree, "rev15_final_ready_receipts", logical, error is None):
        raise RuntimeError("a TP2 rank could not certify its final-ready Rev15 ACK prefix") from error
    for seq, ids, missing in plans:
        if not missing:
            continue
        coordinator.sequence_acks[seq] = set(ids)
        for ack_id in ids:
            coordinator.ack_sequences[ack_id] = seq
        emit("rev15_tp2_final_ready_registration", **rank(controller), sequence=seq, ack_ids=ids)
