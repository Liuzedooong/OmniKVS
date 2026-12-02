"""Offer a complete endpoint first when a native write-through chain exceeds staging.

Install after the frozen placement overlay. The ordinary Rust/HiCache transaction
owns all allocations, pins, acknowledgements and SSD writes in both phases.
"""
from __future__ import annotations

from collections import deque
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
import os
import time
import weakref


@dataclass(frozen=True)
class Part:
    node: object
    depth: int
    kv_bytes: int
    state_bytes: int


@dataclass(frozen=True)
class Demand:
    limit: int
    adopted: int


def select(parts, free, demands):
    """Choose among exact existing states; a whole prefix of KV is mandatory."""
    if sum(p.kv_bytes + p.state_bytes for p in parts) <= free:
        return None
    best = None
    best_key = None
    kv = 0
    for i, part in enumerate(parts):
        kv += part.kv_bytes
        size = kv + part.state_bytes
        if not part.state_bytes or size > free:
            continue
        gain = sum(max(0, part.depth - d.adopted) for d in demands if d.limit >= part.depth)
        # With no visible demand, preserve the deepest continuation that fits.
        key = (gain, part.depth)
        if best_key is None or key > best_key:
            best, best_key = (i, size, gain), key
    return best


def native_path(tree, nodes):
    binding = tree.tree_core._binding
    ancestry = []
    current = nodes[-1]
    namespace = None
    while not tree.is_root(current):
        parent, tokens, extra, salt, bigram, ack = binding.rev15_conflict_node(current)
        if parent is None or bigram or ack is not None or not tokens:
            return None
        if namespace is not None and namespace != (extra, salt):
            return None
        ancestry.append((current, tokens))
        namespace = (extra, salt)
        current = parent
    ancestry.reverse()
    if [n for n, _ in ancestry[-len(nodes):]] != list(nodes):
        return None
    prompt, depths = [], {}
    for n, tokens in ancestry:
        prompt.extend(tokens)
        depths[n] = len(prompt)
    return namespace, prompt, depths


def queued_demand(tree, waiting, namespace, prompt):
    result = []
    for req in waiting:
        if (req.finished() or req.output_ids or req.input_embeds is not None
                or req.multimodal_inputs is not None or req.positional_embed_overrides is not None
                or req.beam_group is not None or req.session is not None
                or (req.extra_key, req.cache_salt) != namespace):
            continue
        right = req.origin_input_ids
        n = min(len(prompt), req._compute_max_prefix_len(len(right)))
        page = tree.page_size
        # Compare actual wire tokens in pages; no future requests or source trace IDs.
        end = 0
        while end + page <= n and prompt[end:end + page] == list(right[end:end + page]):
            end += page
        if end:
            result.append(Demand(end, len(req.prefix_indices) + req.host_hit_length))
    return result


def describe(tree, nodes, admission, depths):
    parts = []
    align = admission.pool.alignment
    for n in nodes:
        layout = admission._node_plan(tree, n, admission.base_route)
        kv, state = 0, 0
        for _, component, size in layout:
            charge = ((size + align - 1) // align) * align
            if component in ('K', 'V'):
                kv += charge
            elif component in ('MAMBA', 'CONV'):
                state += charge
            else:
                return None
        parts.append(Part(n, depths[n], kv, state))
    return parts


_mask = ContextVar('osdi_publication_components', default=None)


def limit_components(original, mamba):
    @wraps(original)
    def build(core, node):
        device, transfers = original(core, node)
        active = _mask.get()
        if active is not None and active[0] is core and node in active[1]:
            return device, {k: v for k, v in transfers.items() if k != mamba}
        return device, transfers
    return build


def submit_first(tree, parts, selection, original, action_type):
    index = selection[0]
    first = parts[:index + 1]
    # The existing admission planner and execution must see exactly the same
    # spec. No filter outside this synchronous action or in other workers.
    token = _mask.set((tree.tree_core, frozenset(p.node for p in first[:-1])))
    try:
        return original(tree, action_type(node_ids=[p.node for p in first]), write_back=False)
    finally:
        _mask.reset(token)


@dataclass
class Deferred:
    node: object
    end_hash: str
    started: float
    needs_state: bool


def install(emit, mode=None):
    import tp2_storage as tp
    mode = mode or os.environ.get('OSDI_PUBLISH_ORDER', 'off')
    if mode == 'off':
        return False
    if mode not in ('observe', 'deepest', 'demand'):
        raise ValueError('invalid OSDI_PUBLISH_ORDER')
    from placement_policy_observer import current_action_context
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore
    from sglang.srt.mem_cache.unified_radix_cache import BackupKV, ComponentType, UnifiedRadixCache
    cache = UnifiedRadixCache
    if getattr(cache, '_osdi_publish_order', None):
        raise RuntimeError('publish order already installed')
    original = cache._execute_and_commit_kv_backup
    original_poll = cache.writing_check
    original_prefill = Scheduler._get_new_batch_prefill_raw
    mamba = ComponentType.MAMBA
    owners = weakref.WeakKeyDictionary()
    backlog = weakref.WeakKeyDictionary()
    retry_at = weakref.WeakKeyDictionary()

    @wraps(original_prefill)
    def prefill(scheduler, *args, **kwargs):
        owners[scheduler.tree_cache] = weakref.ref(scheduler)
        return original_prefill(scheduler, *args, **kwargs)

    @wraps(original)
    def backup(tree, action, write_back=False):
        nodes = list(action.node_ids)
        if (write_back or not isinstance(action, BackupKV) or not nodes
                or (tree.tp_world_size != 1 and not (mode == 'observe' and tp.active(tree)))
                or tree.buffer_pipeline is not None or tree.linker is not None
                or tree.cache_controller.write_policy != 'write_through' or tree.sidecar_pool_specs
                or not isinstance(tree.tree_core, RustUnifiedTreeCore)):
            return original(tree, action, write_back=write_back)
        engine = tree.cache_controller.l2_transfer_engine.rev9_backup
        admission = getattr(engine, 'admission', None)
        if admission is None:
            # Same constructor and single scheduler thread as the frozen adapter.
            from rev15_admission import Admission
            admission = engine.admission = Admission(engine.v9, engine.config, engine.pool, engine)
        if admission.config.mode != 'GG':
            return original(tree, action, write_back=write_back)
        try:
            parts = describe(tree, nodes, admission, dict.fromkeys(nodes, 0))
        except (KeyError, ValueError) as exc:
            # The normal handler owns stage rejection and source lifetime.
            emit('osdi_publication_ineligible', reason=type(exc).__name__, node_ids=nodes)
            return original(tree, action, write_back=write_back)
        if not parts:
            return original(tree, action, write_back=write_back)
        snap = admission.pool.snapshot()
        raw = sum(p.kv_bytes + p.state_bytes for p in parts)
        retained = sum(p.kv_bytes for p in parts) + parts[-1].state_bytes
        context = current_action_context() or {}
        emit('osdi_publication_intent', mode=mode, node_ids=nodes, producer_rid=context.get('producer_rid'),
             observer_action_id=context.get('action_id'), requested_bytes=raw, kv_and_leaf_state_bytes=retained,
             pass_through_state_bytes=raw-retained, free_bytes=snap['free_bytes'],
             node_bytes=[[p.node,p.kv_bytes,p.state_bytes] for p in parts])
        if mode == 'observe' or len(nodes) < 2 or raw <= snap['free_bytes'] or backlog.get(tree):
            return original(tree, action, write_back=write_back)
        identity = native_path(tree, nodes)
        if identity is None:
            emit('osdi_publication_ineligible', reason='chain_identity_or_pending', node_ids=nodes)
            return original(tree, action, write_back=write_back)
        namespace, prompt, depths = identity
        parts = [Part(p.node, depths[p.node], p.kv_bytes, p.state_bytes) for p in parts]
        owner = owners.get(tree)
        scheduler = owner() if owner is not None else None
        demands = queued_demand(tree, scheduler.waiting_queue, namespace, prompt) if mode == 'demand' and scheduler else []
        choice = select(parts, snap['free_bytes'], demands)
        if choice is None:
            return original(tree, action, write_back=write_back)
        # A node ID may survive a split. A deferred write must still refer to
        # the same prefix hash; native cleanup alone owns its source lifetime.
        hashes = [tree.get_last_hash_value(p.node) for p in parts]
        if not all(hashes):
            emit('osdi_publication_ineligible', reason='missing_page_hash', node_ids=nodes)
            return original(tree, action, write_back=write_back)
        emit('osdi_publication_plan', mode=mode, chain_nodes=nodes, selected=parts[choice[0]].node,
             depth=parts[choice[0]].depth, free=snap['free_bytes'], first_bytes=choice[1],
             requested_bytes=sum(p.kv_bytes + p.state_bytes for p in parts),
             matched_demands=len(demands), projected_saved_tokens=choice[2])
        result = submit_first(tree, parts, choice, original, BackupKV)
        if not any(n in tree.ongoing_write_through for n in nodes):
            emit('osdi_publication_declined', nodes=nodes)
            return result
        # Rediscover every operand after native ack. A partial native commit
        # is permissible, so the selected node is also checked during drain.
        now = time.monotonic()
        backlog[tree] = deque(Deferred(p.node, h, now, p.state_bytes > 0) for p, h in zip(parts, hashes))
        return result

    @wraps(original_poll)
    def poll(tree, *args, **kwargs):
        result = original_poll(tree, *args, **kwargs)
        queue = backlog.get(tree)
        blocking_poll = kwargs.get('write_back', args[0] if args else False)
        if (not queue or blocking_poll or tree.ongoing_write_through or _mask.get() is not None
                or time.monotonic() < retry_at.get(tree, 0)):
            return result
        retry_at[tree] = time.monotonic() + 0.05
        if tree.buffer_pipeline is not None:
            return result
        # Never wait, take an extra source pin, or invent a successful write.
        # Keep the ordinary checker/drain observability and bound a stale queue.
        while queue:
            item = queue[0]
            if time.monotonic() - item.started > 30:
                emit('osdi_publication_expired', nodes=[x.node for x in queue])
                queue.clear()
                break
            try:
                digest = tree.get_last_hash_value(item.node)
                own = tree.tree_core._binding.rev15_pending_host_frames(item.node)
            except (KeyError, ValueError, IndexError):
                digest, own = None, None
            if digest != item.end_hash or own is None:
                emit('osdi_publication_identity_lost', node=item.node)
                queue.popleft()
                continue
            host_kv, host_state = own
            if host_kv is not None and (not item.needs_state or host_state is not None):
                queue.popleft()
                continue
            if tree.tree_core.is_full_device_evicted(item.node) and host_kv is None:
                emit('osdi_publication_source_lost', node=item.node)
                queue.popleft()
                continue
            parent = tree.tree_core._binding.rev15_conflict_node(item.node)[0]
            if parent is None or (not tree.is_root(parent) and not tree.is_backuped(parent)):
                emit('osdi_publication_parent_unavailable', node=item.node)
                queue.popleft()
                continue
            device, spec = tree.tree_core.build_backup_spec(item.node)
            if (host_kv is None and len(device) == 0) or (item.needs_state and host_state is None and not spec.get(mamba)):
                emit('osdi_publication_source_lost', node=item.node)
                queue.popleft()
                continue
            # A missing ancestor must complete first; a native refusal is
            # retried only after the next ordinary polling opportunity.
            original(tree, BackupKV(node_ids=[item.node]), write_back=False)
            break
        if not queue:
            backlog.pop(tree, None)
            emit('osdi_publication_drain_end')
        return result

    if mode != 'observe':
        RustUnifiedTreeCore.build_backup_spec = limit_components(RustUnifiedTreeCore.build_backup_spec, mamba)
        cache.writing_check = poll
    if mode == 'demand':
        Scheduler._get_new_batch_prefill_raw = prefill
    cache._execute_and_commit_kv_backup = backup
    cache._osdi_publish_order = mode
    emit('osdi_publication_installed', mode=mode)
    return True
