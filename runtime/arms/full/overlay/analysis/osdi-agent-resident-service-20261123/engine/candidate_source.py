"""Consume a CRC-verified, full Host endpoint in its native GG/HQ representation."""
from contextvars import ContextVar
from dataclasses import dataclass, replace
import time

import torch

import resident
import rev9_async_host as v9
from sglang.srt.mem_cache.unified_cache.components.base import ComponentType


PENDING = object()
_MIRROR = ContextVar("resident_host_mirror", default=None)


@dataclass(frozen=True)
class Proposal:
    anchor: int
    attempt: object
    tokens: int


def _full_mirror(tree, device_node, kv, tokens):
    """Join the genuine native match's Device mirrors to its ordered Host suffix."""
    if kv.host_indices is None:
        return None
    host_count = len(kv.host_indices)
    if host_count == tokens:
        return kv
    core = tree.tree_core
    binding = core._binding
    nodes, parts = [], []
    node = device_node
    while not core.is_root(node):
        length, = binding.get_node_key_lengths([node])
        state = core.validate_buffer_backup(node, length)
        snapshot = binding.rev15_pending_host_frames(node)
        if state is None or snapshot is None or snapshot[0] is None:
            return None
        part = snapshot[0]
        if len(part) != length or not length or length % resident.P:
            return None
        nodes.append(node)
        parts.append(part)
        node = state.parent_node_id
    if sum(map(len, parts)) != tokens - host_count:
        return None
    nodes.reverse()
    parts.reverse()
    # For the Host-only part, use exactly the binding's verified load-back plan.
    destination_nodes = list(kv.nodes_to_load or ())
    if sum(binding.get_node_key_lengths(destination_nodes)) != host_count:
        return None
    return replace(kv, host_indices=torch.cat([*parts, kv.host_indices]),
                   nodes_to_load=nodes + destination_nodes)


def _get_ticket(restore, tree, req, prop):
    # Only the synchronous get() call for this exact request extends the verifier's
    # source set. The ordinary tree loader and its other requests retain their
    # native suffix-only gathers. The verifier and reaper operate unchanged.
    if not getattr(restore, "_osdi_full_mirror", False):
        original = restore.collect

        def collect(owner, anchor):
            result = original(owner, anchor)
            context = _MIRROR.get()
            if context is None or owner is not context[0] or anchor != context[1]:
                return result
            kv, _ = owner.tree_core.build_load_back_spec(anchor)
            mirror = _full_mirror(owner, context[3], kv, context[2])
            if mirror is not None:
                pool = owner.cache_controller.mem_pool_host.entry_map[kv.name].host_pool
                for row in v9.rows_for(pool, mirror.host_indices):
                    for slot in row.slots:
                        result[v9.frame_key(row, slot)] = (pool, row, slot)
            return result

        restore.collect = collect
        restore._osdi_full_mirror = True
    token = _MIRROR.set((tree, prop.anchor, prop.tokens, req.last_node))
    try:
        return restore.get(tree, req, prop.anchor)
    finally:
        _MIRROR.reset(token)


def _sources(tree, req, anchor, tokens):
    if not tree.tree_core.component_has_host_value_only(anchor, ComponentType.MAMBA):
        return None
    kv, aux = tree.tree_core.build_load_back_spec(anchor)
    kv = _full_mirror(tree, req.last_node, kv, tokens)
    if kv is None or not kv.nodes_to_load:
        return None
    if set(aux) != {ComponentType.MAMBA}:
        return None
    state = [t for t in aux[ComponentType.MAMBA] if anchor in (t.nodes_to_load or ())]
    if len(state) != 1 or len(state[0].host_indices) != 1:
        return None
    return kv, state[0]


def propose(tree, req):
    count = int(req.host_hit_length) + len(req.prefix_indices)
    attempt = req.cache_request_handle
    anchor = req.best_match_node
    if (req.host_hit_length <= 0 or count % resident.P
            or attempt is None or attempt.rid != req.rid):
        return None
    if _sources(tree, req, anchor, count) is None:
        return None
    return Proposal(anchor, attempt, count)


def _layout(tree, kv, state, verified):
    entries = tree.cache_controller.mem_pool_host.entry_map
    kv_rows = v9.rows_for(entries[kv.name].host_pool, kv.host_indices)
    # Check that each native page's Host token IDs have their actual posting order.
    blocks = kv.host_indices.reshape(-1, resident.P)
    if (len(kv_rows) != 2 or (blocks[:, 0] % resident.P).any().item()
            or not torch.equal(blocks, blocks[:, :1] + torch.arange(resident.P))):
        return None
    banks = []
    for group in kv_rows:
        values = []
        for slot in group.slots:
            src = verified[v9.frame_key(group, slot)]
            v = src.value
            if (src.representation != 'int4' or v.dtype != torch.uint8 or not v.is_pinned()
                    or v.numel() != resident.LAYOUT.encoded_bytes or not v.is_contiguous()
                    or bytes(v.reshape(-1)[:8].tolist()) != resident.hq.MAGIC):
                return None
            values.append(v.reshape(-1))
        banks.append(values)

    entry = entries[state.name]
    aux_values = []
    for g in v9.rows_for(entry.host_pool, state.host_indices):
        s = verified[v9.frame_key(g, g.slots[0])]
        if s.representation != ('int4' if g.code else 'raw_exact') or not s.value.is_pinned():
            return None
        if g.code and bytes(s.value.view(torch.uint8).reshape(-1)[:8].tolist()) != resident.hq.MAGIC:
            return None
        aux_values.append(s)
    if len(aux_values) < 2:
        return None
    return banks, entry, aux_values


def stage(tree, req, prop):
    if (req.cache_request_handle != prop.attempt or req.best_match_node != prop.anchor
            or req.host_hit_length + len(req.prefix_indices) != prop.tokens):
        return None
    transfers = _sources(tree, req, prop.anchor, prop.tokens)
    if transfers is None:
        return None
    restore = tree.cache_controller.l2_transfer_engine.rev9_restore
    ticket, status = _get_ticket(restore, tree, req, prop)
    if status == 1:
        return PENDING
    if status != 0 or ticket is None:
        return None
    data = ticket.future.result()
    kv, state = transfers
    layout = _layout(tree, kv, state, data)
    if layout is None:
        return None  # Native fallback still owns the intact, verified ticket.
    banks, state_entry, state_values = layout
    frames = resident.HOST_FRAME_ARENA[:, :len(banks[0])]
    layers = resident.get_layers(tree.token_to_kv_pool_allocator.get_kvcache())
    component = next(c for c in tree._components_tuple if c.component_type == ComponentType.MAMBA)
    prep = component.prepare_load_back(prop.anchor, req=req)
    try:
        pool = tree.req_to_token_pool
        dst = pool.translate_mamba_indices(req.kv.mamba_pool_idx.reshape(1)).to(torch.int64)
        groups = v9.rows_for(state_entry.host_pool, state.host_indices, state_entry.device_pool, dst)
        assert len(groups) == len(state_values) and dst.numel() == 1
        assert restore.pending.pop(ticket.key) is ticket
    except BaseException:
        component.finalize_load_back(req, prep, False)
        raise
    start = time.perf_counter()
    data.plan.context = dict(rid=req.rid, attempt_id=prop.attempt.attempt_id, anchor=prop.anchor)
    try:
        data.plan.begin_dma()
        for side, bank in enumerate(banks):
            for page, source in enumerate(bank):
                frames[side, page].copy_(source, non_blocking=True)
        state_bytes = 0
        for group, src in zip(groups, state_values):
            batch = src.value.reshape(1, -1).to(dst.device, non_blocking=True)
            state_bytes += batch.nbytes
            restore._rev15_repr[batch.data_ptr()] = src.representation
            try:
                for layer in range(len(group.layers)):
                    restore.scatter(group, group.first_layer + layer, [batch])
            finally:
                restore._rev15_repr.pop(batch.data_ptr(), None)
            del batch
        done = v9.event()
        done.synchronize()
        data.plan.complete_dma(done)
    except BaseException as exc:
        if data.plan.started and not data.plan.done:
            data.plan.quarantine_dma(exc)
        raise  # Quarantine the original receipt and state destination if DMA is uncertain.
    data.clear()
    data.guard.finalize()
    restore.release(tree, ticket)
    component.finalize_load_back(req, prep, True)
    resident.write('host_packed_authenticated', rid=req.rid, generation=prop.attempt.attempt_id,
                   node=int(prop.anchor), endpoint_tokens=prop.tokens, full_pages=len(banks[0]),
                   original_device_tokens=len(req.prefix_indices), original_host_tokens=req.host_hit_length,
                   frame_bytes=frames.nbytes, state_transfer_bytes=state_bytes,
                   state_physical_slot=dst.item(), cuda_fenced_ms=(time.perf_counter()-start)*1000)
    # Host credit was released at the completed event. The paid arena has sole
    # ownership of every packed byte until the descriptor is unbound.
    return dict(endpoint_tokens=prop.tokens, frames=frames, layers=layers, release=torch.cuda.synchronize)
