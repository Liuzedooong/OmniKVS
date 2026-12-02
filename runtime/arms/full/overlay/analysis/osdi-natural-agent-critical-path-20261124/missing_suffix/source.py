"""Select and verify a continuous native Host chain after the Device prefix."""
from dataclasses import dataclass
from os import environ

from missing_suffix.geometry import FRAME_BYTES, PAGE, Shape

ROOT_HOST_MODE = environ.get('OSDI_ROOT_HOST_ADMISSION', "stock")
if ROOT_HOST_MODE not in ("stock", "offset-zero"):
    raise ValueError("invalid root Host admission mode")


@dataclass(frozen=True)
class Proposal:
    shape: Shape
    device_node: int
    anchor: int
    attempt: object
    anchor_hash: object
    host_nodes: tuple
    host_slots: tuple
    state_slot: int



def device_ancestry(core, node, head):
    if core.is_root(node):
        return [] if head == 0 else None
    if head <= 0:
        return None
    chain = [*core.get_prefix_hash_values(node), *core.get_hash_values(node)]
    return chain if len(chain) == head // PAGE else None


def select(tree, req, component, *, transfers=None):
    core = tree.tree_core
    anchor, node = req.best_match_node, req.last_node
    attempt = req.cache_request_handle
    head, missing = len(req.prefix_indices), int(req.host_hit_length)
    if head == 0 and ROOT_HOST_MODE == "stock":
        return None
    end = head + missing
    if (not attempt or attempt.rid != req.rid or tree.page_size != PAGE or
            tree.is_chunk_cache() or tree.supports_swa() or core.is_root(anchor) or
            not core.component_has_host_value_only(anchor, component)):
        return None
    try:
        shape = Shape(head, missing, len(req.full_untruncated_fill_ids) - end)
    except ValueError:
        return None
    kv, aux = core.build_load_back_spec(anchor) if transfers is None else transfers
    if (set(aux) != {component} or kv.host_indices is None or len(kv.host_indices) != missing or
            not kv.nodes_to_load or kv.nodes_to_load[-1] != anchor):
        return None
    head_hashes = device_ancestry(core, node, shape.head)
    if head_hashes is None:
        return None
    for current in kv.nodes_to_load:
        own_hashes = core.get_hash_values(current)
        if not own_hashes or core.get_prefix_hash_values(current) != head_hashes:
            return None
        head_hashes.extend(own_hashes)
    if len(head_hashes) != shape.endpoint // PAGE:
        return None
    state, = aux[component] if len(aux[component]) == 1 else (None,)
    if (state is None or tuple(state.nodes_to_load or ()) != (anchor,) or
            state.host_indices is None or len(state.host_indices) != 1):
        return None
    indices = tuple(kv.host_indices.tolist())
    if (len(set(indices)) != missing or
            any(base < 0 or base % PAGE or indices[i:i+PAGE] != tuple(range(base, base+PAGE))
                for i, base in zip(range(0, missing, PAGE), indices[::PAGE], strict=True))):
        return None
    digest = core.get_last_hash_value(anchor)
    if not digest or head_hashes[-1] != digest:
        return None
    return Proposal(shape, node, anchor, attempt, digest, tuple(kv.nodes_to_load), indices,
                    int(state.host_indices[0])), kv, state


def verified_values(v9, tree, kv, state, verified):
    entries = tree.cache_controller.mem_pool_host.entry_map
    kv_groups = tuple(v9.rows_for(entries[kv.name].host_pool, kv.host_indices))
    state_entry = entries[state.name]
    state_groups = tuple(v9.rows_for(state_entry.host_pool, state.host_indices))
    if len(kv_groups) != 2 or len(state_groups) < 2:
        return None
    expected = {v9.frame_key(group, slot) for group in (*kv_groups, *state_groups) for slot in group.slots}
    if expected != verified.keys():
        return None  # No full-mirror frames, sidecars or stale plan may enter.
    pairs = []
    for group in kv_groups:
        values = []
        for slot in group.slots:
            frame = verified[v9.frame_key(group, slot)]
            tensor = frame.value
            if (frame.representation != 'int4' or tensor.element_size() != 1 or not tensor.is_contiguous() or
                    not tensor.is_pinned() or tensor.nbytes != FRAME_BYTES or
                    bytes(tensor.reshape(-1)[:8].tolist()) != b'HICHQ4\0\0'):
                return None
            values.append(tensor.reshape(-1))
        pairs.append(tuple(values))
    aux = tuple(verified[v9.frame_key(group, group.slots[0])] for group in state_groups)
    for group, value in zip(state_groups, aux, strict=True):
        tensor = value.value
        if (value.representation != ('int4' if group.code else 'raw_exact') or
                not tensor.is_pinned() or not tensor.is_contiguous()):
            return None
        if group.code and bytes(tensor.reshape(-1)[:8].tolist()) != b'HICHQ4\0\0':
            return None
    return tuple(pairs), state_entry, aux


def host_alias(pointer):
    from cuda.bindings import driver

    code, alias = driver.cuMemHostGetDevicePointer(pointer, 0)
    return int(alias) if not int(code) and int(alias) else None


def mapped_addresses(frames, alias_of):
    """Resolve aliased storage once, with an offset and bounds check per frame."""
    aliases = {}
    result = []
    for bank in frames:
        addresses = []
        for tensor in bank:
            storage = tensor.untyped_storage()
            base = storage.data_ptr()
            if base not in aliases:
                aliases[base] = alias_of(base)
            offset = tensor.data_ptr() - base
            if not aliases[base] or offset < 0 or offset + tensor.nbytes > storage.nbytes():
                return None
            addresses.append(aliases[base] + offset)
        result.append(addresses)
    return result
