"""Give the native write-through path an existing, protected prefill boundary."""

from functools import wraps


def backup_existing_path(tree, node, action_type, state_component):
    _, transfers = tree.tree_core.build_backup_spec(node)
    if not transfers.get(state_component):
        return 0, 0
    chain = []
    current = node
    while not tree.is_root(current) and not tree.is_backuped(current):
        if tree.tree_core.is_full_device_evicted(current):
            return 0, 0
        chain.append(current)
        parent, *_ = tree.tree_core._binding.rev15_conflict_node(current)
        if parent is None:
            return 0, 0
        current = parent
    submitted = 0
    for part in reversed(chain):
        tree._apply_cache_action(action_type(node_ids=[part]))
        if not tree.is_backuped(part):
            break
        submitted += 1
    return submitted, len(chain)


def install(emit):
    from sglang.srt.managers.schedule_batch import FINISH_ABORT
    from sglang.srt.mem_cache.unified_radix_cache import BackupKV, ComponentType, UnifiedRadixCache

    original = UnifiedRadixCache.insert_req

    @wraps(original)
    def finish(tree, req, *, up_to, **kwargs):
        # The caller still owns the native last-node receipt until insert_req returns.
        boundary = req.kv.cache_protected_len
        complete = (
            not tree.disable and tree.enable_mamba_extra_buffer
            and not isinstance(req.finished_reason, FINISH_ABORT) and req.finished()
            and req.kv.mamba_last_track_seqlen is None
            and boundary >= tree.page_size and boundary % tree.page_size == 0
            and boundary <= min(up_to, len(req.origin_input_ids))
            and tree.cache_controller is not None
            and tree.cache_controller.write_policy == "write_through"
            and tree.buffer_pipeline is None and tree.linker is None
            and req.last_node is not None and not tree.is_root(req.last_node)
            and not tree.is_backuped(req.last_node)
        )
        result = original(tree, req, up_to=up_to, **kwargs)
        if complete:
            nodes, size = backup_existing_path(tree, req.last_node, BackupKV, ComponentType.MAMBA)
            emit("osdi_finish_checkpoint_backup", rid=req.rid, node=int(req.last_node),
                 protected_tokens=boundary, submitted_nodes=nodes, requested_nodes=size)
        return result

    UnifiedRadixCache.insert_req = finish
    emit("osdi_finish_checkpoint_backup_installed")
