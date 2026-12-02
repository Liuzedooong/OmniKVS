"""Agree on an exact joint SSD endpoint before either cache shard starts NIXL."""
import hashlib


def identity(operation):
    h = operation.handle
    return (h.rid, h.attempt_id, operation.storage_start)


def allocate_host_prefix(tree, operation, wanted):
    """Only drive logical eviction if both ranks see the same pressure."""
    from tp2_storage import _votes

    pool = tree.cache_controller.mem_pool_host
    scope = identity(operation), wanted
    least, greatest = _votes(tree, "ssd_host_free_before_reclaim", scope, pool.available_size())
    if least < wanted and least == greatest:
        tree.evict_host(wanted)
        least, _ = _votes(tree, "ssd_host_free_after_reclaim", scope, pool.available_size())
    # Uneven releases can leave different local free space. Reuse the
    # intersection, preserving the original page-aligned shorter-hit route.
    allocated = min(wanted, least // tree.page_size * tree.page_size)
    indices = pool.alloc(allocated) if allocated >= tree.prefetch_threshold else None
    return allocated, indices


def agree_checkpoint(tree, operation, info, allocated, select_local):
    from tp2_storage import _votes
    key=identity(operation)
    cap=_votes(tree,"ssd_allocated_prefix",key,allocated)[0]
    while cap >= tree.prefetch_threshold and cap > 0:
        error = None
        try:
            local = select_local(tree, operation, info, cap)
            if not (0 <= local <= cap) or local % tree.page_size:
                raise ValueError("invalid local SSD checkpoint")
        except Exception as exc:
            local, error = -1, exc
        if _votes(tree, "ssd_checkpoint_health", (key, cap), int(error is None))[0] == 0:
            raise RuntimeError("SSD checkpoint verification failed on a TP rank") from error
        common=_votes(tree,"ssd_checkpoint_bound",(key,cap),local)[0]
        if common==cap:
            from tp2_storage import uniform
            sequence=operation.hash_value[:common//tree.page_size]
            import json
            digest=hashlib.sha256(json.dumps(sequence,separators=(",",":")).encode()).hexdigest()
            uniform(tree,"ssd_checkpoint_chain",(key,cap,digest),True)
            return cap
        cap=common
    return 0


def allocate_aux(tree, operation, info, length):
    from tp2_storage import unanimous
    transfers=[x for group in info.comp_xfers.values() for x in group if x.host_indices is None and not x.indices_from_pool]
    from tp2_storage import worst_status
    error = None
    try:
        success = tree._alloc_prefetch_aux_staging(info, length)
    except Exception as exc:
        success, error = False, exc
    status = worst_status(tree, "ssd_aux_staged", (identity(operation), length),
                          2 if error is not None else 0 if success else 1)
    if status == 0:
        return True
    if any(t.host_indices is not None for t in transfers):
        # The release queue holds transfers; retain their tensor references in copies.
        import copy
        taken=[copy.copy(x) for x in transfers if x.host_indices is not None]
        tree.cache_controller.append_host_mem_release(extra_pools=taken)
        for x in transfers:
            x.host_indices=None
    if status == 2:
        raise RuntimeError("SSD aux staging failed on a TP rank") from error
    return False


def transform_tree(source):
    def once(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError("SSD checkpoint adapter anchor drift: "+old)
        source=source.replace(old,new,1)
    once("for operation in _drain_queue(cc.prefetch_hit_queue, n_storage_hit):\n                request = operation.handle",
         "for operation in _drain_queue(cc.prefetch_hit_queue, n_storage_hit):\n"
         "                from tp2_checkpoint import identity\n"
         "                request = operation.handle\n"
         "                verdict=(identity(operation),operation.storage_hit_count,request in self.ongoing_prefetch,operation.is_terminated())\n"
         "                _tp_storage.uniform(self,'ssd_hit_dispatch',verdict,True)")
    once("""            alloc_len = hit_tokens
            host_indices = cc.mem_pool_host.alloc(alloc_len)
            if host_indices is None:
                self.evict_host(alloc_len)
                host_indices = cc.mem_pool_host.alloc(alloc_len)
            if host_indices is None and not buffer_mode:
                # Memory-pressure fallback: a shorter page-aligned prefix.
                # (Cache mode only — buffer mode parks for the full hit.)
                available_size = cc.mem_pool_host.available_size()
                alloc_len = min(
                    hit_tokens,
                    available_size - (available_size % self.page_size),
                )
                if alloc_len >= self.prefetch_threshold:
                    host_indices = cc.mem_pool_host.alloc(alloc_len)
""", """            if buffer_mode:
                alloc_len = hit_tokens
                host_indices = cc.mem_pool_host.alloc(alloc_len)
                if host_indices is None:
                    self.evict_host(alloc_len)
                    host_indices = cc.mem_pool_host.alloc(alloc_len)
            else:
                from tp2_checkpoint import allocate_host_prefix
                alloc_len, host_indices = allocate_host_prefix(self, operation, hit_tokens)
""")
    once("            if host_indices is not None and not buffer_mode:\n                # Select before",
         "            if not buffer_mode:\n                # Select before")
    once("selected = select_checkpoint(self, operation, info, alloc_len)",
         "from tp2_checkpoint import agree_checkpoint\n                selected = agree_checkpoint(self, operation, info, alloc_len if host_indices is not None else 0, select_checkpoint)")
    once("if selected < self.prefetch_threshold:\n                    cc.append_host_mem_release(host_indices=host_indices)",
         "if selected < self.prefetch_threshold:\n                    if host_indices is not None:\n                        cc.append_host_mem_release(host_indices=host_indices)")
    once("            if not self._alloc_prefetch_aux_staging(info, aux_hit_tokens):",
         "            from tp2_checkpoint import allocate_aux\n            if not allocate_aux(self, operation, info, aux_hit_tokens):")
    return source


def transform_selector(source):
    start=source.index("        if tree.tp_world_size != 1 or tree.pp_size != 1:")
    end=source.index("        if operation.sidecar_hash_values",start)
    return source[:start]+'''        if tree.tp_world_size != 2 or tree.pp_size != 1:
            raise ValueError("TP2 checkpoint requires two tensor shards and PP1")
'''+source[end:]
