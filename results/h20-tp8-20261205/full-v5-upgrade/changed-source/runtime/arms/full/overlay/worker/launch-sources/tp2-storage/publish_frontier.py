"""Protect one known native insert endpoint across its many BackupKV barriers."""
from __future__ import annotations

from collections import OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
import os
from time import monotonic
from weakref import WeakKeyDictionary

from publish_order import Part, describe, limit_components, _mask


@dataclass
class InsertFrontier:
    tree: object
    key: object
    prompt_end: int = 0
    identity: dict | None = None
    actions: int = 0
    skipped: int = 0
    rejected_prefix: tuple = ()


@dataclass
class Debt:
    digest: str
    state: bool
    started: float


@dataclass
class Background:
    pending: dict = field(default_factory=OrderedDict)
    retry_after: float = 0


def ancestor_mask(parts, free, target, page, page_bytes, end_state_bytes):
    """Budget remaining unvisited KV pages and one real terminal checkpoint first."""
    if not parts or parts[-1].depth > target or any(p.depth % page for p in parts):
        return None
    remaining = (target - parts[-1].depth) // page * page_bytes
    terminal_in_action = parts[-1].depth == target
    if terminal_in_action and not parts[-1].state_bytes:
        return None
    terminal = parts[-1].state_bytes if terminal_in_action else end_state_bytes
    allowance = free - sum(p.kv_bytes for p in parts) - remaining - terminal
    if allowance < 0:
        return None
    skipped = set()
    for p in (parts[:-1] if terminal_in_action else parts):
        if p.state_bytes > allowance:
            skipped.add(p.node)
        else:
            allowance -= p.state_bytes
    return skipped, remaining + terminal


def install(emit, mode=None):
    import tp2_storage as tp
    mode = mode or os.environ.get('OSDI_PUBLISH_FRONTIER', 'off')
    if mode == 'off':
        return False
    if mode not in ('serial', 'frontier'):
        raise ValueError('invalid OSDI_PUBLISH_FRONTIER')
    from placement_policy_observer import current_action_context
    from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore
    from sglang.srt.mem_cache.unified_radix_cache import BackupKV, ComponentType, UnifiedRadixCache
    from sglang.srt.mem_cache.utils import get_storage_hash_str
    cache = UnifiedRadixCache
    if getattr(cache, '_osdi_publish_frontier', None) or getattr(cache, '_osdi_publish_order', None) not in (None, 'observe'):
        raise RuntimeError('only one mutating publication policy is supported')
    original = cache._execute_and_commit_kv_backup
    original_poll = cache.writing_check
    original_insert = cache.insert
    original_reset = cache.reset
    mamba = ComponentType.MAMBA
    active = ContextVar('native_insert_frontier', default=None)
    groups = WeakKeyDictionary()
    unit_cost = WeakKeyDictionary()
    from full_v5_policy import BoundaryStates
    boundaries = BoundaryStates(tp, get_storage_hash_str, mamba, emit)
    RustUnifiedTreeCore.build_backup_spec = boundaries.wrap_spec(RustUnifiedTreeCore.build_backup_spec)

    @wraps(original_insert)
    def insert(tree, params, *args, **kwargs):
        receipt = boundaries.register(tree, params)
        try:
            return frontier_insert(tree, params, *args, **kwargs)
        finally:
            boundaries.finish(tree, receipt)

    @wraps(original_insert)
    def frontier_insert(tree, params, *args, **kwargs):
        if (params.key is None or params.chunked or params.mamba_value is None
                or params.key.is_bigram or not len(params.key)
                or (tree.tp_world_size != 1 and not (mode == 'serial' and tp.active(tree)))):
            return original_insert(tree, params, *args, **kwargs)
        ctx = InsertFrontier(tree, params.key, prompt_end=getattr(params, "_full_v5_prompt_end", 0))
        token = active.set(ctx)
        try:
            return original_insert(tree, params, *args, **kwargs)
        finally:
            active.reset(token)
            if ctx.actions:
                emit('osdi_frontier_insert_end', mode=mode, depth=len(params.key), actions=ctx.actions,
                     deferred_component_count=ctx.skipped, actual_terminal_value=True)

    def debt(tree, parts, omitted):
        from eviction_safe_spill import retain
        group=groups.setdefault(tree, Background())
        now=monotonic()
        for p in parts:
            if p.node not in omitted:
                continue
            digest=tree.get_last_hash_value(p.node)
            if tp.active(tree) and mode == 'serial':
                if not digest:
                    raise RuntimeError('publication debt lacks a stable endpoint')
                retain(tree, group, p.node, Debt(digest, bool(p.state_bytes), now), emit)
                tree._osdi_frontier_rescue = lambda: rescue(tree)
                continue
            if digest:
                old=group.pending.get(p.node)
                if old is None:
                    group.pending[p.node]=Debt(digest, bool(p.state_bytes), now)
                elif old.digest==digest:
                    old.state |= bool(p.state_bytes)
                else:
                    emit('osdi_frontier_debt_lost',node=p.node,reason='replaced_identity')
                    group.pending[p.node]=Debt(digest,bool(p.state_bytes),now)
            else:
                emit('osdi_frontier_debt_lost',node=p.node,reason='missing_identity')

    @wraps(original)
    def backup(tree, action, write_back=False):
        ctx=active.get()
        nodes=list(action.node_ids)
        if (write_back or ctx is None or ctx.tree is not tree or not nodes or tree.linker is not None
                or tree.buffer_pipeline is not None or tree.sidecar_pool_specs or not isinstance(tree.tree_core,RustUnifiedTreeCore)
                or tree.cache_controller.write_policy!='write_through' or not isinstance(action,BackupKV)):
            return original(tree, action, write_back=write_back)
        engine=tree.cache_controller.l2_transfer_engine.rev9_backup
        admission=getattr(engine,'admission',None)
        if admission is None:
            from rev15_admission import Admission
            admission=engine.admission=Admission(engine.v9,engine.config,engine.pool,engine)
        if admission.config.mode!='GG':
            return original(tree,action,write_back=write_back)
        if ctx.identity is None:
            hashes=get_storage_hash_str(ctx.key,page_size=tree.page_size)
            if not isinstance(hashes,list) or len(hashes)*tree.page_size!=len(ctx.key):
                return original(tree,action,write_back=write_back)
            ctx.identity={key:i*tree.page_size for i,key in enumerate(hashes,1)}
        if ctx.rejected_prefix and tp.active(tree) and mode == 'serial':
            # Rust offers the failed prefix again with each additional node
            # within the same insert. Only certify the new destinations; the
            # ordinary background actor checks real resources again on retry.
            eligible = False
            if tuple(nodes[:len(ctx.rejected_prefix)]) == ctx.rejected_prefix:
                group = groups[tree]
                try:
                    keys = {n: tree.get_last_hash_value(n) for n in nodes}
                    depths = {n: ctx.identity[keys[n]] for n in nodes}
                    new_nodes = [n for n in nodes if n not in group.pending]
                    unchanged = all(group.pending[n].digest == keys[n] for n in nodes if n in group.pending)
                    new_parts = describe(tree, new_nodes, admission, depths) if new_nodes else ()
                    eligible = (unchanged and new_parts is not None
                                and len(new_parts) == len(new_nodes)
                                and list(depths.values()) == sorted(set(depths.values())))
                    if eligible:
                        omitted = set()
                        for p in new_parts:
                            frames = tree.tree_core._binding.rev15_pending_host_frames(p.node)
                            if frames is None:
                                eligible = False
                                break
                            if ((p.kv_bytes and frames[0] is None)
                                    or (p.state_bytes and frames[1] is None)):
                                omitted.add(p.node)
                except (KeyError, ValueError, StopIteration):
                    eligible = False
            scope = (len(ctx.key), ctx.actions)
            if tp.unanimous(tree, "serial_capacity_suffix_ready", scope, eligible):
                tp.uniform(tree, "serial_capacity_suffix_identity",
                           ([(depths[n], keys[n]) for n in nodes],
                            [(p.depth, bool(p.state_bytes), p.node in omitted) for p in new_parts]), True)
                debt(tree, new_parts, omitted)
                ctx.actions += 1
                emit("osdi_frontier_debt_capacity_suffix", action_nodes=len(nodes),
                     deferred_nodes=len(omitted), deepest_tokens=depths[nodes[-1]])
                return 0
        try:
            depths={n:ctx.identity[tree.get_last_hash_value(n)] for n in nodes}
            if list(depths.values())!=sorted(set(depths.values())):
                return original(tree,action,write_back=write_back)
            parts=describe(tree,nodes,admission,depths)
            if not parts:
                return original(tree,action,write_back=write_back)
            if tree not in unit_cost:
                group=tree.cache_controller.mem_pool_host
                host=next(e.host_pool for e in group.entry_map.values() if isinstance(e.host_pool,admission.v9.base.OptimizedMambaHost))
                a=admission.pool.alignment
                charged=lambda layout:sum((z+a-1)//a*a for _,_,z in layout)
                unit_cost[tree]=(charged(admission._layout(group.anchor_entry.host_pool,tree.page_size,admission.base_route)),charged(admission._layout(host,1,admission.base_route)))
        except (KeyError,ValueError,StopIteration) as exc:
            emit('osdi_frontier_ineligible',reason=type(exc).__name__,nodes=nodes)
            return original(tree,action,write_back=write_back)
        ctx.actions+=1
        snap=admission.pool.snapshot(); free=snap['free_bytes']; per_page,state_slot=unit_cost[tree]
        planned=ancestor_mask(parts,free,len(ctx.key),tree.page_size,per_page,state_slot)
        skipped,remaining=planned if planned is not None else (set(),None)
        mask=skipped if mode=='frontier' else set()
        ctx.skipped+=len(mask)
        context=current_action_context() or {}
        emit('osdi_frontier_step',mode=mode,insert_key_tokens=len(ctx.key),action_depths=[p.depth for p in parts],
             nodes=nodes,free_bytes=free,all_bytes=sum(p.kv_bytes+p.state_bytes for p in parts),
             prompt_end=ctx.prompt_end,persistent_state_depths=[p.depth for p in parts if p.state_bytes],
             persistent_state_policy='request_prompt_boundaries',
             suffix_and_terminal_bytes=remaining,skipped_state_nodes=sorted(mask),producer_rid=context.get('producer_rid'),observer_action_id=context.get('action_id'))
        admission.round3_capacity_refused = False
        if mask:
            token=_mask.set((tree.tree_core,frozenset(mask)))
            try:
                result=original(tree,action,write_back=write_back)
            finally:
                _mask.reset(token)
        else:
            result=original(tree,action,write_back=write_back)
        # Includes refused parent-before-child partial submissions in both arms.
        # Verify destinations via the native index, then defer only operators
        # still missing. Pending transfers may own their destinations already.
        pending=set()
        for p in parts:
            frames=tree.tree_core._binding.rev15_pending_host_frames(p.node)
            if frames is not None and ((p.kv_bytes and frames[0] is None) or (p.state_bytes and frames[1] is None)):
                pending.add(p.node)
        if tp.active(tree):
            tp.uniform(tree, "serial_publish_pending",
                       [p.depth for p in parts if p.node in pending], True)
        if pending:
            debt(tree,parts,pending)
            if tp.active(tree) and tree in groups:
                tree._osdi_serial_debt_pending = groups[tree].pending
            if (tp.active(tree) and mode == 'serial' and pending == set(nodes)
                    and admission.round3_capacity_refused):
                ctx.rejected_prefix = tuple(nodes)
        return result

    def rescue(tree):
        if active.get() is not None or getattr(tree, '_osdi_spill_rescuing', False):
            return
        tree._osdi_spill_rescuing = True
        try:
            # Never block on allocation or SSD. An outstanding Host transfer
            # survives this reclaim attempt and wakes the normal ACK actor.
            original_poll(tree)
            tp.serial_publication_poll(tree, groups.get(tree), None, original, BackupKV,
                                       mamba, emit, monotonic, safe_spill=True, urgent=True)
            tree.cache_controller.start_writing()
        finally:
            tree._osdi_spill_rescuing = False

    @wraps(original_reset)
    def reset(tree, *args, **kwargs):
        if getattr(tree, '_osdi_spill_pins', None):
            raise RuntimeError('drain protected publication debt before resetting cache')
        result = original_reset(tree, *args, **kwargs)
        boundaries.reset(tree.tree_core)
        return result

    @wraps(original_poll)
    def poll(tree,*args,**kwargs):
        result=original_poll(tree,*args,**kwargs)
        group=groups.get(tree)
        writeback = kwargs.get('write_back', args[0] if args else False)
        if tp.active(tree) and mode == 'serial' and not writeback:
            tp.serial_publication_poll(tree, group, active.get(), original, BackupKV, mamba, emit, monotonic, safe_spill=True)
            return result
        if not group or not group.pending or active.get() is not None or writeback:
            return result
        now=monotonic()
        if now<group.retry_after:
            return result
        # Bounded overhead on a refused allocation. No synchronous flush,
        # timeout commitment, additional source pin or hidden staging reserve.
        group.retry_after=now+.010
        while group.pending:
            n,item=next(iter(group.pending.items()))
            if now-item.started>30:
                emit('osdi_frontier_debt_lost',node=n,reason='expired');del group.pending[n];continue
            if n in tree.ongoing_write_through:
                break
            try:
                digest=tree.get_last_hash_value(n)
                frames=tree.tree_core._binding.rev15_pending_host_frames(n)
                parent=tree.tree_core._binding.rev15_conflict_node(n)[0]
            except KeyError:
                digest,frames,parent=None,None,None
            if digest!=item.digest or frames is None or parent is None:
                emit('osdi_frontier_debt_lost',node=n,reason='identity_lost');del group.pending[n];continue
            kv,state=frames
            if kv is not None and (state is not None or not item.state):
                del group.pending[n];continue
            if not tree.is_root(parent) and not tree.is_backuped(parent):
                emit('osdi_frontier_debt_lost',node=n,reason='unbacked_parent');del group.pending[n];continue
            if kv is None and tree.tree_core.is_full_device_evicted(n):
                emit('osdi_frontier_debt_lost',node=n,reason='device_kv_lost');del group.pending[n];continue
            device,transfers=tree.tree_core.build_backup_spec(n)
            if (kv is None and not len(device)) or (state is None and item.state and not transfers.get(mamba)):
                emit('osdi_frontier_debt_lost',node=n,reason='device_source_lost');del group.pending[n];continue
            original(tree,BackupKV(node_ids=[n]),write_back=False)
            if n not in tree.ongoing_write_through:
                break
            # Keep this entry until its actual native ack. A later poll may
            # batch further independent submissions after that ownership ends.
            break
        if not group.pending:
            emit('osdi_frontier_debt_empty',mode=mode)
        return result

    if mode=='frontier':
        RustUnifiedTreeCore.build_backup_spec=limit_components(RustUnifiedTreeCore.build_backup_spec,mamba)
    cache.insert=insert
    cache.reset=reset
    cache._execute_and_commit_kv_backup=backup
    cache.writing_check=poll
    cache._osdi_publish_frontier=mode
    emit('osdi_frontier_installed',mode=mode)
    return True
