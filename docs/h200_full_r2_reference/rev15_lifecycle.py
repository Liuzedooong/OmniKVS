"""Frame-scoped raw/encoded ownership for Rev15 capture and restore.

This module only manages ownership; it never mutates the native radix tree or
launches CUDA. Scheduler integration must pin the appropriate native Host
nodes, verify full ticket coverage, and fence SSD operations before releasing
Device receipts or publishing the native ACK. A frame key identifies the
actual Host destination and component, not merely a request or tree node.
"""
from dataclasses import dataclass
from enum import Enum
from threading import RLock

_native_state_factory=None


def pending_backup_exact_conflict(tree,nodes):
    """Check candidate publish nodes, freshly, against native ACK ownership.

    This alone does not establish memory independence: a caller must separately
    check the allocated Host frames against every not-final backup frame.
    """
    try:
        candidates=set(nodes)
        if not candidates or None in candidates:return True,'unknown_action_nodes'
        pending=getattr(tree,'ongoing_write_through',None)
        if not isinstance(pending,dict):return True,'unknown_native_write_state'
        owned=set()
        for item in pending.values():owned.update([item.node_id,*item.publish_node_ids])
        if candidates & owned:return True,'same_pending_publish_node'
        getter=tree.tree_core._binding.rev15_conflict_node
        for node in candidates:
            snap=getter(node)
            if not isinstance(snap,tuple) or len(snap)!=6:return True,'unknown_native_node_snapshot'
            if snap[5] is not None:return True,'native_pending_publish_node'
        return False,None
    except Exception:return True,'unknown_native_node_snapshot'


def admission_conflict(tree,nodes):
    """Classify this candidate action before native allocation or DMA.

    True means defer only this action. False establishes node-path separation
    from *currently tracked* I/O, not physical frame exclusivity: callers
    must additionally validate actual allocated frame identities and their
    rollback/ownership protocol before enabling writes.
    """
    if _native_state_factory is None:return True,'lifecycle_not_installed'
    try:
        nodes=set(nodes)
        if not nodes or None in nodes:return True,'unknown_action_nodes'
        coordinator=_native_state_factory(tree)
        conflict,reason=pending_backup_exact_conflict(tree,nodes)
        if conflict:return True,reason
        return coordinator._prior_io_conflicts(None,nodes)
    except Exception:return True,'unknown_action_dependency'


class NotReady(RuntimeError):
    """Requested frame exists but its complete source is not yet safe."""


class UnknownFrame(RuntimeError):
    """No ownership record exists; caller must independently prove it is sealed."""


class FailedTicket(RuntimeError):
    pass


class Phase(Enum):
    CAPTURING='capturing'
    RAW_READY='raw_ready'
    SEALED='sealed'
    FAILED='failed'


@dataclass(frozen=True)
class FrameSpec:
    key: object
    generation: int
    component: str
    pool: object
    lease: object
    raw: object
    sealed: object
    raw_bytes: int
    metadata: object = None


@dataclass
class _Frame:
    spec: FrameSpec
    raw_ready: bool = False
    owner_released: bool = False
    readers: int = 0


@dataclass
class _Ticket:
    ticket_id: object
    frames: dict
    phase: Phase = Phase.CAPTURING
    error: object = None


class ReadLease:
    """A retained pinned allocation; release only after async H2D quiesces."""
    def __init__(self, registry, ticket_id, key, generation, source, value, metadata, pool_ref=None):
        self._registry=registry;self.ticket_id=ticket_id;self.key=key
        self.generation=generation;self.source=source;self.value=value
        self.metadata=metadata;self._pool_ref=pool_ref;self._released=False;self._dma_started=False;self._quarantined=False

    def begin_dma(self):
        if self._released or self._dma_started:raise RuntimeError('reader cannot start DMA')
        self._dma_started=True

    def release_after(self, completion):
        """Prove all H2D reads complete; missing or failed proof quarantines raw."""
        if not self._dma_started:raise RuntimeError('DMA was not marked started')
        if completion is None or not callable(getattr(completion,'query',None)) or not callable(getattr(completion,'synchronize',None)):
            raise ValueError('a queryable H2D completion event is required')
        try:
            ready=completion.query()
        except BaseException as exc:
            self._registry._quarantine_reader(self,exc)
            raise
        if not ready:raise NotReady('H2D reader not complete')
        try:completion.synchronize()
        except BaseException as exc:
            self._registry._quarantine_reader(self,exc)
            raise
        self._registry._release_reader(self)

    def release_without_dma(self):
        """Only before any H2D enqueue, such as an abandoned admission."""
        if self._dma_started:raise RuntimeError('cannot abandon a DMA-started reader')
        self._registry._release_reader(self)

    def quarantine(self, error):
        """For failed enqueue/unknown DMA state; never silently reuse memory."""
        self._registry._quarantine_reader(self,error)


class Registry:
    """Atomic ticket ownership; scheduler and codec workers share one lock.

    The registry takes ownership of one reference to each raw lease at
    begin_ticket. Encoding must hold a separate pool reference while it reads.
    Readers require a completely captured ticket. A verified frame can then use
    its sealed destination before the final ticket ACK.
    """
    COMPONENTS=frozenset(('k','v','temporal','conv'))
    def __init__(self):
        self._lock=RLock();self._tickets={};self._current={};self._generation={}

    def next_generation(self,key):
        with self._lock:
            if key in self._current:raise NotReady('Host destination still live')
            return self._generation.get(key,-1)+1

    def begin_ticket(self,ticket_id,specs):
        specs=tuple(specs)
        if not specs:raise ValueError('empty ticket')
        with self._lock:
            if ticket_id in self._tickets:raise ValueError('duplicate ticket')
            keys=set();leases=set()
            for spec in specs:
                if not isinstance(spec,FrameSpec) or spec.component not in self.COMPONENTS:
                    raise ValueError('invalid frame spec')
                if type(spec.generation) is not int or spec.generation<0 or type(spec.raw_bytes) is not int or spec.raw_bytes<=0:
                    raise ValueError('invalid generation or size')
                if spec.raw is None or spec.sealed is None or spec.lease is None or spec.pool is None:
                    raise ValueError('missing frame buffer or allocation')
                if not callable(getattr(spec.pool,'retain',None)) or not callable(getattr(spec.pool,'release',None)) or not callable(getattr(spec.pool,'quarantine',None)):
                    raise TypeError('pool must implement retain/release/quarantine')
                if spec.key in keys or spec.key in self._current:raise ValueError('duplicate or still-live Host destination')
                if spec.generation<=self._generation.get(spec.key,-1):raise ValueError('stale Host generation')
                identity=(id(spec.pool),spec.lease)
                if identity in leases:raise ValueError('two frames cannot own the same lease')
                keys.add(spec.key);leases.add(identity)
            ticket=_Ticket(ticket_id,{s.key:_Frame(s) for s in specs})
            self._tickets[ticket_id]=ticket
            for s in specs:self._current[s.key]=ticket_id;self._generation[s.key]=s.generation

    def mark_raw_ready(self,ticket_id,key,generation,completion):
        if completion is None or not callable(getattr(completion,'query',None)) or not callable(getattr(completion,'synchronize',None)):
            raise ValueError('queryable D2H completion event required')
        if not completion.query():raise NotReady('D2H capture not complete')
        # query alone must not turn a CUDA failure into a completed capture.
        completion.synchronize()
        with self._lock:
            t,f=self._frame(ticket_id,key,generation)
            if t.phase not in (Phase.CAPTURING,Phase.RAW_READY):raise RuntimeError('ticket cannot accept capture')
            if f.raw_ready:raise RuntimeError('duplicate capture completion')
            f.raw_ready=True
            if all(x.raw_ready for x in t.frames.values()):t.phase=Phase.RAW_READY
            return t.phase==Phase.RAW_READY

    def ticket_keys(self,ticket_id):
        with self._lock:return frozenset(self._tickets[ticket_id].frames)

    def current_keys(self):
        with self._lock:return frozenset(self._current)

    def ticket_raw_ready(self,ticket_id):
        with self._lock:
            t=self._tickets[ticket_id]
            if t.phase==Phase.FAILED:raise FailedTicket(str(t.error))
            return t.phase in (Phase.RAW_READY,Phase.SEALED)

    def acquire_many(self,keys):
        """Acquire all sources atomically; incomplete tickets do not leak raw."""
        keys=tuple(keys)
        if not keys or len(set(keys))!=len(keys):raise ValueError('empty or duplicate frames')
        out=[]
        with self._lock:
            selected=[]
            for key in keys:
                tid=self._current.get(key)
                if tid is None:raise UnknownFrame(repr(key))
                t=self._tickets[tid];f=t.frames[key]
                if t.phase==Phase.FAILED:raise FailedTicket(str(t.error))
                if t.phase==Phase.CAPTURING:raise NotReady('entire ticket not raw ready')
                selected.append((tid,t,f))
            try:
                for tid,t,f in selected:
                    source='sealed' if t.phase==Phase.SEALED or f.owner_released else 'raw'
                    ref=f.spec.pool.retain(f.spec.lease) if source=='raw' else None
                    f.readers+=1
                    out.append(ReadLease(self,tid,f.spec.key,f.spec.generation,source,
                                         f.spec.raw if source=='raw' else f.spec.sealed,f.spec.metadata,ref))
            except BaseException:
                for item in reversed(out):self._release_reader(item)
                raise
        return tuple(out)

    def seal_verified_frame(self, ticket_id, key, generation):
        """Switch new readers atomically. Existing raw readers retain their own leases."""
        with self._lock:
            ticket, frame = self._frame(ticket_id, key, generation)
            if ticket.phase not in (Phase.CAPTURING, Phase.RAW_READY) or not frame.raw_ready:
                raise NotReady('frame capture incomplete or ticket no longer live')
            self._release_owner(frame)

    def seal_ticket(self,ticket_id,verified_keys):
        """Call only after every frame's encoder and CRC operation succeeded."""
        with self._lock:
            t=self._tickets[ticket_id]
            if t.phase!=Phase.RAW_READY:raise RuntimeError('cannot publish incomplete ticket')
            keys=tuple(verified_keys)
            if len(set(keys))!=len(keys) or set(keys)!=set(t.frames):raise ValueError('partial seal or CRC result')
            t.phase=Phase.SEALED
            for f in t.frames.values():
                if not f.owner_released:
                    self._release_owner(f)

    def fail_ticket(self,ticket_id,error,*,dma_quiescent=False):
        """Unknown D2H status quarantines buffers; encode workers hold own refs."""
        if type(dma_quiescent) is not bool:raise ValueError('dma_quiescent must be explicit bool')
        with self._lock:
            t=self._tickets[ticket_id]
            if t.phase in (Phase.SEALED,Phase.FAILED):raise RuntimeError('ticket already final')
            t.phase=Phase.FAILED;t.error=error
            for f in t.frames.values():
                if f.owner_released:
                    continue  # The allocation may already belong to a different ticket.
                if not dma_quiescent:f.spec.pool.quarantine(f.spec.lease,error)
                self._release_owner(f)

    def forget_ticket(self,ticket_id):
        """Scheduler calls after native final ACK and no active frame readers."""
        with self._lock:
            t=self._tickets[ticket_id]
            if t.phase not in (Phase.SEALED,Phase.FAILED) or any(f.readers for f in t.frames.values()):raise NotReady('ticket still live')
            for key in t.frames:
                if self._current.get(key)!=ticket_id:raise RuntimeError('Host destination ownership mismatch')
                del self._current[key]
            del self._tickets[ticket_id]

    def _frame(self,ticket_id,key,generation):
        t=self._tickets[ticket_id];f=t.frames.get(key)
        if f is None or f.spec.generation!=generation:raise ValueError('missing or stale frame generation')
        return t,f

    @staticmethod
    def _release_owner(frame):
        if frame.owner_released:raise RuntimeError('raw owner released twice')
        frame.spec.pool.release(frame.spec.lease);frame.owner_released=True

    def _release_reader(self,item):
        with self._lock:
            if item._released:raise RuntimeError('reader released twice')
            _,f=self._frame(item.ticket_id,item.key,item.generation)
            if f.readers<=0:raise RuntimeError('reader underflow')
            if item.source=='raw':f.spec.pool.release(item._pool_ref)
            f.readers-=1;item._released=True

    def _quarantine_reader(self,item,error):
        with self._lock:
            if item._released:raise RuntimeError('reader released twice')
            _,f=self._frame(item.ticket_id,item.key,item.generation)
            if item.source=='raw':
                f.spec.pool.quarantine(item._pool_ref,error)
                item._quarantined=True
                self._release_reader(item)
            else:
                # Compressed Host frame is protected by the caller's native
                # Host receipt. Keep this reader live until a real completion
                # fence proves that Host memory can be released safely.
                item._quarantined=True


def _node_path(binding,node):
    """Fresh scheduler-thread ABI snapshot; never cache across tree mutation."""
    getter=getattr(binding,'rev15_conflict_node',None)
    if not callable(getter):raise NotReady('production conflict snapshot ABI unavailable')
    reverse=[];seen=set();cursor=node;namespace=None
    while cursor is not None:
        if cursor in seen or len(seen)>=65536:raise RuntimeError('invalid native ancestry')
        seen.add(cursor);parent,tokens,extra,salt,bigram,pending=getter(cursor)
        if type(bigram) is not bool or bigram:raise NotReady('bigram conflict identity not supported')
        if parent is not None:
            current=(extra,salt or None)
            if namespace is not None and namespace!=current:raise RuntimeError('native namespace changed in path')
            namespace=current;reverse.append(tuple(tokens))
        cursor=parent
    return namespace,tuple(x for part in reversed(reverse) for x in part)


def _paths_conflict(binding,left,right,*,suffix=None,namespace=None):
    left_ns,left_tokens=_node_path(binding,left);right_ns,right_tokens=_node_path(binding,right)
    if suffix is not None:
        if namespace is None:raise NotReady('missing prefetch namespace')
        namespace=(namespace[0],namespace[1] or None)
        if left_ns is not None and left_ns!=namespace:raise NotReady('prefetch anchor namespace mismatch')
        left_ns=namespace;left_tokens=left_tokens+tuple(suffix)
    if left_ns is None or right_ns is None:raise NotReady('root namespace is ambiguous')
    if left_ns!=right_ns:return False
    length=min(len(left_tokens),len(right_tokens))
    return left_tokens[:length]==right_tokens[:length]


class ConflictSnapshot:
    def __init__(self, binding):
        self.get_node = binding.rev15_conflict_node
        self.paths = {}

    def path(self, node):
        chain = []
        seen = set()
        cursor = node
        while cursor is not None and cursor not in self.paths:
            if cursor in seen or len(seen) >= 65536:
                raise RuntimeError("invalid native ancestry")
            seen.add(cursor)
            parent, tokens, extra, salt, bigram, _pending = self.get_node(cursor)
            if type(bigram) is not bool or bigram:
                raise NotReady("bigram conflict identity not supported")
            if parent is None:
                self.paths[cursor] = (None, ())
                break
            chain.append((cursor, (extra, salt or None), tuple(tokens)))
            cursor = parent
        namespace, edges = self.paths.get(cursor, (None, ()))
        if len(edges) + len(chain) >= 65536:
            raise RuntimeError("invalid native ancestry")
        for key, edge_ns, tokens in reversed(chain):
            if namespace is not None and namespace != edge_ns:
                raise RuntimeError("native namespace changed in path")
            namespace = edge_ns
            edges = (*edges, tokens)
            self.paths[key] = namespace, edges
        return namespace, edges

    def conflicts(self, left, right, *, suffix=None, namespace=None):
        left_ns, a = self.path(left)
        right_ns, b = self.path(right)
        if suffix is not None:
            if namespace is None:
                raise NotReady("missing prefetch namespace")
            namespace = (namespace[0], namespace[1] or None)
            if left_ns is not None and left_ns != namespace:
                raise NotReady("prefetch anchor namespace mismatch")
            left_ns = namespace
            a = (*a, tuple(suffix))
        if left_ns is None or right_ns is None:
            raise NotReady("root namespace is ambiguous")
        if left_ns != right_ns:
            return False
        i = j = left_offset = right_offset = 0
        while i < len(a) and j < len(b):
            x, y = a[i], b[j]
            count = min(len(x) - left_offset, len(y) - right_offset)
            if (x is not y or left_offset != right_offset) and (
                x[left_offset:left_offset + count] != y[right_offset:right_offset + count]
            ):
                return False
            left_offset += count
            right_offset += count
            if left_offset == len(x):
                i += 1
                left_offset = 0
            if right_offset == len(y):
                j += 1
                right_offset = 0
        return True


def install_native():
    """Install scheduler ownership and operation-local conservative SSD fences.

    Requires Rev9 and Rev15 Restore installed and a Rev15 pipeline whose whole
    capture future reports ``sequence`` and native ``destination_indices``.
    Pending Host matches remain native pending until final seal ACK. Unknown
    SSD/tree ancestry is deferred per operation, not synchronously waited.
    """
    import torch
    import tp2_storage as tp
    from rev3_host_compressed_pool import trace
    from rev13_cg_release import Coordinator as LegacyCoordinator, CaptureState
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as C
    from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore
    from sglang.srt.runtime_context import get_disagg
    if getattr(C,'_rev15_lifecycle_installed',False):raise RuntimeError('Rev15 lifecycle already installed')
    old_check=C.check_hicache_events;old_final=C._finish_write_through_ack
    old_split=C._replace_pending_write_through_node;old_reset=C.reset;old_abort=C.release_aborted_request
    old_progress=C.check_prefetch_progress;old_handle=C._handle_prefetch_result;old_storage=C.write_backup_storage

    class NativeCoordinator(LegacyCoordinator):
        def __init__(self,tree):
            super().__init__(tree,trace);self.ack_sequences={};self.sequence_acks={};self.to_retire=set()
            self.deferred_prefetch={};self.deferred_storage={};self.unknown_defers=0
        def shared(self):
            engine=self.tree.cache_controller.l2_transfer_engine
            backup=getattr(engine,'rev9_backup',None)
            if backup is None or not hasattr(backup,'registry'):raise RuntimeError('Rev15 capture registry not installed')
            return backup.registry
        def _prior_io_conflicts(self,keys,nodes):
            """Known frame matches defer this ticket; uninspectable I/O fails closed."""
            cc=self.tree.cache_controller;restore=getattr(cc.l2_transfer_engine,'rev9_restore',None)
            ptrs=None if keys is None else {x[1] for x in keys if isinstance(x,tuple) and len(x)==2}
            if keys is not None and len(ptrs)!=len(keys):return True,'unrecognized_frame_identity'
            from eviction_safe_spill import backup_keys_disjoint
            certified_backups = set()
            try:
                binding=self.tree.tree_core._binding
                storage=getattr(self.tree,'enable_storage',None)
                if type(storage) is not bool:return True,'unknown_storage_state'
                if storage:
                    tracker=getattr(cc,'rev15_prefetch_tracker',None)
                    if tracker is None:return True,'missing_prefetch_tracker'
                    tracked=tracker.snapshot_live_operations()
                    if not isinstance(tracked,dict) or tracked.get('known') is not True or not isinstance(tracked.get('operations'),list):return True,'unknown_prefetch_tracker'
                    current={id(info.operation):info for info in self.tree.ongoing_prefetch.values()}
                    for item in tracked['operations']:
                        if not isinstance(item,dict) or item.get('operation') is None:return True,'malformed_prefetch_tracker'
                        info=current.get(id(item.get('operation')))
                        # A cancelled operation can still be running in a
                        # storage worker after its native entry is removed.
                        if info is None:return True,'orphan_prefetch_ancestry_unknown'
                        key=info.prefetch_key
                        if getattr(key,'is_bigram',False):return True,'bigram_prefetch_unknown'
                        for node in nodes:
                            if _paths_conflict(binding,info.anchor_node_id,node,suffix=key.token_ids,namespace=(key.extra_key,key.cache_salt)):
                                return True,'tracked_overlapping_storage_prefetch'
                    backup_tracker=getattr(cc,'rev15_backup_tracker',None)
                    if backup_tracker is None:return True,'missing_backup_tracker'
                    backup=backup_tracker.snapshot_live_operations()
                    if not isinstance(backup,dict) or backup.get('known') is not True or not isinstance(backup.get('operations'),list):return True,'unknown_backup_tracker'
                    for item in backup['operations']:
                        op=item.get('operation') if isinstance(item,dict) else None
                        op_id=getattr(op,'id',None)
                        if op_id is None or op_id not in self.tree.ongoing_backup:return True,'orphan_backup_ancestry_unknown'
                        old_node,_=self.tree.ongoing_backup[op_id]
                        if tp.active(self.tree) and backup_keys_disjoint(self.tree, nodes, op, old_node):
                            certified_backups.add(op_id)
                            continue
                        for node in nodes:
                            if _paths_conflict(binding,old_node,node):return True,'tracked_overlapping_storage_backup'
                for info in getattr(self.tree,'ongoing_prefetch',{}).values():
                    key=info.prefetch_key
                    if getattr(key,'is_bigram',False):return True,'bigram_prefetch_unknown'
                    for node in nodes:
                        if _paths_conflict(binding,info.anchor_node_id,node,suffix=key.token_ids,namespace=(key.extra_key,key.cache_salt)):
                            return True,'overlapping_storage_prefetch'
                for op_id,(old_node,_) in getattr(self.tree,'ongoing_backup',{}).items():
                    if op_id in certified_backups:continue
                    for node in nodes:
                        if _paths_conflict(binding,old_node,node):return True,'overlapping_storage_backup'
            except Exception:return True,'unresolved_storage_ancestry'
            if getattr(self.tree,'ongoing_load_back',None) or getattr(cc,'load_queue',None) or getattr(cc,'ack_load_queue',None):
                if restore is None:return True,'untracked_native_load'
            tickets=[]
            if restore is not None:
                tickets.extend(restore.pending.values());tickets.extend(restore.active.values())
                for _,_,group,_ in restore.inflight:tickets.extend(group)
            tracked_anchors=set()
            for ticket in tickets:
                key=getattr(ticket,'key',None)
                if not isinstance(key,tuple) or len(key)<3:return True,'untracked_restore_ticket'
                tracked_anchors.add(key[1])
            for node in getattr(self.tree,'ongoing_load_back',{}):
                if node not in tracked_anchors:return True,'untracked_native_load_node'
            for operation in list(getattr(cc,'load_queue',()))+list(getattr(cc,'ack_load_queue',())):
                ids=getattr(operation,'node_ids',None)
                if not ids or any(node not in tracked_anchors for node in ids):return True,'untracked_native_load_queue'
            for ticket in tickets:
                key=getattr(ticket,'key',None)
                if not isinstance(key,tuple) or len(key)<3:return True,'untracked_restore_ticket'
                if ptrs is None:
                    try:
                        if any(_paths_conflict(binding,key[1],node) for node in nodes):return True,'overlapping_restore_path'
                    except Exception:return True,'unresolved_restore_ancestry'
                elif ptrs.intersection(key[2]):return True,'overlapping_restore_frame'
            return False,None
        def poll(self):
            registry=self.shared();cc=self.tree.cache_controller
            for ack in tuple(cc.ack_write_queue):
                finish=ack.finish_event;captured=getattr(finish,'capture_future',None)
                if captured is None or not captured.done():continue
                details=captured.result();seq=details.get('sequence') if isinstance(details,dict) else None
                if type(seq) is not int:raise RuntimeError('Rev15 capture lacks sequence')
                ids=list(ack.node_ids)
                if not ids or len(set(ids))!=len(ids):raise RuntimeError('malformed merged ACK')
                self.sequence_acks.setdefault(seq,set()).update(ids)
                for ack_id in ids:self.ack_sequences[ack_id]=seq
                # TP2 releases from the common scheduler ACK rendezvous.
                # Outside that boundary only register local capture sequences.
                if tp.active(self.tree):continue
                if all(i in self.early for i in ids):continue
                if any(i in self.early for i in ids):
                    if finish.query():continue
                    raise RuntimeError('partial merged receipt transition')
                if finish.query():continue
                if not registry.ticket_raw_ready(seq):raise RuntimeError('capture future before registry RAW_READY')
                keys=registry.ticket_keys(seq)
                entries=[]
                for ack_id in ids:
                    item=self.tree.ongoing_write_through.get(ack_id)
                    if item is None or item.lock_params is None or getattr(item.lock_params,'node_id',None)!=item.node_id:
                        raise RuntimeError('missing or mismatched source receipt')
                    entries.append((ack_id,item))
                nodes={node for _,item in entries for node in (list(item.publish_node_ids)+[item.node_id])}
                conflict,reason=self._prior_io_conflicts(keys,nodes)
                if conflict:
                    trace(event='rev15_capture_deferred',sequence=seq,reason=reason);continue
                valid,reason=self._verify_coverage(entries,details)
                if not valid:
                    trace(event='rev15_capture_deferred',sequence=seq,reason=reason);continue
                # Resolve every native destination to an exact pool+Host pointer.
                from rev15_restore import _pending_snapshot
                known,complete=_pending_snapshot(self.tree,__import__('rev9_async_host'))
                if not complete or not keys.issubset(known):
                    trace(event='rev15_capture_deferred',sequence=seq,reason='unproven_host_coverage');continue
                prepared={}
                try:
                    for ack_id,item in entries:prepared[ack_id]=self._pin_nodes(sorted(set(item.publish_node_ids)|{item.node_id}))
                except BaseException:
                    for pins in prepared.values():
                        for node,pin in pins.items():self.tree.dec_host_lock_ref(node,pin)
                    raise
                transitioned=[]
                try:
                    workers=cc.l2_transfer_engine.rev9_backup.workers
                    # Poison is recorded under this same lock before worker
                    # completion callbacks run. Never release a source after
                    # an already-known CPU failure, even if its callback is
                    # delayed. No Future is completed while holding the lock.
                    with workers.healthy_guard():
                        backup=cc.l2_transfer_engine.rev9_backup
                        if backup._error is not None or backup.pipeline._error is not None:
                            raise RuntimeError('Rev15 pipeline failed before receipt release')
                        for ack_id,item in entries:
                            if finish.query():break
                            self.early[ack_id]=CaptureState(finish,prepared[ack_id],item.node_id,seq)
                            self.tree.ongoing_write_through[ack_id]=item._replace(lock_params=None)
                            transitioned.append((ack_id,item.node_id))
                            self.tree.dec_lock_ref(item.node_id,item.lock_params)
                finally:
                    kept={ack_id for ack_id,_ in transitioned}
                    for ack_id,pins in prepared.items():
                        if ack_id not in kept:
                            for node,pin in pins.items():self.tree.dec_host_lock_ref(node,pin)
                for ack_id,node in transitioned:
                    trace(event='rev15_device_receipt_released_after_capture',ack_id=ack_id,node=node,sequence=seq)
            for seq in tuple(self.to_retire):
                try:self.tree.cache_controller.l2_transfer_engine.rev9_backup.pipeline.forget(seq)
                except NotReady:continue
                except KeyError:pass
                self.to_retire.remove(seq)
        def operation_conflict(self,nodes,*,prefetch_key=None,snapshot=None):
            unsealed=[]
            # commit_backup exposes Host identities before capture/early-release;
            # protect every native pending write, not only transitioned receipts.
            for ack_id,item in self.tree.ongoing_write_through.items():
                early=self.early.get(ack_id)
                if not tp.active(self.tree) and early is not None and early.finish_event.query():continue
                unsealed.extend(set(item.publish_node_ids)|{item.node_id})
            if not unsealed:return False
            try:
                if snapshot is None:
                    snapshot=ConflictSnapshot(self.tree.tree_core._binding)
                for node in nodes:
                    for pending in unsealed:
                        if prefetch_key is None:
                            conflict=snapshot.conflicts(node,pending)
                        else:
                            if getattr(prefetch_key,'is_bigram',False):raise NotReady('bigram prefetch unsupported')
                            conflict=snapshot.conflicts(node,pending,suffix=prefetch_key.token_ids,
                                namespace=(prefetch_key.extra_key,prefetch_key.cache_salt))
                        if conflict:return True
            except Exception:
                self.unknown_defers+=1;return True
            return False
        def drain_operations(self):
            if not (self.deferred_storage or self.deferred_prefetch):return
            snapshot=ConflictSnapshot(self.tree.tree_core._binding)
            for node in tuple(self.deferred_storage):
                if self.operation_conflict({node},snapshot=snapshot):continue
                hold = self.deferred_storage.pop(node)
                try:
                    old_storage(self.tree, node)
                finally:
                    self.tree.dec_host_lock_ref(node, hold)
                snapshot.paths.clear()
            for handle,operation in tuple(self.deferred_prefetch.items()):
                info=self.tree.ongoing_prefetch.get(handle)
                if info is None or info.operation is not operation:
                    del self.deferred_prefetch[handle];continue
                if self.operation_conflict({info.anchor_node_id},prefetch_key=info.prefetch_key,snapshot=snapshot):continue
                del self.deferred_prefetch[handle];old_handle(self.tree,operation)
                snapshot.paths.clear()
        def final(self,ack_id):
            seq=self.ack_sequences.pop(ack_id,None)
            self.after_final(ack_id)
            if seq is not None:
                ids=self.sequence_acks.get(seq,set());ids.discard(ack_id)
                if not ids:self.sequence_acks.pop(seq,None);self.to_retire.add(seq)

    def state(tree):
        obj=getattr(tree,'_rev15_lifecycle',None)
        if obj is not None:return obj
        if (get_disagg().disaggregation_mode!='null' or (not tp.active(tree) and getattr(tree,'tp_world_size',None)!=1) or getattr(tree,'pp_size',None)!=1 or
            tree.buffer_pipeline is not None or tree.linker is not None or not isinstance(tree.tree_core,RustUnifiedTreeCore) or
            tree.cache_controller.write_policy!='write_through'):
            raise RuntimeError('Rev15 lifecycle requires TP1/PP1 non-disaggregated Rust write-through')
        if tp.active(tree):
            tp.verify_group(tree)
        else:
            for group in (getattr(tree,'attn_cp_group',None),getattr(tree,'attn_tp_group',None)):
                if group is not None and torch.distributed.get_world_size(group=group)!=1:raise RuntimeError('Rev15 requires single-rank attention groups')
        if not callable(getattr(tree.tree_core._binding,'rev15_conflict_node',None)):
            raise RuntimeError('Rev15 private native conflict snapshot ABI required')
        obj=NativeCoordinator(tree);tree._rev15_lifecycle=obj
        trace(event='rev15_lifecycle_installed',tp_size=tree.tp_world_size)
        return obj
    def check(tree):
        obj=state(tree);obj.poll();result=old_check(tree);obj.drain_operations();return result
    def finish(tree,ack_id):
        obj=state(tree)
        # Native synchronous write-back can drain ACKs without first calling
        # check_hicache_events. Its ACK remains in the queue during this hook;
        # register the capture sequence before final publication/retirement.
        if ack_id not in obj.ack_sequences:obj.poll()
        if ack_id not in obj.ack_sequences:raise RuntimeError('Rev15 final ACK has no registered capture sequence')
        obj.before_final(ack_id);result=old_final(tree,ack_id);obj.final(ack_id);return result
    def split(tree,ack_id,old_node_id,new_node_ids):
        result=old_split(tree,ack_id,old_node_id,new_node_ids);state(tree).on_split(ack_id);return result
    def progress(tree,request):
        obj=state(tree)
        if request in obj.deferred_prefetch:return False
        result=old_progress(tree,request)
        return False if request in obj.deferred_prefetch else result
    def handle(tree,operation):
        obj=state(tree);info=tree.ongoing_prefetch.get(operation.handle)
        if info is not None and info.operation is operation and obj.operation_conflict({info.anchor_node_id},prefetch_key=info.prefetch_key):
            obj.deferred_prefetch[operation.handle]=operation
            trace(event='rev15_prefetch_deferred',rid=getattr(operation.handle,'rid',None),reason='node_or_unknown_conflict')
            return None
        return old_handle(tree,operation)
    def storage(tree,node):
        obj=state(tree)
        if obj.operation_conflict({node}):
            if node not in obj.deferred_storage:
                obj.deferred_storage[node] = tree.inc_host_lock_ref(node).to_dec_params()
                trace(event='rev15_storage_write_deferred', node=node, reason='node_or_unknown_conflict')
            return None
        if node in obj.deferred_storage:
            return None
        return old_storage(tree,node)
    def reset(tree):
        obj=getattr(tree,'_rev15_lifecycle',None)
        if obj and (obj.early or obj.deferred_prefetch or obj.deferred_storage or obj.to_retire):raise RuntimeError('Rev15 lifecycle must drain before reset')
        return old_reset(tree)
    def abort(tree,handle):
        obj=getattr(tree,'_rev15_lifecycle',None)
        # Rev9's abort wrapper identifies pending preparations by RID only.
        # Keep other attempts invisible to that synchronous wrapper: aborting
        # an older request must not retire a newer attempt's Host receipt.
        cc=getattr(tree,'cache_controller',None)
        engine=getattr(cc,'l2_transfer_engine',None)
        restore=getattr(engine,'rev9_restore',None)
        saved={}
        if restore is not None:
            rid=getattr(handle,'rid',None)
            if rid is None:raise RuntimeError('abort lacks native request identity')
            for key in tuple(restore.pending):
                if len(key)!=4:raise RuntimeError('untracked Rev15 restore attempt')
                if key[0]==rid and key[3]!=handle:saved[key]=restore.pending.pop(key)
        try:result=old_abort(tree,handle)
        finally:
            for key,ticket in saved.items():
                if key in restore.pending:raise RuntimeError('restore attempt changed during abort')
                restore.pending[key]=ticket
        if obj is not None:obj.deferred_prefetch.pop(handle,None)
        return result
    C.check_hicache_events=check;C._finish_write_through_ack=finish;C._replace_pending_write_through_node=split
    C.check_prefetch_progress=progress;C._handle_prefetch_result=handle;C.write_backup_storage=storage
    C.reset=reset;C.release_aborted_request=abort;C._rev15_lifecycle_installed=True
    global _native_state_factory
    _native_state_factory=state
    trace(event='rev15_lifecycle_hooks_installed',scope='TP1/PP1 Rust write-through')
    return NativeCoordinator
