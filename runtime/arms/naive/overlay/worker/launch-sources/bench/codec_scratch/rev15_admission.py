"""Conservative per-chain staging admission for Qwen KV+Mamba direct backups.

No CUDA synchronization is performed. Native merged transfers retain their
own source-index ordering; destination-frame identity joins reservations. This
module does not guess a node from a position in a merged ACK.
"""
from collections import Counter,defaultdict
from dataclasses import dataclass
import threading

from rev15_observability import trace

MAX_ACTION_FRAMES=1024
MAX_POOL_LEASES=2048


class LocalDefer(Exception):
    """The current uncommitted node cannot safely use its Host allocation."""


def action_target_nodes(tree,action):
    """Inspect current action and all explicit component-covered native nodes."""
    targets=set(action.node_ids)
    if not targets or None in targets:raise LocalDefer('unknown action nodes')
    for node in tuple(action.node_ids):
        _,components=tree.tree_core.build_backup_spec(node)
        for transfers in components.values():
            for transfer in transfers:
                nodes=getattr(transfer,'nodes_to_load',None)
                if nodes is not None:
                    if any(x is None for x in nodes):raise LocalDefer('unknown component-covered node')
                    targets.update(nodes)
    return targets


def rollback_uncommitted_write(tree,node,device_value,before,dest):
    """Undo exactly one not-yet-flushed native write or raise before guessing."""
    cc=tree.cache_controller
    if len(cc.write_queue)!=before+1:raise RuntimeError('unsafe native write rollback queue')
    op=cc.write_queue[-1]
    if list(op.node_ids)!=[node] or op.device_indices is not device_value or op.host_indices.tolist()!=dest.tolist():
        raise RuntimeError('unsafe native write rollback identity')
    if any(getattr(t,'indices_from_pool',None) is not None for t in (op.pool_transfers or ())):
        raise RuntimeError('unsafe native write rollback derived sidecar')
    cc.write_queue.pop()
    cc.mem_pool_host.release_transfers(op.pool_transfers)
    for transfer in op.pool_transfers or ():
        if transfer.host_indices is not None:transfer.host_indices=None
    cc.mem_pool_host.free(op.host_indices)
    pins=getattr(cc.l2_transfer_engine,'rev9_write_pins',None)
    if isinstance(pins,dict):pins.pop(node,None)


@dataclass(frozen=True)
class FrameClaim:
    lease: object
    component: str
    node_id: object
    intent_id: int
    staging_bytes: int


class Admission:
    def __init__(self,v9,config,pool):
        self.v9=v9;self.config=config;self.pool=pool
        self._lock=threading.RLock();self._active=None;self._bound={};self._next_intent=1

    @staticmethod
    def _nbytes(row):return row.numel()*row.element_size()

    def _frame_interval(self,frame):
        if getattr(getattr(frame,'device',None),'type',None)!='cpu' or not frame.is_contiguous():
            raise LocalDefer('unsupported noncontiguous or non-CPU Host frame')
        size=self._nbytes(frame);ptr=frame.data_ptr();storage=frame.untyped_storage()
        base=storage.data_ptr();capacity=storage.nbytes()
        if not ptr or size<=0:raise LocalDefer('invalid active Host frame range')
        if ptr<base or ptr+size>base+capacity:raise LocalDefer('Host frame exceeds its backing storage')
        return ptr,ptr+size

    def _layout(self,pool,n):
        if type(n) is not int or n<0:raise ValueError('invalid source count')
        if getattr(pool,'shared_allocation_domain',None) is not None:
            raise ValueError('shared Host allocation domain unsupported')
        result=[];mode=self.config.mode;base=self.v9.base
        if isinstance(pool,base.OptimizedMHAHost):
            page=pool.page_size
            if n%page:raise ValueError('partial KV page')
            for name,buf in (('K',pool.k_buffer),('V',pool.v_buffer)):
                size=self._nbytes(buf[0]) if mode=='GG' else pool._page_raw_bytes
                result.extend([(id(pool),name,size)]*(n//page))
        elif isinstance(pool,base.OptimizedMambaHost):
            size=self._nbytes(pool.temporal_buffer[0]) if mode=='GG' else pool._raw_temporal_bytes
            result.extend([(id(pool),'MAMBA',size)]*n)
            for i,_ in enumerate(pool.conv_buffer):
                result.extend([(id(pool),'CONV',pool._conv_raw_bytes[i])]*n)
        else:raise ValueError('unsupported host pool in admission')
        if any(x[2]<=0 for x in result):raise ValueError('invalid staging frame size')
        return result

    def _node_plan(self,tree,node):
        cc=tree.cache_controller;group=cc.mem_pool_host
        device,components=tree.tree_core.build_backup_spec(node)
        # Direct host backup for this model supports exactly Qwen KV/Mamba;
        # sidecars need a separately proven reservation implementation.
        if tree._build_backup_sidecar(device,components):raise ValueError('sidecar backup is unsupported')
        layout=self._layout(group.anchor_entry.host_pool,len(device))
        for transfers in components.values():
            for transfer in transfers:
                if transfer.indices_from_pool is not None or transfer.device_indices is None:
                    raise ValueError('derived or missing component source unsupported')
                if getattr(transfer,'host_indices',None) is not None:
                    raise ValueError('preallocated component Host destination unsupported')
                entry=group.entry_map.get(transfer.name)
                if entry is None:raise ValueError('unregistered component pool')
                layout.extend(self._layout(entry.host_pool,len(transfer.device_indices)))
        return layout

    def reserve_action(self,tree,action):
        ids=list(action.node_ids)
        if len(ids)!=len(set(ids)):raise ValueError('duplicate node in action')
        with self._lock:
            if self._active is not None:raise RuntimeError('nested admission action')
            per_node={n:self._node_plan(tree,n) for n in ids}
            planned=[key for n in ids for key in per_node[n]]
            if not planned:return None
            if len(planned)>MAX_ACTION_FRAMES or self.pool.snapshot()['active_leases']+len(planned)>MAX_POOL_LEASES:
                trace('rev15_admission_declined',reason='frame_metadata_cap',nodes=len(ids),frames=len(planned))
                return None
            leases=self.pool.try_reserve_many([key[2] for key in planned])
            if leases is None:
                trace('rev15_admission_declined',reason='raw_pool_capacity',nodes=len(ids),frames=len(planned),bytes=sum(x[2] for x in planned))
                return None
            if len(leases)!=len(planned):
                self.pool.poison(RuntimeError('non-atomic reservation response'))
                raise RuntimeError('invalid atomic reservation result')
            intent={'id':self._next_intent,'per_node':per_node,'available':defaultdict(list),'bound_nodes':set()}
            self._next_intent+=1
            for key,lease in zip(planned,leases):intent['available'][key].append(lease)
            self._active=intent
            trace('rev15_admission_reserved',intent_id=intent['id'],nodes=len(ids),frames=len(planned),bytes=sum(x[2] for x in planned))
            return intent

    def finish_action(self,intent):
        with self._lock:
            if self._active is not intent:raise RuntimeError('stale admission intent')
            remaining=[x for group in intent['available'].values() for x in group]
            for lease in remaining:self.pool.release(lease)
            self._active=None
            trace('rev15_admission_unbound_released',intent_id=intent['id'],leases=len(remaining))

    def _describe_transfer(self,transfer):
        pool=transfer.host_pool;host_indices=transfer.host_indices;device_indices=transfer.device_indices
        if getattr(transfer,'is_draft',False):raise ValueError('draft transfers unsupported')
        if getattr(host_indices,'is_cuda',True) or getattr(host_indices,'ndim',None)!=1:
            raise ValueError('host indices must be a 1D CPU tensor')
        if device_indices is None or len(device_indices)!=len(host_indices):raise ValueError('source/host index count mismatch')
        ids=host_indices.tolist()
        if any(type(x) is not int or x<0 for x in ids):raise ValueError('invalid host index')
        if isinstance(pool,self.v9.base.OptimizedMHAHost):
            page=pool.page_size
            if len(ids)%page:raise ValueError('partial page')
            for i in range(0,len(ids),page):
                start=ids[i]
                if start%page or ids[i:i+page]!=list(range(start,start+page)):
                    raise ValueError('non-contiguous KV page')
            kind='kv'
        elif isinstance(pool,self.v9.base.OptimizedMambaHost):kind='mamba'
        else:raise ValueError('unsupported transfer pool')
        frames=[]
        for group in self.v9.rows_for(pool,host_indices):
            if group.code==1:
                ptr=group.host.data_ptr()
                if ptr==pool.k_buffer.data_ptr():component='K'
                elif ptr==pool.v_buffer.data_ptr():component='V'
                else:raise ValueError('unrecognized KV frame buffer')
            elif group.code==2:component='MAMBA'
            elif group.code==0:component='CONV'
            else:raise ValueError('unknown frame code')
            for slot in group.slots:
                if slot<0 or slot>=len(group.host):raise ValueError('invalid Host frame slot')
                row=group.host[slot]
                size=self._nbytes(row) if self.config.mode=='GG' and group.code else group.raw_bytes
                frames.append(((id(pool),row.data_ptr()),(id(pool),component,size)))
        if len({key for key,_ in frames})!=len(frames):raise ValueError('duplicate destination frame')
        return frames,kind,ids

    def _host_intervals(self,pool,indices):
        if getattr(pool,'shared_allocation_domain',None) is not None:
            raise LocalDefer('shared Host allocation domain unsupported')
        if indices is None or getattr(indices,'is_cuda',True) or getattr(indices,'ndim',None)!=1:
            raise LocalDefer('uninspectable Host I/O indices')
        ids=indices.tolist()
        if any(type(x) is not int or x<0 for x in ids):
            raise LocalDefer('invalid Host I/O indices')
        if isinstance(pool,self.v9.base.OptimizedMHAHost):
            page=pool.page_size
            if len(ids)%page:raise LocalDefer('partial Host I/O page')
            for i in range(0,len(ids),page):
                start=ids[i]
                if start%page or ids[i:i+page]!=list(range(start,start+page)):
                    raise LocalDefer('non-contiguous Host I/O page')
        ranges=[]
        for rows in self.v9.rows_for(pool,indices):
            for slot in rows.slots:
                if slot<0 or slot>=len(rows.host):raise LocalDefer('invalid active Host I/O slot')
                ranges.append(self._frame_interval(rows.host[slot]))
        return ranges

    def _operation_intervals(self,tree,op,allow_unallocated=False):
        group=tree.cache_controller.mem_pool_host;indices=getattr(op,'host_indices',None)
        if indices is None:
            if allow_unallocated:return []
            raise LocalDefer('active storage operation has no Host indices')
        intervals=self._host_intervals(group.anchor_entry.host_pool,indices)
        for transfer in getattr(op,'pool_transfers',None) or ():
            entry=group.entry_map.get(transfer.name)
            if entry is None:raise LocalDefer('active storage pool identity unknown')
            intervals+=self._host_intervals(entry.host_pool,getattr(transfer,'host_indices',None))
        return intervals

    def _active_io_intervals(self,tree):
        cc=tree.cache_controller;result=[]
        for tracker_name,kind in (('rev15_prefetch_tracker','prefetch'),('rev15_backup_tracker','backup')):
            tracker=getattr(cc,tracker_name,None)
            if tracker is None:raise LocalDefer('missing '+tracker_name)
            snapshot=tracker.snapshot_live_operations()
            if not isinstance(snapshot,dict) or snapshot.get('known') is not True or not isinstance(snapshot.get('operations'),list):
                raise LocalDefer('unknown '+tracker_name)
            for item in snapshot['operations']:
                if not isinstance(item,dict) or item.get('operation') is None:raise LocalDefer('invalid tracked storage operation')
                stage=item.get('stage')
                allow_unallocated=kind=='prefetch' and stage in ('query','hit_consumed')
                result+=self._operation_intervals(tree,item['operation'],allow_unallocated)
        restore=getattr(cc.l2_transfer_engine,'rev9_restore',None)
        if restore is None:raise LocalDefer('missing restore tracker')
        try:
            tickets=list(restore.pending.values())+list(restore.active.values())
            for _,_,group,_ in restore.inflight:tickets.extend(group)
            for ticket in tickets:
                expected=set(ticket.key[2]);frames=restore.collect(tree,ticket.anchor)
                if set(frames)!=expected:raise LocalDefer('restore frame identity changed')
                for _,rows,slot in frames.values():
                    result.append(self._frame_interval(rows.host[slot]))
        except (AttributeError,KeyError,TypeError,ValueError) as exc:
            raise LocalDefer('uninspectable restore state') from exc
        return result

    def _pending_backup_intervals(self,tree):
        """Snapshot every native pending node, including claimed/unregistered tickets.

        The scheduler owns the native tree and its pending map.  Re-read the
        current publish list on every bind: a split may replace a publish node
        while its ticket remains in flight.  A missing native snapshot is an
        unknown dependency, never evidence of an empty set of Host frames.
        """
        try:
            pending=tree.ongoing_write_through
            if not isinstance(pending,dict):raise ValueError('invalid pending map')
            if not pending:return []
            binding=tree.tree_core._binding
            snapshot=binding.rev15_pending_host_frames
            if not callable(snapshot):raise ValueError('missing pending Host snapshot')
            group=tree.cache_controller.mem_pool_host
            kv=group.anchor_entry.host_pool
            mamba_entries=[entry for entry in group.entry_map.values()
                           if isinstance(entry.host_pool,self.v9.base.OptimizedMambaHost)]
            if len(mamba_entries)!=1:raise ValueError('unsupported Mamba Host pool mapping')
            mamba=mamba_entries[0].host_pool
            nodes=set()
            for item in pending.values():
                publish=item.publish_node_ids
                if publish is None:raise ValueError('missing publish nodes')
                ids=set(publish)|{item.node_id}
                if not ids or None in ids:raise ValueError('invalid pending nodes')
                nodes.update(ids)
            intervals=[]
            for node in nodes:
                frames=snapshot(node)
                if not isinstance(frames,tuple) or len(frames)!=2:
                    raise ValueError('invalid pending Host snapshot')
                full,aux=frames
                if full is None and aux is None:raise ValueError('empty pending Host snapshot')
                node_intervals=[]
                if full is not None:node_intervals+=self._host_intervals(kv,full)
                if aux is not None:node_intervals+=self._host_intervals(mamba,aux)
                if not node_intervals:raise ValueError('empty pending Host ranges')
                intervals+=node_intervals
            return intervals
        except LocalDefer:raise
        except Exception as exc:
            raise LocalDefer('unknown pending backup Host frames') from exc

    def bind_node(self,tree,node,device_value,before_count,dest):
        with self._lock:
            intent=self._active
            if intent is None or node not in intent['per_node'] or node in intent['bound_nodes']:
                raise RuntimeError('node has no active unique reservation')
            cc=tree.cache_controller;queue=cc.write_queue
            if len(queue)!=before_count+1:raise RuntimeError('native write queue changed unexpectedly')
            op=queue[-1]
            if list(op.node_ids)!=[node] or op.device_indices is not device_value:
                raise RuntimeError('queued native operation identity mismatch')
            if op.host_indices.tolist()!=dest.tolist():raise RuntimeError('queued native destination mismatch')
            transfers=cc._l2_transfers(op.host_indices,op.device_indices,op.pool_transfers)
            frames=[]
            for t in transfers:
                described,_,_=self._describe_transfer(t);frames.extend(described)
            target=[]
            for t in transfers:target+=self._host_intervals(t.host_pool,t.host_indices)
            active=self._active_io_intervals(tree)+self._pending_backup_intervals(tree)
            if any(a<d and c<b for a,b in target for c,d in active):
                raise LocalDefer('allocated Host frame aliases active I/O')
            wanted=Counter(intent['per_node'][node]);actual=Counter(shape for _,shape in frames)
            if actual!=wanted or len({key for key,_ in frames})!=len(frames):
                raise RuntimeError('native destination frames do not match reserved node specification')
            if any(key in self._bound for key,_ in frames):raise RuntimeError('duplicate outstanding destination')
            staged=[]
            for key,shape in frames:
                leases=intent['available'][shape]
                if not leases:raise RuntimeError('reserved frame lease missing')
                staged.append((key,shape,leases.pop()))
            for key,shape,lease in staged:
                self._bound[key]=FrameClaim(lease,shape[1],node,intent['id'],shape[2])
            intent['bound_nodes'].add(node)
            trace('rev15_admission_node_bound',intent_id=intent['id'],node=node,frames=len(frames))

    def claim_transfers(self,engine,transfers):
        try:return self._claim_transfers(engine,transfers)
        except BaseException as exc:
            # Native already committed Host metadata; an identity/coverage
            # mismatch cannot be downgraded to a cache miss or success ACK.
            self.pool.poison(exc)
            trace('rev15_admission_claim_failed',error=repr(exc))
            raise

    def _claim_transfers(self,engine,transfers):
        del engine
        with self._lock:
            frames=[];destinations={'kv':set(),'mamba':set()}
            for transfer in transfers:
                rows,kind,ids=self._describe_transfer(transfer);frames.extend(rows);destinations[kind].update(ids)
            keys=[key for key,_ in frames]
            if len(keys)!=len(set(keys)):raise RuntimeError('duplicate merged destination')
            missing=[key for key in keys if key not in self._bound]
            if missing:raise RuntimeError(f'unmatched merged destination frames: {len(missing)}')
            # A native ACK publishes the whole node.  A transfer that covers
            # only some of its bound frames must never produce that ACK.
            selected=set(keys)
            owners={(self._bound[key].intent_id,self._bound[key].node_id) for key in keys}
            for owner in owners:
                needed={key for key,value in self._bound.items() if (value.intent_id,value.node_id)==owner}
                if not needed<=selected:raise RuntimeError('incomplete merged node frame coverage')
            for key,shape in frames:
                claim=self._bound[key]
                if (key[0],claim.component,claim.staging_bytes)!=shape:
                    raise RuntimeError('merged frame reservation shape mismatch')
            mapping={key:self._bound.pop(key) for key in keys}
            trace('rev15_admission_claimed',frames=len(mapping),intents=len({v.intent_id for v in mapping.values()}))
            return mapping,{key:sorted(value) for key,value in destinations.items()}

    def snapshot(self):
        with self._lock:return {'bound_frames':len(self._bound),'active_intent':self._active is not None}


def install(v9,config):
    """Install after v9.install; first action initializes backup.admission."""
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    C=UnifiedRadixCache; old_chain=C._execute_and_commit_kv_backup;old_write=C._execute_kv_backup
    def adapter(tree):
        backup=tree.cache_controller.l2_transfer_engine.rev9_backup
        if getattr(backup,'admission',None) is None:
            backup.bind_scratch_geometry(tree.cache_controller.mem_pool_host)
            backup.admission=Admission(v9,config,backup.pool)
        return backup.admission
    def chain(tree,action,write_back=False):
        a=adapter(tree)
        try:
            from rev15_lifecycle import admission_conflict
            nodes=action_target_nodes(tree,action)
            busy,reason=admission_conflict(tree,nodes)
        except Exception as exc:busy,reason=True,'dependency_check_error:'+repr(exc)
        if busy:
            trace('rev15_admission_declined',reason=reason,scope='candidate_action')
            return 0
        try:intent=a.reserve_action(tree,action)
        except ValueError as exc:
            trace('rev15_admission_declined',reason='unsupported_spec',error=repr(exc));return 0
        if intent is None:return 0
        try:
            result=old_chain(tree,action,write_back=write_back)
            if result==0 and intent['bound_nodes']:
                trace('rev15_admission_partial_native_commit',intent_id=intent['id'],
                      bound_nodes=list(intent['bound_nodes']),reason='later_node_declined')
            return result
        finally:a.finish_action(intent)
    def write(tree,node,device_value,comp_xfers,sidecar_xfers):
        a=adapter(tree);before=len(tree.cache_controller.write_queue)
        # The native allocator mutates these transfer objects. Only undo
        # allocations proven to have been absent immediately before write.
        transfers=[t for group in comp_xfers.values() for t in group]
        if sidecar_xfers or any(getattr(t,'indices_from_pool',None) is not None or
                                getattr(t,'host_indices',None) is not None for t in transfers):
            trace('rev15_admission_declined',reason='preallocated_or_derived_component',node=node)
            return None
        dest=old_write(tree,node,device_value,comp_xfers,sidecar_xfers)
        if dest is not None:
            try:a.bind_node(tree,node,device_value,before,dest)
            except LocalDefer as exc:
                # flush=False means the sole just-appended op has not yet
                # been submitted, committed into the tree, or given a pin.
                # Any deviation from that exact native contract is fail-stop.
                try:
                    rollback_uncommitted_write(tree,node,device_value,before,dest)
                    trace('rev15_admission_local_deferred',node=node,reason=str(exc),native_queue_rolled_back=True)
                    return None
                except BaseException as rollback:
                    a.pool.poison(rollback)
                    trace('rev15_admission_rollback_failed',node=node,error=repr(rollback))
                    raise
            except BaseException as exc:
                a.pool.poison(exc)
                trace('rev15_admission_bind_failed',node=node,error=repr(exc))
                raise
        return dest
    C._execute_and_commit_kv_backup=chain;C._execute_kv_backup=write
    trace('rev15_admission_installed',mode=config.mode)
