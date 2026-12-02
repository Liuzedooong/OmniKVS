"""Observe reads and returns of the ordinary Host slots adopted by this worker."""
from collections import Counter, defaultdict
import ctypes
from hashlib import sha256
from itertools import count
import json
import logging
import os
from threading import RLock
from time import monotonic_ns, time_ns


log = logging.getLogger(__name__)
_observer = None


def after_adopt(cache, backup, source, full, state, sequence, node, frames, ack):
    """Observability never changes the result of native cache adoption."""
    global _observer
    try:
        if _observer is None:
            import resident
            from rev15_restore import RestorePlan
            from sglang.srt.mem_cache.hicache_storage import PoolName

            pools = cache.cache_controller.mem_pool_host
            full_pool = pools.anchor_entry.host_pool
            state_pool = pools.entry_map[PoolName.MAMBA].host_pool
            observer = Observer(backup.registry,full_pool,state_pool,cache.page_size,
                                resident.ROOT/'chunk-publication-consumers.jsonl')
            observer.install_plan_hooks(RestorePlan)
            observer.install_pool_hooks(full_pool,'full',cache.page_size)
            observer.install_pool_hooks(state_pool,'mamba',1)
            _observer = observer
        if _observer.registry is backup.registry:
            _observer.register(source,full,state,sequence,node,frames,ack)
    except Exception:
        log.exception('Cannot record the adopted ordinary Host backing')


def header_crc(value):
    from rev3_int4_cpu import HEADER

    header = HEADER.unpack(ctypes.string_at(value.data_ptr(),HEADER.size))
    if header[0]!=b'HICHQ4\0\0' or header[1]!=1 or header[2]!=256:
        raise ValueError('not the production HQ version and geometry')
    return header[-1]


class Observer:
    def __init__(self,registry,full_pool,state_pool,page_size,path):
        self.registry,self.path = registry,path
        self.pool_ids = {'full':id(full_pool),'mamba':id(state_pool)}
        self.page_size = page_size
        self.lock = RLock()
        self.by_frame = {}
        self.by_slot = {'full':defaultdict(set),'mamba':defaultdict(set)}
        self.ids = count()

    def write(self,event,**fields):
        with self.path.open('a') as fd:
            fd.write(json.dumps(dict(event=event,pid=os.getpid(),monotonic_ns=monotonic_ns(),
                                     wall_ns=time_ns(),**fields),separators=(',',':'))+'\n')

    def register(self,source,full,state,sequence,node,frames,ack):
        if full.device.type!='cpu' or state.device.type!='cpu':
            raise ValueError('ordinary Host slots have no CPU view')
        slots = full[::self.page_size].tolist()
        if any(s%self.page_size for s in slots):
            raise ValueError('ordinary FULL allocation is not page aligned')
        pages = [s//self.page_size for s in slots]
        state_slot, = state.tolist()
        offsets = Counter()
        published = dict(commit_sequence=sequence,node=int(node),
                         endpoint_digest=sha256(source.page_hashes[-1].encode()).hexdigest())
        candidates = []
        for frame,sealed in zip(frames,ack,strict=True):
            component = frame.component
            pool = 'full' if component in ('k','v') else 'mamba'
            slot = pages[offsets[component]] if pool=='full' else state_slot
            offsets[component] += 1
            if frame.key!=(self.pool_ids[pool],frame.sealed.data_ptr()):
                raise ValueError('sealed frame does not belong to the original Host pool')
            member = dict(component=component,host_slot=slot,frame_key_digest=sealed['frame_key_digest'],
                          generation=frame.generation,published_crc32=sealed['crc32'],
                          hq_payload_crc32=header_crc(frame.sealed) if component!='conv' else None)
            candidates.append((frame.key,pool,slot,member))
        if offsets!=dict(k=len(pages),v=len(pages),temporal=1,conv=1):
            raise ValueError('incomplete ordinary slots and source members')
        with self.lock:
            for key,pool,slot,member in candidates:
                self.by_frame[key] = published,member
                self.by_slot[pool][slot].add(key)
            self.write('chunk_host_backing_registered',rid=source.rid,attempt_id=source.attempt,
                       forward=source.forward,frame_ack=[r[-1] for r in candidates],**published)

    def invalidate(self,pool,slots,reason):
        matches = defaultdict(list)
        for slot in slots:
            for key in self.by_slot[pool].pop(slot,set()):
                prior = self.by_frame.pop(key,None)
                if prior is not None:
                    commit,member = prior
                    matches[commit['commit_sequence']].append((commit,member))
        for refs in matches.values():
            self.write('chunk_host_backing_returned',pool=pool,reason=reason,
                       frame_ack=[r[1] for r in refs],**refs[0][0])

    def install_pool_hooks(self,pool,kind,page_size):
        free = pool.free
        clear = pool.clear

        def observed_free(indices):
            with self.lock:
                count = free(indices)
                slots = self.by_slot[kind]
                if count and slots:
                    try:
                        if indices.device.type=='cpu':
                            self.invalidate(kind,{i//page_size for i in indices.tolist()},'physical_free')
                        else:
                            self.invalidate(kind,list(slots),'non_cpu_free_indices_unknown')
                    except Exception:
                        self.forget_pool(kind)
                        log.exception('Cannot record tracked ordinary Host return')
                return count

        def observed_clear(*args,**kwargs):
            with self.lock:
                result = clear(*args,**kwargs)
                try:
                    self.invalidate(kind,list(self.by_slot[kind]),'pool_clear')
                except Exception:
                    self.forget_pool(kind)
                    log.exception('Cannot record tracked ordinary Host pool clear')
                return result

        pool.free,pool.clear = observed_free,observed_clear

    def forget_pool(self,kind):
        for keys in self.by_slot[kind].values():
            for key in keys:
                self.by_frame.pop(key,None)
        self.by_slot[kind].clear()

    def install_plan_hooks(self,plan_type):
        begin,complete = plan_type.begin_dma,plan_type.complete_dma

        def observed_begin(plan):
            result = begin(plan)
            if self.by_frame:
                try:
                    self.bind(plan)
                except Exception:
                    log.exception('Cannot bind guarded Host sources to a tracked publication')
            return result

        def observed_complete(plan,event):
            reads = getattr(plan,'_osdi_chunk_host_read_ids',())
            entered = monotonic_ns() if reads else None
            result = complete(plan,event)
            try:
                for receipt in reads:
                    self.write('chunk_host_backing_read_completed',completion_enter_monotonic_ns=entered,**receipt)
            except Exception:
                log.exception('Cannot record completed tracked Host read')
            return result

        quarantine = plan_type.quarantine_dma
        def observed_quarantine(plan, error):
            plan._osdi_published_hq_reads = {}
            return quarantine(plan, error)

        plan_type.begin_dma,plan_type.complete_dma = observed_begin,observed_complete
        plan_type.quarantine_dma = observed_quarantine

    def bind(self,plan):
        context = plan.context
        if not all(k in context for k in ('rid','attempt_id','anchor')) or not plan.started:
            return
        from published_history import bind_verified
        bindings = defaultdict(list)
        published_hq = {}
        published_counts = Counter()
        with self.lock,self.registry._lock:
            for source in plan.sources:
                match = self.by_frame.get(source.key)
                if match is None:
                    continue
                commit,member = match
                slot = source.request.metadata['slot']
                if (self.registry._generation.get(source.key)!=member['generation']
                        or slot!=member['host_slot'] or source.value.data_ptr()!=source.key[1]
                        or source.lease is not None and (source.lease.generation!=member['generation']
                                                         or source.lease.source!='sealed')
                        or source.representation!=('int4' if source.request.code else 'raw_exact')):
                    continue
                payload_crc = header_crc(source.value) if source.request.code else None
                if payload_crc!=member['hq_payload_crc32']:
                    continue
                claim = bind_verified(self, plan, source, match, payload_crc)
                if claim is not None:
                    published_hq[source.key] = claim
                    published_counts[commit['commit_sequence']] += 1
                bindings[commit['commit_sequence']].append((commit,member|{'source_payload_crc32':payload_crc}))
            reads = []
            for matches in bindings.values():
                receipt = {k:context[k] for k in ('rid','attempt_id','anchor')} | matches[0][0]
                receipt.update(read_id=next(self.ids),ordinary_guarded=True)
                verified = published_counts[receipt['commit_sequence']]
                self.write('chunk_host_consumed_backing',frame_ack=[r[1] for r in matches],
                           versioned_published_hq_frames=verified,**receipt)
                reads.append(receipt)
            plan._osdi_chunk_host_read_ids = reads
            plan._osdi_published_hq_reads = published_hq
