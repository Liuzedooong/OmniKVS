"""One upload of the complete compact K/V source inside the existing GG slab."""
import os

import torch

import resident
from layer_dma_plan import BLOCK, FRAME_BLOCKS, FRAME_BYTES, STAGE_BLOCKS, Frame, storage_ranges
from missing_suffix.geometry import LAYERS, SharedSlabLease, align
from missing_suffix.mapped import expand
from query_phase import retire


KEEP_FULL = os.environ.get('OSDI_GG_KEEP_FULL_COMPRESSED','0') == '1'


def describe(obj,banks,primary,normal,holder):
    if KEEP_FULL:
        obj['gg_full_description'] = banks,primary,normal,holder


def choose(obj):
    if not retire(obj):
        return {}
    description = obj.pop('gg_full_description',None)
    if description is not None:
        banks,primary,normal,holder = description
        source = FullSource(obj['id'],banks,primary,normal)
        if source.allocate():
            obj['layer_dma'] = holder.layer_dma = source
    return obj


class FullSource:
    def __init__(self,rid,banks,primary,normal):
        self.rid,self.banks,self.primary,self.normal = rid,banks,primary,normal
        self.backup = primary.backup
        self.pages = len(banks[0])
        self.active = False
        self.steps = 0
        self.failed = None
        self.finished_upload = None

    def allocate(self):
        self.frame_bytes = 2*self.pages*FRAME_BYTES
        self.pointer_bytes = 2*self.pages*8
        storage,frames = {}, []
        for bank in self.banks:
            base_bank = []
            for tensor in bank:
                raw = tensor.untyped_storage()
                p = raw.data_ptr()
                storage[p] = raw
                base_bank.append(Frame(p,raw.nbytes(),tensor.data_ptr()-p))
            frames.append(tuple(base_bank))
        try:
            entries = full_ranges(tuple(frames))
            self.transfers = []
            for address, spans in entries.items():
                raw = storage[address]
                view = torch.empty(0,dtype=torch.uint8).set_(raw,0,(raw.nbytes()//BLOCK,BLOCK),(BLOCK,1))
                if not view.is_pinned():
                    raise ValueError('source is not registered')
                self.transfers.append((view,*spans))
        except (ValueError,RuntimeError):
            resident.write('missing_suffix_gg_full_deferred',rid=self.rid,reason='source_storage')
            return False
        self.lease = SharedSlabLease.try_acquire(self.backup,self.frame_bytes+align(self.pointer_bytes),self.normal)
        if self.lease is None:
            resident.write('missing_suffix_gg_full_deferred',rid=self.rid,reason='shared_slab',
                           source_bytes=self.frame_bytes,ordinary_frame_bytes=self.normal)
            return False
        try:
            pointer = self.backup.pool.try_reserve_many((self.pointer_bytes,))
        except BaseException:
            self.lease.release()
            raise
        if pointer is None:
            self.lease.release()
            resident.write('missing_suffix_gg_full_deferred',rid=self.rid,reason='host_pointer_slab')
            return False
        self.host, = pointer
        try:
            self.encoded = self.lease.view(0,self.frame_bytes).view(-1,BLOCK)
            self.addresses = self.lease.view(self.frame_bytes,self.pointer_bytes).view(torch.int64).view(2,-1)
            self.pointer_host = self.backup.slab.narrow(0,self.host.offset,self.pointer_bytes).view(torch.int64)
            self.pointer_host.copy_(torch.tensor([self.encoded.data_ptr()+i*FRAME_BYTES
                                                  for i in range(2*self.pages)],dtype=torch.int64))
            self.stream = torch.cuda.Stream(device=self.encoded.device)
            self.finished_upload = torch.cuda.Event()
            resident.write('missing_suffix_gg_full_leased',rid=self.rid,lease_id=self.lease.lease.lease_id,
                           primary_lease_id=self.primary.lease.lease_id,staging_bytes=self.lease.lease.size,
                           host_pointer_lease_id=self.host.lease_id,host_pointer_charged_bytes=self.host.size,
                           frame_bytes=self.frame_bytes,source_storages=len(self.transfers),
                           native_pages_added=0,slab=self.backup.gpu_temp.snapshot())
        except BaseException as exc:
            self.quarantine(exc)
            raise
        return True

    def begin(self):
        from sgl_kernel.kvcacheio import transfer_embedding_ranges_direct

        self.compute = torch.cuda.current_stream(self.encoded.device)
        try:
            if self.active or self.failed is not None:
                raise RuntimeError('duplicate or poisoned complete source replay')
            if self.steps == 0:
                with torch.cuda.stream(self.stream):
                    try:
                        self.addresses.copy_(self.pointer_host.view_as(self.addresses),non_blocking=True)
                        for src, first, destination, size in self.transfers:
                            transfer_embedding_ranges_direct(src,self.encoded,first,destination,size)
                    finally:
                        self.finished_upload.record(self.stream)
            self.compute.wait_event(self.finished_upload)
            self.active,self.next_layer = True,0
            return True
        except BaseException as exc:
            self.failed = exc
            raise

    def expand(self,layer,output):
        if (not self.active or layer!=self.next_layer
                or torch.cuda.current_stream(output.device).cuda_stream!=self.compute.cuda_stream):
            raise RuntimeError('complete GG source lost layer order')
        expand(self.addresses,layer,output)
        self.next_layer += 1

    def finish_copy(self):
        if self.failed is not None:
            raise RuntimeError('unsafe complete GG source') from self.failed
        if not self.finished_upload.query():
            self.finished_upload.synchronize()

    def quarantine(self,error):
        self.lease.quarantine(error)
        self.backup.pool.quarantine(self.host,error)
        self.backup.pool.release(self.host)

    def release(self):
        self.lease.release()
        self.backup.pool.release(self.host)
        resident.write('missing_suffix_gg_full_released',rid=self.rid,lease_id=self.lease.lease.lease_id,
                       primary_lease_id=self.primary.lease.lease_id,steps=self.steps,
                       layers=self.steps*LAYERS,copy_bytes_once=self.frame_bytes,
                       returned_host_pointer_bytes=self.host.size,last_copy_seen=True)


def full_ranges(banks):
    return {backing:([s for s,_ in spans], [d//STAGE_BLOCKS*FRAME_BLOCKS for _,d in spans],
                     [FRAME_BLOCKS]*len(spans)) for backing,spans in storage_ranges(banks).items()}
