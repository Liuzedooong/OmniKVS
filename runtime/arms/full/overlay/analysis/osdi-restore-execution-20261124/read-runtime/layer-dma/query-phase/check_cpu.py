"""Exercise exact pool offsets and the Q=1 fence without CUDA."""
from pathlib import Path
import importlib.util
import sys
from types import SimpleNamespace as S
import unittest
from unittest.mock import patch

from adapter import HERE, SOURCE, count_returns, mark_shared_slab_decline, pool_source


sys.path[:0] = [str(HERE.parent/'service'),str(HERE.parents[3]/'osdi-natural-agent-critical-path-20261124')]
scratch = {'__name__':'phase_pool_cpu'}
sys.modules['phase_pool_cpu'] = pool = type(sys)('phase_pool_cpu')
pool.__dict__.update(scratch)
exec(compile(count_returns(pool_source(SOURCE.read_text())),str(SOURCE),'exec'),pool.__dict__)


class View:
    device = 'gpu'

    def view(self,*_):
        return self


class Fence:
    def __init__(self):
        self.ready = False

    def record(self,stream):
        stream.finished = self

    def query(self):
        return self.ready


def local_module(events,stream):
    torch = S(bfloat16=0,float32=1,cuda=S(current_stream=lambda _dev: stream,Event=Fence))
    resident = S(write=lambda key,**record:events.append((key,record)))
    with patch.dict(sys.modules,{'torch':torch,'resident':resident}):
        spec = importlib.util.spec_from_file_location('phase_cpu',HERE/'query_phase.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class Pool(unittest.TestCase):
    def test_shrink_preserves_offset_and_coalesces_new_tail(self):
        alloc = pool.HostLeasePool(65536)
        owner, = alloc.try_reserve_many((49152,))
        shared = alloc.retain(owner)
        with self.assertRaises(ValueError):
            alloc.shrink(owner,16000)
        alloc.release(shared)
        new = alloc.shrink(owner,16000)
        self.assertEqual((owner.lease_id,owner.offset),(new.lease_id,new.offset))
        self.assertEqual(alloc.snapshot()['largest_free_block'],49152)
        with self.assertRaises(ValueError):
            alloc.release(owner)
        peer, = alloc.try_reserve_many((48000,))
        self.assertEqual(peer.offset,16384)
        alloc.release(peer)
        alloc.release(new)
        self.assertEqual(alloc.snapshot()['largest_free_block'],65536)

    def test_never_returns_uncertain_device_range(self):
        alloc = pool.HostLeasePool(65536)
        owner, = alloc.try_reserve_many((49152,))
        alloc.quarantine(owner,RuntimeError('unknown'))
        with self.assertRaises(ValueError):
            alloc.shrink(owner,32768)
        self.assertEqual(alloc.snapshot()['quarantined_bytes'],49152)

    def test_compact_views_precede_shrink_but_return_waits_for_fence(self):
        import threading
        calls=[]
        notes=[]
        stream = S(wait_event=calls.append)
        runtime = local_module(notes,stream)
        alloc = pool.HostLeasePool(196608)
        owner, = alloc.try_reserve_many((163840,))
        prior = object()
        class Lease(S):
            def view(self,offset,bytes_):
                calls.append((offset,bytes_))
                return View()

        backing=S(gpu_temp=alloc,_gpu_cv=threading.Condition())
        lease = Lease(backup=backing,lease=owner)
        obj = dict(id='test',last_use={0:prior},prefill_query_workspace=(lease,32768))
        self.assertFalse(runtime.retire(obj))
        self.assertIsInstance(obj['partial_out'],View)
        self.assertEqual(calls,[(32768,36864),(69632,288),prior])
        self.assertEqual(lease.lease.size,163840)
        stream.finished.ready=True
        self.assertTrue(runtime.retire(obj))
        self.assertEqual(lease.lease.size,32768+40960)
        self.assertEqual(notes[0][1]['freed_gg_bytes'],90112)
        self.assertTrue(runtime.retire(obj))
        self.assertEqual(len(notes),1)
        alloc.release(lease.lease)
        self.assertEqual(alloc.snapshot()['used_bytes'],0)

    def test_dma_shortfall_requires_a_real_capacity_crossing(self):
        from layer_dma_plan import debit_bytes
        runtime = local_module([], S())
        pages, ordinary_frame, output_start = 151, 170467328, 179355648
        before, capacity = 266113024, 448 * 2**20
        dma = S(pages=pages, normal=ordinary_frame)
        lease = S(lease=S(size=before), backup=S(gpu_temp=S(capacity=capacity)))
        self.assertGreater(before + ordinary_frame + debit_bytes(pages), capacity)
        self.assertLess(output_start + runtime.ONE_QUERY_BYTES + ordinary_frame + debit_bytes(pages), capacity)

        def stage(size, bound=2352, dma_handle=dma):
            lease.lease.size = size
            owner = dict(shape=S(query_bound=bound), layer_dma=dma_handle)
            runtime.remember_dma_shortfall(owner, lease, output_start)
            return owner

        with patch.object(runtime, 'ENABLED', True):
            owner = stage(before)
            self.assertEqual(owner['prefill_query_workspace'], (lease, output_start))
            with patch.object(runtime, 'retire', side_effect=(False, True)):
                self.assertEqual(runtime.ready_for_dma(owner), {})
                self.assertIs(runtime.ready_for_dma(owner), owner)
            self.assertNotIn('prefill_query_workspace', stage(180000768))
            self.assertNotIn('prefill_query_workspace', stage(before, bound=1))
            self.assertNotIn('prefill_query_workspace', stage(before, dma_handle=None))
            lease.backup.gpu_temp.capacity = 400 * 2**20
            self.assertNotIn('prefill_query_workspace', stage(before))
        self.assertNotIn('prefill_query_workspace', stage(before))

    def test_rearm_once_when_a_real_return_enables_the_dma_reserve(self):
        from layer_dma_plan import debit_bytes
        notes = []
        runtime = local_module(notes, S())
        allocator = pool.HostLeasePool(448 * 2**20)
        first, = allocator.try_reserve_many((193093632,))
        primary, = allocator.try_reserve_many((178769920,))
        last, = allocator.try_reserve_many((87400448,))
        dma = S(attempted=True, lease=None, pages=151, normal=170467328,
                phase_gg_declined_at=allocator._return_epoch,
                primary=S(backup=S(gpu_temp=allocator), lease=primary))
        owner = dict(id='focus', layer_dma=dma, decode_dma_retry_on_gg_return=True)
        self.assertIs(runtime.ready_for_dma(owner), owner)
        self.assertTrue(dma.attempted)
        allocator.release(last)
        self.assertIs(runtime.ready_for_dma(owner), owner)
        self.assertTrue(dma.attempted)
        self.assertEqual(notes, [])
        allocator.release(first)
        self.assertIs(runtime.ready_for_dma(owner), owner)
        self.assertFalse(dma.attempted)
        self.assertNotIn('decode_dma_retry_on_gg_return', owner)
        self.assertEqual(notes[0][0], 'missing_suffix_dma_rearmed')
        self.assertEqual(notes[0][1]['staging_bytes'], debit_bytes(151))
        dma.attempted = True
        self.assertIs(runtime.ready_for_dma(owner), owner)
        self.assertTrue(dma.attempted)
        self.assertEqual(len(notes), 1)
        allocator.release(primary)
        self.assertEqual(allocator.snapshot()['used_bytes'], 0)

    def test_only_gg_decline_can_arm_the_retry(self):
        before = (HERE.parent/'service/layer_dma_runtime.py').read_text()
        after = mark_shared_slab_decline(before)
        compile(after, '<dma relay>', 'exec')
        self.assertEqual(after.count('self.phase_gg_declined_at = returned'), 1)
        self.assertLess(after.index('returned = backup.gpu_temp._return_epoch'),
                        after.index('lease = SharedSlabLease.try_acquire'))
        self.assertLess(after.index('self.phase_gg_declined_at = returned'),
                        after.index("reason='shared_slab'"))
        self.assertLess(after.index("reason='shared_slab'"), after.index("reason='host_pointer_slab'"))

    def test_full_source_ranges_copy_each_kv_frame_once_in_logical_order(self):
        from layer_dma_plan import BLOCK, FRAME_BLOCKS, FRAME_BYTES, Frame
        phase = local_module([],S())
        mocked = {'torch':S(),'resident':S(),'query_phase':phase,'missing_suffix.mapped':S(expand=None)}
        with patch.dict(sys.modules,mocked):
            spec = importlib.util.spec_from_file_location('full_source_cpu',HERE/'gg_full_source.py')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        banks=((Frame(1,8*FRAME_BYTES,2*FRAME_BYTES),Frame(1,8*FRAME_BYTES,0)),
               (Frame(2,8*FRAME_BYTES,4*FRAME_BYTES),Frame(2,8*FRAME_BYTES,FRAME_BYTES)))
        entries = module.full_ranges(banks)
        self.assertEqual(entries,{
            1:([2*FRAME_BLOCKS,0],[0,FRAME_BLOCKS],[FRAME_BLOCKS]*2),
            2:([4*FRAME_BLOCKS,FRAME_BLOCKS],[2*FRAME_BLOCKS,3*FRAME_BLOCKS],[FRAME_BLOCKS]*2)})
        self.assertEqual(sum(n*BLOCK for _,_,n_list in entries.values() for n in n_list),4*FRAME_BYTES)


if __name__=='__main__':
    unittest.main()
