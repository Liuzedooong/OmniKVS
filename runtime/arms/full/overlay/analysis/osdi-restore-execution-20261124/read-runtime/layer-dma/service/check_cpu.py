"""CPU contracts for exact frame ordering, optional reserve and stream lifecycle."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
NATURAL = HERE.parents[3] / 'osdi-natural-agent-critical-path-20261124'
sys.path.insert(0, str(NATURAL))
from layer_dma_plan import (BLOCK, FRAME_BYTES, LAYERS, STAGE_BLOCKS, Frame, debit_bytes, encoded_payload_digest,
                            layer_ranges, payload_bytes, storage_ranges)


class Layout(unittest.TestCase):
    def test_irregular_two_bank_order_retains_semantic_page_ordinal(self):
        k = (4*FRAME_BYTES, BLOCK, 9*FRAME_BYTES)
        v = (BLOCK, 3*FRAME_BYTES, 6*FRAME_BYTES)
        storage = storage_ranges(tuple(tuple(Frame(b,20*FRAME_BYTES,base) for base in rows)
                                       for b,rows in enumerate((k,v))))
        for layer in (0, LAYERS-1):
            shape = {}
            for b, group in storage.items():
                src,dst,n = layer_ranges(group, layer)
                for a, z, num in zip(src,dst,n):
                    self.assertNotIn(z,shape)
                    shape[z] = b,a,num
            for b, raw in enumerate((k,v)):
                for position, off in enumerate(raw):
                    logical = (b*len(raw) + position) * STAGE_BLOCKS
                    self.assertEqual(shape[logical+1], (b,off//BLOCK+1+32*layer,32))
                    self.assertEqual(shape[logical+33], (b,off//BLOCK+1+512+layer,1))

    def test_malformed_or_unsynchronized_source_fails_closed(self):
        valid = Frame(1, 8*FRAME_BYTES, 0)
        distinct = Frame(2, 8*FRAME_BYTES, FRAME_BYTES)
        bad = Frame(1, 8*FRAME_BYTES, 10)
        overlap = Frame(1, 8*FRAME_BYTES, BLOCK)
        for banks in (((valid,), (valid,)), ((valid,), (bad,)), ((valid,), (overlap,)),
                      ((valid, distinct), (distinct, valid)), ((valid,), ())):
            with self.assertRaises(ValueError):
                storage_ranges(banks)

    def test_live_footprint(self):
        self.assertEqual(LAYERS*payload_bytes(114), 493_092_864)
        self.assertEqual(debit_bytes(114),63_508_480)
        self.assertLessEqual(debit_bytes(114)+199_524_352+170_467_328,448*2**20)

    def test_source_digest_ignores_header_padding_but_covers_symbols_scales_and_bank_order(self):
        key, value = bytearray(FRAME_BYTES), bytearray(FRAME_BYTES)
        value[BLOCK] = 2
        key_view, value_view = memoryview(key), memoryview(value)
        source = ((key_view,), (value_view,))
        base = encoded_payload_digest(source)
        key[BLOCK - 1] = 1
        self.assertEqual(encoded_payload_digest(source),base)
        self.assertNotEqual(encoded_payload_digest(source[::-1]),base)
        key[BLOCK] = 1
        self.assertNotEqual(encoded_payload_digest(source),base)
        key[BLOCK] = 0
        key[-1] = 1
        self.assertNotEqual(encoded_payload_digest(source),base)


class StreamModel:
    def __init__(self):
        self.sync = 0
        self.stream = self.make_stream('copy')
        self.compute = self.make_stream('compute')
        self.active = self.compute
        self.events = []

    def make_stream(self, name):
        return SimpleNamespace(cuda_stream=name, wait_event=lambda e: self.events.append(('wait',name,e.version)))

    @contextmanager
    def select(self, stream):
        old, self.active = self.active, stream
        try:
            yield
        finally:
            self.active = old

    def event(self):
        model = self

        class Event:
            version = 0

            def record(self, stream):
                self.version += 1
                model.events.append(('record',stream.cuda_stream,self.version))

            def query(self):
                return True

            def synchronize(self):
                model.sync += 1

            def elapsed_time(self, other):
                assert self.version and other.version
                return 0.25

        return Event()


def runtime():
    import importlib.util
    model = StreamModel()
    torch = SimpleNamespace(cuda=SimpleNamespace(
        stream=model.select,current_stream=lambda _device: model.active))
    torch.cuda.Event = lambda **_opts: model.event()
    resident = SimpleNamespace(write=lambda *args,**kwargs: None)

    class Kernel:
        def __getitem__(self, _):
            return lambda *args,**kwargs: model.events.append(('inverse',model.active.cuda_stream))

    with patch.dict(sys.modules, {'torch':torch, 'resident':resident,
                                  'missing_suffix.mapped':SimpleNamespace(inverse=Kernel())}):
        path = HERE / 'layer_dma_runtime.py'
        spec = importlib.util.spec_from_file_location('test_layer_dma_runtime', path)
        impl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(impl)
    return impl, model


class Lifetime(unittest.TestCase):
    def controller(self, transfer=None):
        impl, model = runtime()
        transfer = transfer or (lambda *args: model.events.append(('copy',model.active.cuda_stream)))
        backup = SimpleNamespace(gpu_temp=SimpleNamespace(snapshot=lambda:{}))
        primary = SimpleNamespace(lease=SimpleNamespace(lease_id=1),backup=backup)
        dma = impl.LayerDMA('test',primary,170467328,
                           114, ((None,[([],[],[])]*LAYERS),), transfer)
        dma.lease = SimpleNamespace(quarantine=lambda e: model.events.append(('quarantine',str(e))))
        class Addresses(list):
            device = 'cuda:0'
        dma.attempted = True
        dma.addresses = Addresses(((0,0),(0,0)))
        dma.slots = (0,1)
        dma.stream = model.stream
        dma.tail = model.event()
        dma.ready = [model.event(),model.event()]
        dma.used = [model.event(),model.event()]
        dma.was_read = [False,False]
        return impl, dma, model

    def test_two_complete_steps_do_not_sync_on_cpu(self):
        impl, dma, model = self.controller()
        work = type('Views',(list,),{'device':'cuda:0'})([0,0])
        for _ in range(2):
            with impl.execute_step(dict(layer_dma=dma)):
                for layer in range(LAYERS):
                    dma.expand(layer, work)
        self.assertEqual((dma.steps,dma.copy_layers,model.sync),(2,32,0))
        self.assertEqual(len([e for e in model.events if e[:2] == ('wait','compute')]), 32)
        self.assertEqual(len([e for e in model.events if e[:2] == ('wait','copy')]), 30)

    def test_first_layer_probe_reuses_completion_events_without_cpu_sync(self):
        impl, dma, model = self.controller()
        dma.timing = impl.FirstLayerTiming()
        work = type('Views',(list,),{'device':'cuda:0'})([0,0])
        with impl.execute_step(dict(layer_dma=dma)):
            for layer in range(LAYERS):
                dma.expand(layer, work)
        actual = dma.timing.result()
        self.assertEqual(set(actual['cpu_ms']),{'range_copy_submit_ms','inverse_submit_ms','wait_enqueue_ms'})
        self.assertEqual(actual['cuda_ms'],{'range_copy':.25,'wait':.25,'inverse':.25})
        self.assertEqual(model.sync,0)

    def test_live_digest_uses_actual_prepared_frames_and_preserves_restore_arguments(self):
        import importlib.util
        impl, _ = runtime()
        with patch.dict(sys.modules, {'torch':SimpleNamespace(), 'resident':SimpleNamespace(),
                                     'layer_dma_runtime':impl, 'rev3_int4_cpu':SimpleNamespace(HEADER=None)}):
            path = HERE / 'layer_dma_warmup.py'
            spec = importlib.util.spec_from_file_location('test_layer_dma_warmup', path)
            warm = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(warm)

        class Prepared(dict):
            pass

        class Value:
            nbytes = FRAME_BYTES

            def __init__(self, pointer):
                self.pointer = pointer

            def data_ptr(self):
                return self.pointer

            def reshape(self, _size):
                return self

        k, v = SimpleNamespace(code=1), SimpleNamespace(code=1)
        frames = {40:(None,k,8), 10:(None,k,2), 70:(None,v,1), 80:(None,v,6)}
        actual = Prepared({key:SimpleNamespace(representation='int4',value=Value(key)) for key in frames})
        seen = []

        def prepare(frames, context, *, bounded):
            seen.append((list(frames),context,bounded))
            return actual

        restore = SimpleNamespace(prepare=prepare)
        warm.install_live_digest(restore)
        with patch.dict(os.environ, {'MISSING_SUFFIX_TARGET_RID':'live'}), patch.object(warm, 'effective_digest',
                side_effect=lambda banks:{'sha256':str(impl.source_ptrs(banks))}) as digest:
            self.assertIs(restore.prepare(frames,dict(rid='other'),bounded=True),actual)
            digest.assert_not_called()
            self.assertIs(restore.prepare(frames,dict(rid='live'),bounded=False),actual)
            self.assertEqual(actual.layer_dma_digest,(((40,10),(70,80)),{'sha256':'((40, 10), (70, 80))'}))
        self.assertEqual(seen,[([40,10,70,80],dict(rid='other'),True),([40,10,70,80],dict(rid='live'),False)])

    def test_no_headroom_preserves_mapping_without_retries(self):
        _, dma, model = self.controller()
        dma.lease, dma.attempted = None, False
        shared_lease = sys.modules['missing_suffix.geometry'].SharedSlabLease
        with patch.object(shared_lease, 'try_acquire', return_value=None) as allocate:
            self.assertFalse(dma.begin())
            self.assertFalse(dma.begin())
            allocate.assert_called_once_with(dma.primary.backup,debit_bytes(114),dma.normal)
        self.assertEqual(model.events,[])

    def test_busy_host_pointer_pool_releases_gg_and_stays_mapped(self):
        _, dma, _ = self.controller()
        dma.lease, dma.attempted = None, False
        released = []
        gpu_loan = SimpleNamespace(release=lambda:released.append('gpu'))
        host = SimpleNamespace(try_reserve_many=lambda n:None,snapshot=lambda:{})
        dma.primary.backup.pool = host
        shared_lease = sys.modules['missing_suffix.geometry'].SharedSlabLease
        with patch.object(shared_lease, 'try_acquire', return_value=gpu_loan) as borrow:
            self.assertFalse(dma.begin())
            self.assertFalse(dma.begin())
            borrow.assert_called_once()
        self.assertIsNone(dma.lease)
        self.assertIsNone(dma.pointer_lease)
        self.assertEqual(released,['gpu'])

    def test_failure_after_copy_always_tracks_tail(self):
        def fail(*args):
            raise RuntimeError('some copies already submitted')
        _, dma, model = self.controller(fail)
        with self.assertRaises(RuntimeError):
            dma.begin()
        self.assertTrue(dma.tail_recorded)
        self.assertEqual(model.events[-1], ('record','copy',1))
        with self.assertRaisesRegex(RuntimeError, 'unsafe layered DMA lifetime'):
            dma.finish_copy()


if __name__ == '__main__':
    unittest.main()

