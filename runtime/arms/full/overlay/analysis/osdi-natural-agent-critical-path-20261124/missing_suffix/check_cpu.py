"""Regression checks for physical slab leases and source-only partial admission."""
from pathlib import Path
import sys
from threading import Condition
from types import SimpleNamespace as S
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2] / 'rev15' / 'backend-a1' / 'experimental')]

from rev15_resources import HostLeasePool
from missing_suffix.geometry import GG_SLAB_BYTES, PAGE, Shape, SharedSlabLease
from missing_suffix.source import select


MIB = 1024**2
MAMBA = 'mamba'


class Indices(list):
    def tolist(self):
        return list(self)


class Core:
    def __init__(self):
        self.prefix = {20: [], 30: ['rawA', 'rawB'], 40: ['rawA', 'rawB', 'hostA']}
        self.owned = {20: ['rawA', 'rawB'], 30: ['hostA'], 40: ['hostB']}
        self.kv = S(host_indices=Indices([*range(512, 768), *range(256)]), nodes_to_load=[30, 40])
        self.state = S(host_indices=[17], nodes_to_load=[40])

    @staticmethod
    def is_root(node):
        return node == 0

    @staticmethod
    def component_has_host_value_only(anchor, kind):
        return anchor == 40 and kind == MAMBA

    def build_load_back_spec(self, anchor):
        assert anchor == 40
        return self.kv, {MAMBA: [self.state]}

    def get_last_hash_value(self, node):
        return self.owned[node][-1]

    def get_prefix_hash_values(self, node):
        return self.prefix[node].copy()

    def get_hash_values(self, node):
        return self.owned[node].copy()


def request_and_tree():
    core = Core()
    tree = S(page_size=PAGE, tree_core=core, is_chunk_cache=lambda: False, supports_swa=lambda: False)
    req = S(best_match_node=40, last_node=20, cache_request_handle=S(rid='r'),
            prefix_indices=list(range(4096, 4608)), host_hit_length=512, rid='r',
            full_untruncated_fill_ids=[1]*1039)
    return tree, req


def acquire_pool():
    return S(config=S(mode='GG'), gpu_temp=HostLeasePool(GG_SLAB_BYTES),
             gpu_slab=S(nbytes=GG_SLAB_BYTES), _gpu_cv=Condition(), _error=None)


class MissingSuffixCPU(unittest.TestCase):
    def test_budget_uses_only_missing_and_keeps_native_tail_and_growth(self):
        shape = Shape(80_384, 33_280, 2_464)
        self.assertEqual(shape.endpoint, 113_664)
        self.assertEqual(shape.packed_budget(36_364), 3_084)
        self.assertEqual(shape.workspace_bytes, 130*MIB)
        self.assertEqual(shape.partial_output_bytes, 3*2464*24*256*2)
        self.assertEqual(shape.merge_lse_bytes, 3*2464*24*4)
        self.assertEqual(shape.packed_budget(36_364) - 1162.816, 1921.184)
        with self.assertRaises(ValueError):
            shape.packed_budget(3000)
        with self.assertRaises(ValueError):
            Shape(80_385, 33_280, 2_464)

    def test_accepts_discontiguous_host_pages_and_legitimate_host_page_zero(self):
        tree, req = request_and_tree()
        proposal, kv, state = select(tree, req, MAMBA)
        self.assertEqual(proposal.shape, Shape(512, 512, 15))
        self.assertEqual(proposal.host_nodes, (30, 40))
        self.assertEqual(proposal.state_slot, 17)
        self.assertEqual(proposal.host_slots[256], 0)
        self.assertIs(kv, tree.tree_core.kv)
        self.assertIs(state, tree.tree_core.state)

    def test_rejects_wrong_hash_link_and_physical_host_overlap(self):
        tree, req = request_and_tree()
        tree.tree_core.prefix[40] = ['rawA', 'rawB', 'different']
        self.assertIsNone(select(tree, req, MAMBA))
        tree.tree_core.prefix[40] = ['rawA', 'rawB', 'hostA']
        tree.tree_core.kv.host_indices[256:] = range(512, 768)
        self.assertIsNone(select(tree, req, MAMBA))

    def test_revalidates_alternate_native_transfer_and_exact_attempt(self):
        tree, req = request_and_tree()
        transfers = tree.tree_core.build_load_back_spec(req.best_match_node)
        self.assertIsNotNone(select(tree, req, MAMBA, transfers=transfers))
        req.cache_request_handle = S(rid='stale')
        self.assertIsNone(select(tree, req, MAMBA, transfers=transfers))

    def test_shared_slab_keeps_true_encoder_frame_room_without_probe_high_water(self):
        backup = acquire_pool()
        pool = backup.gpu_temp
        active, = pool.try_reserve_many([64*MIB])
        lease = SharedSlabLease.try_acquire(backup, 140*MIB, 96*MIB)
        self.assertIsNotNone(lease)
        self.assertEqual(pool.snapshot()['used_bytes'], 204*MIB)
        self.assertEqual(pool.snapshot()['peak_used_bytes'], 204*MIB)
        second, = pool.try_reserve_many([96*MIB])
        self.assertNotEqual(second.offset, lease.lease.offset)
        blocked = SharedSlabLease.try_acquire(backup, 133*MIB, 96*MIB)
        self.assertIsNone(blocked)
        lease.release()
        pool.release(active)
        pool.release(second)
        self.assertEqual(pool.snapshot()['used_bytes'], 0)

    def test_failed_cuda_event_quarantines_slab_range(self):
        backup = acquire_pool()
        lease = SharedSlabLease.try_acquire(backup, 16*MIB, 96*MIB)
        def bad_event():
            raise RuntimeError('CUDA exception')
        with self.assertRaisesRegex(RuntimeError, 'CUDA exception'):
            lease.release(S(synchronize=bad_event))
        self.assertTrue(lease.closed)
        self.assertEqual(backup.gpu_temp.snapshot()['used_bytes'], 16*MIB)
        backup.gpu_temp.resolve_quarantine(lease.lease, safe_to_reuse=True)
        self.assertEqual(backup.gpu_temp.snapshot()['used_bytes'], 0)


if __name__ == '__main__':
    unittest.main()
