"""CPU regression for strict FULL accounting, an actual radix edge, and pin handoff."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.admission import ancestors, try_after_denial, widened_ticket
import missing_suffix
from missing_suffix import source


@dataclass
class Transfer:
    host_indices: object
    nodes_to_load: list
    name: str = "FULL"


class Verdict(Enum):
    OTHER = 1
    NO_TOKEN = 2
    CONTINUE = 3


class PrefillBudget:
    def __init__(self, tree):
        self.tree = tree

    @property
    def remaining_total(self):
        return self.tree.full_evictable_size() - 117.184


class Tree:
    def __init__(self, edge, other_pin):
        self.page_size = 256
        self.tree_core = self
        self._binding = self
        self.edges = {241: 76_288, 243: 4_096, 253: 33_280}
        self.data = torch.arange(80_384, dtype=torch.int64) + 256
        self.snap = torch.arange(4096, dtype=torch.int64) + 33_280
        self.edge = edge
        self.other_pin = other_pin
        self.temp = None
        self.cache_controller = NS(l2_transfer_engine=NS(rev9_restore=NS(collect=lambda *_: {})))
        self.aux = {"state": [Transfer(torch.tensor([434]), [253], "state")]}
        self.kv = Transfer(torch.arange(33_280), [253])

    def is_root(self, n): return n == 0
    def supports_swa(self): return False
    def is_chunk_cache(self): return False
    def get_node_key_lengths(self, ns): return [self.edges[n] for n in ns]
    def get_component_device_value(self, n, _): return self.data[-4096:] if n == 243 else None
    def get_last_hash_value(self, n): return self.get_hash_values(n)[-1]
    def get_hash_values(self, n):
        s = len(self.get_prefix_hash_values(n))
        return [str(i) for i in range(s, s + self.edges[n] // 256)]
    def get_prefix_hash_values(self, n):
        return [str(i) for i in range({241: 0, 243: 298, 253: 314}[n])]
    def is_backuped(self, n): return self.edge and n == 243
    def validate_buffer_backup(self, n, _): return NS(parent_node_id=241) if n == 243 else None
    def rev15_pending_host_frames(self, n): return (self.snap,) if n == 243 else None
    def component_has_host_value_only(self, n, c): return n == 253 and c == "state"
    def build_load_back_spec(self, anchor): return self.kv, self.aux
    def full_evictable_size(self): return 1280 if self.temp == 243 or self.other_pin else 5376

    @contextmanager
    def lock(self, node):
        assert self.temp is None
        self.temp = node
        try:
            yield
        finally:
            assert self.temp == node
            self.temp = None


def admission_case(*, backup=True, shared=False, outcome=Verdict.CONTINUE):
    tree = Tree(backup, shared)
    r = NS(rid="target", best_match_node=253, last_node=243, prefix_indices=tree.data,
           host_hit_length=33_280, full_untruncated_fill_ids=range(115_120), cache_request_handle=NS(rid="target", attempt_id=0))
    a = NS(tree_cache=tree, memory_budget=PrefillBudget(tree), token_to_kv_pool_allocator=NS(available_size=lambda: 0),
           can_run_list=[], _lock_node=tree.lock)
    logs = []
    component = NS(MAMBA="state", FULL="FULL")
    stub = NS(ACTIVE={}, write=lambda event, **kw: logs.append((event, kw)))
    calls = []

    def stage(adder, req, total, reserved, args, verdict, **kwargs):
        prop, kv, _ = kwargs["choice"]
        calls.append(prop)
        assert tree.temp == req.last_node == 241 and req.prefix_indices.numel() == 76_288
        assert args["host_hit_length"] == 37_376 and kv.nodes_to_load == [243, 253]
        assert tuple(kv.host_indices[:4096].tolist()) == tuple(tree.snap.tolist())
        assert prop.shape.endpoint == 113_664 and total - prop.shape.missing == 3_084
        if outcome == Verdict.CONTINUE:
            adder.can_run_list.append(req)
        return outcome

    with patch.dict(sys.modules, {
        "sglang.srt.mem_cache.unified_cache.components.base": NS(ComponentType=component),
        "resident": stub, "rev9_async_host": NS(),
    }), patch.object(missing_suffix, "execution", NS(PENDING={}, TARGET="", try_admission=stage), create=True):
        with ExitStack() as pin:
            pin.enter_context(tree.lock(243))
            result = try_after_denial(a, r, 36_364, 0, {}, Verdict, pin)
    assert tree.temp is None
    if not backup or shared:
        assert result is Verdict.NO_TOKEN and not calls and not logs
    elif outcome is Verdict.OTHER:
        assert result is Verdict.OTHER and len(calls) == 1 and not logs
    else:
        assert result is Verdict.CONTINUE and len(calls) == 1 and len(logs) == 1
        assert logs[0][1]["real_free_plus_evictable_gain"] == 4096
        assert r.last_node == 241
        return
    assert r.last_node == 243 and r.prefix_indices is tree.data and r.host_hit_length == 33_280


def ticket_case():
    tree = NS(cache_controller=NS(mem_pool_host=NS(entry_map={"FULL": NS(host_pool="bank")})))
    seen = []
    class Restore:
        def collect(self, owner, anchor): return {"primary": 4}
        def get(self, owner, request, anchor):
            seen.append(self.collect(owner, anchor))
            assert self.collect(owner, anchor + 1) == {"primary": 4}
            return "ticket", 0
    restore = Restore()
    module = NS(rows_for=lambda p, slots: [NS(slots=slots)], frame_key=lambda g, s: s)
    with patch.dict(sys.modules, {"rev9_async_host": module}):
        scoped = widened_ticket(restore, NS(name="FULL", host_indices=[7, 8]))
        assert scoped(tree, object(), 253) == ("ticket", 0)
    assert set(seen[0]) == {"primary", 7, 8} and restore.collect(tree, 253) == {"primary": 4}


if __name__ == "__main__":
    admission_case()
    admission_case(backup=False)
    admission_case(shared=True)
    admission_case(outcome=Verdict.OTHER)
    ticket_case()
    print("PASS CPU ancestor selection, exact FULL predicate, shared-owner refusal, pending rollback, scoped ticket")
