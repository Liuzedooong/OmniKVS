"""Forward-scoped reads from published FULL KV pages in a static native pool."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import os
from threading import get_ident

MODE = os.environ.get("RESIDENT_MIRROR_MODE", "same-hq")
assert MODE in {"same-hq", "original-bf16", "disabled"}
PIN_IF_FITS = os.environ.get("RESIDENT_MIRROR_POLICY", "revocable") == "pin-if-fits"
MANAGER = None


@dataclass(frozen=True)
class Edge:
    node: int
    parent: int
    tokens: int
    last_hash: str
    index_value: object
    pages: tuple
    raw_pages: frozenset


@dataclass
class Snapshot:
    edges: tuple
    page_table: object
    page_ids: tuple
    revoked: set = field(default_factory=set)
    certified_hq: set = field(default_factory=set)
    reported: tuple | None = None


def host_ids(values):
    return tuple(map(int, values.to("cpu").tolist()))


class Mirror:
    def __init__(self, tree, allocator, full, device_module, emit):
        self.core = tree.tree_core
        self.allocator = allocator
        self.page = allocator.page_size
        self.full = full
        self.cuda = device_module
        self.emit = emit
        self.thread = get_ident()
        self.restored = set()
        self.live = None
        self.in_forward = False
        self.pending = {}

        # The frozen static paged allocator sends free(), free_segment() and
        # free-group flushes through this last point before handing pages back.
        old_release = allocator._release_page_ids
        old_clear = allocator.clear
        old_commit = self.core.commit_load_back

        def release(*parts):
            self.assert_scheduler_thread()
            if self.live is not None or self.pending or self.restored:
                released = {p for ids in parts for p in host_ids(ids)}
                self.invalidate(released)
            return old_release(*parts)

        def clear():
            self.assert_scheduler_thread()
            self.invalidate(None)
            return old_clear()

        def commit(node, device_indices, *args, **kwargs):
            self.assert_scheduler_thread()
            if len(device_indices):
                self.restored.update(host_ids(device_indices[::self.page] // self.page))
            return old_commit(node, device_indices, *args, **kwargs)

        allocator._release_page_ids = release
        allocator.clear = clear
        self.core.commit_load_back = commit

    def assert_scheduler_thread(self):
        if get_ident() != self.thread:
            raise RuntimeError("static mirror ownership crossed scheduler threads")

    def capture(self, node, indices):
        self.assert_scheduler_thread()
        if not len(indices) or len(indices) % self.page:
            return None
        core, page = self.core, self.page
        edges = []
        token_end = len(indices)
        try:
            while not core.is_root(node):
                tokens, = core._binding.get_node_key_lengths([node])
                if tokens > token_end or not tokens or tokens % page:
                    return None
                state = core.validate_buffer_backup(node, tokens)
                value = core.get_component_device_value(node, self.full)
                digest = core.get_last_hash_value(node)
                if state is None or value is None or len(value) != tokens or not digest:
                    return None
                if not core.is_backuped(node):
                    return None
                # Match the genuine req's ordered slot vector, not just the
                # cardinality or any global page/slot address.
                import torch
                col = value.reshape(-1, page)
                if not torch.equal(value, indices[token_end-tokens:token_end]):
                    return None
                if not torch.equal(col, col[:, :1] + torch.arange(page, device=value.device)):
                    return None
                pages = host_ids(col[:, 0] // page)
                if 0 in pages or len(set(pages)) != len(pages):
                    return None
                raw = frozenset(p for p in pages if p not in self.restored)
                edges.append(Edge(node, state.parent_node_id, tokens, digest, value, pages, raw))
                token_end -= tokens
                node = state.parent_node_id
        except (KeyError, RuntimeError, ValueError):
            return None
        if token_end or not edges:
            return None
        edges.reverse()
        ordered = tuple(p for edge in edges for p in edge.pages)
        if len(ordered) != len(set(ordered)):
            return None
        import torch
        table = (indices[::page] // page).to(torch.int32)
        return Snapshot(tuple(edges), table, ordered)

    def surviving(self, view, mode):
        self.assert_scheduler_thread()
        count = 0
        for edge in view.edges:
            try:
                state = self.core.validate_buffer_backup(edge.node, edge.tokens)
                value = self.core.get_component_device_value(edge.node, self.full)
                if (state is None or state.parent_node_id != edge.parent or value is None
                        or len(value) != edge.tokens or value.data_ptr() != edge.index_value.data_ptr()
                        or self.core.get_last_hash_value(edge.node) != edge.last_hash):
                    break
            except (KeyError, RuntimeError, ValueError):
                break
            for p in edge.pages:
                permitted = p in (view.certified_hq if mode == "same-hq" else edge.raw_pages)
                if not permitted or p in view.revoked:
                    return count
                count += 1
        return count

    def invalidate(self, released):
        if self.in_forward:
            raise RuntimeError("native release during mirror forward submission")
        if self.live is not None:
            hits = set(self.live.page_ids) if released is None else released.intersection(self.live.page_ids)
            self.live.revoked.update(hits)
        for stream_id, (event, pages) in list(self.pending.items()):
            if released is None or not pages.isdisjoint(released):
                waited = not event.query()
                if waited:
                    event.synchronize()
                del self.pending[stream_id]
                self.emit("mirror_reclaim_fenced", waited=waited,
                          overlapping_pages=len(pages) if released is None else len(pages & released))
            elif event.query():
                del self.pending[stream_id]
        if released is None:
            self.restored.clear()
        else:
            self.restored.difference_update(released)

    @contextmanager
    def reading(self, descriptor, mode):
        view = descriptor.get("mirror_snapshot")
        if view is None or mode == "disabled":
            yield
            return
        self.assert_scheduler_thread()
        assert not self.in_forward
        self.live = view
        count = self.surviving(view, mode)
        count = min(count, descriptor.get("mirror_pin_limit", count))
        current = view.page_ids[:count]
        label = (mode, count)
        if view.reported != label:
            self.emit("mirror_forward_view", rid=descriptor["id"], mode=mode,
                      live_native_pages=count, prefix_tokens=count * self.page)
            view.reported = label
        if not count:
            yield
            return
        self.in_forward = True
        before = descriptor.get("mirror_borrow_layer_calls", 0)
        descriptor["borrowed_native_pages"] = view.page_table[:count]
        try:
            yield
        finally:
            descriptor.pop("borrowed_native_pages")
            consumed = descriptor.get("mirror_borrow_layer_calls", 0) - before
            if consumed:
                descriptor["mirror_borrow_forwards"] = descriptor.get("mirror_borrow_forwards", 0) + 1
                descriptor["mirror_borrow_page_layers"] = (
                    descriptor.get("mirror_borrow_page_layers", 0) + count * consumed
                )
            try:
                stream = self.cuda.current_stream(view.page_table.device)
                past = self.pending.get(stream.cuda_stream)
                if past is None:
                    event, pages = self.cuda.Event(), set(current)
                else:
                    event, pages = past
                    pages.update(current)
                event.record(stream)
                self.pending[stream.cuda_stream] = (event, pages)
            except BaseException:
                self.cuda.synchronize(view.page_table.device)
                raise
            finally:
                self.in_forward = False


def attach(tree, allocator):
    import torch
    import resident
    from sglang.srt.mem_cache.unified_cache.components.base import ComponentType

    global MANAGER
    assert MANAGER is None and type(allocator).__name__ == "PagedTokenToKVPoolAllocator"
    assert tree.page_size == resident.P == allocator.page_size and not tree.supports_swa()
    assert type(tree.tree_core).__name__ == "RustUnifiedTreeCore"
    if MODE != "disabled":
        MANAGER = Mirror(tree, allocator, ComponentType.FULL, torch.cuda, resident.write)


def capture(descriptor, cache, req, *, fits=None):
    if MANAGER is None or not len(req.prefix_indices):
        return
    assert MANAGER.core is cache.tree_core
    view = MANAGER.capture(req.last_node, req.prefix_indices)
    if view is None:
        return
    descriptor["mirror_snapshot"] = view
    MANAGER.live = view
    if PIN_IF_FITS:
        from mirror_pin_if_fits import lock_prefix

        assert fits is not None
        descriptor["id"] = req.rid
        lock_prefix(MANAGER, view, descriptor, cache, fits, MODE)
    MANAGER.emit("mirror_capture", rid=req.rid, mode=MODE,
                 edges=[{"node": e.node, "last_native_hash": e.last_hash, "pages": list(e.pages),
                         "raw_bf16_pages": len(e.raw_pages), "raw_page_ids": sorted(e.raw_pages),
                         "restore_unverified_pages": len(e.pages) - len(e.raw_pages)}
                        for e in view.edges])


def record_source(req, anchor, banks, states):
    """Fingerprint the compact input actually admitted by the existing CRC plan."""
    import torch
    import resident

    head = resident.framing.HEADER.size
    keys = []
    for bank in banks:
        digest = hashlib.sha256()
        for frame in bank:
            digest.update(memoryview(frame.numpy())[:head])
        keys.append(digest.hexdigest())
    aux = []
    for state in states:
        v = memoryview(state.value.view(torch.uint8).numpy())
        if state.representation == "int4":
            v = v[:head]
        aux.append(dict(representation=state.representation, sha256=hashlib.sha256(v).hexdigest()))
    resident.write("mirror_verified_source", rid=req.rid, node=int(anchor), frame_counts=[len(b) for b in banks],
                   hichq_header_crc_sha256=keys, state_fingerprints=aux)


def before_promotion(descriptor, free, evictable, needed, waiters):
    if PIN_IF_FITS and MANAGER is not None:
        from mirror_pin_if_fits import prepare_promotion

        return prepare_promotion(MANAGER, descriptor, free, evictable, needed, waiters)
    return evictable


def inactive(descriptor):
    if PIN_IF_FITS:
        from mirror_pin_if_fits import retire

        retire(MANAGER, descriptor)
    if MANAGER is not None and descriptor.get("mirror_snapshot") is MANAGER.live:
        view = MANAGER.live
        if view is not None:
            MANAGER.emit("mirror_owner_summary", rid=descriptor["id"], mode=MODE,
                         borrowed_layer_calls=descriptor.get("mirror_borrow_layer_calls", 0),
                         borrowed_forwards=descriptor.get("mirror_borrow_forwards", 0),
                         borrowed_page_layers=descriptor.get("mirror_borrow_page_layers", 0),
                         revoked_native_pages=len(view.revoked))
        MANAGER.live = None


@contextmanager
def forward(batch):
    import resident

    if MANAGER is not None and resident.ACTIVE:
        for owner in resident.owner_indices(batch):
            obj = resident.ACTIVE.get(owner)
            if obj is not None:
                with MANAGER.reading(obj, MODE):
                    yield
                return
    yield
