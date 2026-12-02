"""CPU lifecycle cases for the allocator and forward boundary."""
from types import SimpleNamespace

from revocable_mirror import Edge, Mirror, Snapshot


class Values(list):
    device = "fake"

    def to(self, _):
        return self

    def tolist(self):
        return list(self)

    def data_ptr(self):
        return id(self)


class Event:
    def __init__(self):
        self.ready = False

    def record(self, stream):
        self.ready = False

    def query(self):
        return self.ready

    def synchronize(self):
        self.ready = True


class FakeCore:
    def __init__(self):
        self.edges = {2: (1, "002", Values(range(8, 12))),
                      3: (2, "003", Values(range(12, 16)))}

    def validate_buffer_backup(self, node, tokens):
        p, _, value = self.edges[node]
        return SimpleNamespace(parent_node_id=p) if len(value) == tokens else None

    def get_component_device_value(self, node, component):
        return self.edges[node][2]

    def get_last_hash_value(self, node):
        return self.edges[node][1]

    def commit_load_back(self, node, indices):
        return node, indices


def main():
    source = []
    events = []
    allocator = SimpleNamespace(page_size=4, _release_page_ids=lambda ids: source.append(ids),
                                clear=lambda: source.append("clear"))
    tree = SimpleNamespace(tree_core=FakeCore())
    cuda = SimpleNamespace(Event=Event, current_stream=lambda dev: SimpleNamespace(cuda_stream=7))
    manager = Mirror(tree, allocator, "FULL", cuda, lambda *args, **kw: events.append((args, kw)))
    core = tree.tree_core
    edges = tuple(Edge(node, parent, len(slots), digest, slots, (node,), frozenset({node}))
                  for node, (parent, digest, slots) in core.edges.items())
    view = Snapshot(edges, Values([2, 3]), (2, 3))
    req = {"id": "scheduled", "mirror_snapshot": view}
    assert manager.surviving(view, "same-hq") == 0
    view.certified_hq.add(2)
    assert manager.surviving(view, "same-hq") == 1
    with manager.reading(req, "original-bf16"):
        assert req["borrowed_native_pages"] == [2, 3]
    assert "borrowed_native_pages" not in req
    event, _ = manager.pending[7]
    allocator._release_page_ids(Values([77]))
    assert not event.query()
    allocator._release_page_ids(Values([3]))
    assert event.query() and not manager.pending

    # Leave the old RUST node, digest and exact address in place to model the
    # hardest ABA. Old verification must still categorically miss that page.
    assert manager.surviving(view, "original-bf16") == 1
    core.edges[2] = (1, "key-drift", edges[0].index_value)
    assert manager.surviving(view, "original-bf16") == 0
    core.edges[2] = (1, "002", Values(edges[0].index_value))
    assert manager.surviving(view, "original-bf16") == 0
    core.edges[2] = (1, "002", edges[0].index_value)
    with manager.reading(req, "original-bf16"):
        assert req["borrowed_native_pages"] == [2]
    event, _ = manager.pending[7]
    allocator.clear()
    assert event.query() and manager.surviving(view, "original-bf16") == 0
    assert source == [[77], [3], "clear"]
    print("PASS ordered membership, provenance, forward scope, fence, pressure reuse and ABA")


if __name__ == "__main__":
    main()
