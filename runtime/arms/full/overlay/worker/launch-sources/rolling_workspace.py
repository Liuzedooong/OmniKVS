"""Small adapter for the verified rolling block plan, independent of admission."""

from contextlib import ExitStack, contextmanager

from batch_workspace import SLOTS, WIDTH
from missing_suffix.geometry import QUERY_HEADS


@contextmanager
def rolling_blocks(owner, addresses, layer, producer, consumer, *,
                   expand=None, stream_scope=None, format_block=None, expand_range=None):
    """Yield the existing (pages, two BF16 banks) rolling attention stream.

    Compute is issued by the caller on the nominated consumer stream. The two
    slots may overlap copy and compute for consecutive blocks. The helper leaves
    different-owner read deduplication to the caller's batch planner.
    """
    if expand is None:
        from missing_suffix.mapped import expand
    if stream_scope is None:
        from torch.cuda import stream as stream_scope
    if format_block is None:
        from batch_workspace import BlockUse
        format_block = BlockUse.bf16

    pages = addresses.shape[1]
    if addresses.shape[0] != 2 or not 0 < pages <= owner.shape.missing_pages:
        raise ValueError("rolling pointer table exceeds the full signed Host source")
    cap = owner.layout.block_pages
    ranges = [(lo, min(lo + cap, pages)) for lo in range(0, pages, cap)]
    with ExitStack() as cleanup:
        slots = tuple(cleanup.enter_context(ExitStack()) for _ in range(SLOTS))

        def launch(index):
            lo, hi = ranges[index]
            slot = index % SLOTS
            use = slots[slot].enter_context(owner.batch.block(owner, slot, producer, hi-lo))
            with stream_scope(producer):
                target = format_block(use, use.expansion_view())
                if expand_range is None:
                    expand(addresses[:, lo:hi], layer, target)
                else:
                    expand_range(addresses[:, lo:hi], layer, target, lo, hi)
                use.publish()
            return use

        def consume(current):
            for index, (lo, hi) in enumerate(ranges):
                view = format_block(current, current.consume(consumer))
                following = launch(index + 1) if index + 1 < len(ranges) else None
                yield hi - lo, view
                slots[index % SLOTS].close()
                current = following

        iterator = consume(launch(0))
        try:
            yield iterator
        finally:
            iterator.close()


def query_scratch(owner, count):
    """Borrow the existing two FP32 partial rows inside owner.scratch()."""
    import torch

    cap = owner.shape.query_bound
    if not 0 < count <= cap:
        raise ValueError("query scratch exceeds owner's admitted query count")
    outputs = owner.view("outputs").view(torch.float32).view(2, cap, QUERY_HEADS, WIDTH)
    lse = owner.view("lse").view(torch.float32).view(2, cap, QUERY_HEADS)
    return outputs[:, :count], lse[:, :count]
