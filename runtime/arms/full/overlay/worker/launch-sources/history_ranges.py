"""Choose one common Host range while preserving each reader's rolling blocks."""

from dataclasses import dataclass

from owner_proof import shared_blocks
from step_read_plan import OwnerBinding, ReadPlan, StepRead


@dataclass(frozen=True)
class RangeChoice:
    step: StepRead
    tails: tuple
    saved_pages: int
    saved_expansions: int
    query_blocks: tuple
    sizes: frozenset


def choose(private, retained, whole, page_size, block_pages):
    """Return at most one disjoint addition to the existing full-range plan."""
    covered = {proof.rid for step in whole for proof in step.plan.owners}
    proofs = tuple(obj['host_read_proof'] for rid, (_, obj) in private.items()
                   if rid not in covered and obj.get('host_read_proof') is not None)
    if len(proofs) < 2:
        return None

    def blocks(pages):
        return (pages + block_pages - 1) // block_pages

    choices = []
    for block in shared_blocks(proofs):
        ids = tuple(p.rid for p in block.owners)
        selected = tuple(private[rid] for rid in ids)
        objects = tuple(obj for _, obj in selected)
        layers = tuple(objects[0]['layers'])
        if not layers or any(tuple(obj['layers']) != layers for obj in objects):
            continue
        leases = tuple(retained.get(rid) for rid in ids)
        shapes = tuple(obj['shape'] for obj in objects)
        if any(shape.head % page_size or shape.endpoint % page_size for shape in shapes):
            continue
        heads = tuple(shape.head // page_size for shape in shapes)
        ends = tuple(shape.endpoint // page_size for shape in shapes)
        skipped = tuple(lease.pages if lease is not None else 0 for lease in leases)
        starts = tuple(head + skip for head, skip in zip(heads, skipped, strict=True))
        if len({start % block_pages for start in starts}) != 1:
            continue  # No shared interior boundary on different query grids.
        origin = starts[0]
        begin, end = max(block.begin, *starts), min(block.end, *ends)
        begin += (origin - begin) % block_pages
        # Readers ending together may keep their same final short block.
        # Otherwise snap the end to a cut already present for every reader.
        if any(end != stop for stop in ends):
            end -= (end - origin) % block_pages
        if begin >= end:
            continue
        shared = end - begin
        before = tuple(begin - start for start in starts)
        after = tuple(stop - end for stop in ends)
        old_blocks = tuple(blocks(stop - start) for start, stop in zip(starts, ends, strict=True))
        new_blocks = tuple(blocks(a) + blocks(shared) + blocks(b) for a, b in zip(before, after, strict=True))
        actual_expansions = blocks(shared) + sum(blocks(pages) for pages in (*before, *after))
        saved_expansions = sum(old_blocks) - actual_expansions
        if new_blocks != old_blocks or saved_expansions <= 0:
            continue
        offset = begin - block.begin
        steps = ReadPlan(begin, end, block.owners, tuple(bank[offset:offset + shared] for bank in block.addresses),
                         tuple(row for row, _ in selected), layers,
                         tuple(OwnerBinding.capture(proof) for proof in block.owners))
        tails = tuple(((skip, prefix), (end - head, suffix))
                      for head, skip, prefix, suffix in zip(heads, skipped, before, after, strict=True))
        sizes = frozenset(size for length in (*before, shared, *after)
                          for size in (min(length, block_pages), length % block_pages) if size)
        choices.append(RangeChoice(StepRead(steps), tails, (len(ids) - 1) * shared,
                                   saved_expansions, new_blocks, sizes))
    return max(choices, key=lambda choice: (choice.saved_expansions, choice.saved_pages), default=None)


def usable(choice, layer_id, entries, private):
    step, group = choice.step, choice.step.plan
    if any(private.get(proof.rid, (None, None))[0] != row or entry.obj.get('host_read_proof') is not proof
           for row, entry, proof in zip(group.rows, entries, group.owners, strict=True)):
        return False
    for entry in entries:
        owner = entry.obj.get('arena_owner')
        if (owner is None or owner.stage is not None or owner.batch.expansion is None
                or owner.batch.failed or owner.batch.owners.get(owner.rid) is not owner):
            return False
    try:
        step.validate(layer_id)
    except (RuntimeError, ValueError):
        return False
    return True
