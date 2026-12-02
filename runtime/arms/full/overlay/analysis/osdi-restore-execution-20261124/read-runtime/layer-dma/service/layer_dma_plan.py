"""Exact sealed HICHQ4 frame layout for runtime layer DMA."""
from dataclasses import dataclass
from hashlib import sha256

from missing_suffix.geometry import FRAME_BYTES, HEADS, LAYERS, PAGE, WIDTH, align


BLOCK = 4096
VALUES = PAGE * HEADS * WIDTH
SYMBOLS = VALUES // 2 // BLOCK
SCALE_LAYER_BYTES = VALUES // 256 * 4
SCALES = (SCALE_LAYER_BYTES + BLOCK - 1) // BLOCK
STAGE_BLOCKS = 1 + SYMBOLS + SCALES
FRAME_BLOCKS = FRAME_BYTES // BLOCK
PTR_ALIGN_BYTES = 8
assert VALUES // 2 == SYMBOLS * BLOCK
assert BLOCK % SCALE_LAYER_BYTES == 0 or SCALE_LAYER_BYTES % BLOCK == 0
assert FRAME_BYTES == BLOCK + LAYERS * (SYMBOLS * BLOCK + SCALE_LAYER_BYTES)
assert FRAME_BYTES % BLOCK == 0


def scale_shift(layer):
    # Direct transfers stage an aligned scale block. On TP2 it contains
    # two adjacent scale slices; inverse must consume this layer's slice.
    return (layer * SCALE_LAYER_BYTES % BLOCK) // 4


@dataclass(frozen=True)
class Frame:
    storage: int
    extent: int
    offset: int


def encoded_payload_digest(banks):
    """Hash all consumed symbols and scales in logical K/V bank and page order."""
    if len(banks) != 2 or not banks[0] or len(banks[0]) != len(banks[1]):
        raise ValueError('missing or different K/V bank length')
    digest = sha256()
    for bank in banks:
        for frame in bank:
            if frame.nbytes != FRAME_BYTES or frame.ndim != 1 or frame.itemsize != 1:
                raise ValueError('unexpected authenticated K/V frame bytes')
            # For this exact shape the valid payload ends at FRAME_BYTES.
            digest.update(frame[BLOCK:])
    return digest.hexdigest()


def storage_ranges(banks):
    """Group copy ranges by registration without changing destination page order."""
    if len(banks) != 2 or not banks[0] or len(banks[0]) != len(banks[1]):
        raise ValueError('missing or different K/V bank length')
    groups = {}
    seen = set()
    pages = len(banks[0])
    for bank_id, bank in enumerate(banks):
        for logical, frame in enumerate(bank):
            if (frame.offset < 0 or frame.offset + FRAME_BYTES > frame.extent
                    or frame.offset % BLOCK or frame.extent % BLOCK
                    or (frame.storage, frame.offset) in seen):
                raise ValueError('unaligned or duplicate authenticated Host frame')
            seen.add((frame.storage, frame.offset))
            region = groups.setdefault(frame.storage, (frame.extent, []))
            if region[0] != frame.extent:
                raise ValueError('inconsistent registered Host extent')
            region[1].append((frame.offset // BLOCK, (bank_id * pages + logical) * STAGE_BLOCKS))
    # Do not split a bank into an unbounded number of native API calls.
    # Native GG supports one pinned storage per K/V bank or joint storage.
    if any(len({f.storage for f in bank}) != 1 for bank in banks):
        raise ValueError('a K/V bank spans multiple Host registrations')
    for _, rows in groups.values():
        physical = sorted(src for src, _ in rows)
        if any(right-left < FRAME_BLOCKS for left, right in zip(physical, physical[1:])):
            raise ValueError('authenticated frame views overlap on the same Host registration')
    return {key: tuple(rows) for key, (_, rows) in groups.items()}


def layer_ranges(frames, layer):
    if not 0 <= layer < LAYERS:
        raise ValueError('unknown encoded layer')
    source, target = [], []
    for src, dst in frames:
        source.extend((src + 1 + layer * SYMBOLS, src + 1 + LAYERS * SYMBOLS + layer * SCALE_LAYER_BYTES // BLOCK))
        target.extend((dst + 1, dst + 1 + SYMBOLS))
    return source, target, [SYMBOLS, SCALES] * len(frames)


def slot_bytes(pages):
    return 2 * pages * STAGE_BLOCKS * BLOCK


def debit_bytes(pages):
    return 2 * slot_bytes(pages) + align(4 * pages * PTR_ALIGN_BYTES)


def payload_bytes(pages):
    return 2 * pages * (SYMBOLS + SCALES) * BLOCK



def source_payload_bytes(pages):
    # Compute the actual unique verified file bytes. Device DMA accounting
    # separately charges the whole aligned scale block each time it crosses.
    return 2 * pages * (FRAME_BYTES - BLOCK)
