"""Ordered TP8 votes using one fixed Gloo tensor on the common path."""
from functools import lru_cache
from hashlib import sha256
import json
import struct

import torch
import torch.distributed as dist


@lru_cache
def verify_cpu_group(group):
    if (not dist.is_initialized() or dist.get_backend(group) != "gloo"
            or dist.get_world_size() != 8 or dist.get_world_size(group) != 8
            or tuple(dist.get_process_group_ranks(group)) != tuple(range(8))):
        raise RuntimeError("TP8 requires one ordered Gloo replica group containing all eight ranks")
    return group


def fingerprint(value):
    blob = json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
    a, b = struct.unpack(">QQ", sha256(blob).digest()[:16])
    return a >> 1, b >> 1


def exact_key(value):
    # Scope values are immutable logical keys. Preserve list and tuple type
    # distinctions, and fall back on original equality for richer values.
    if value is None or type(value) in (str, int, bool):
        return value
    if type(value) in (tuple, list):
        return [type(value).__name__, *map(exact_key, value)]
    if type(value) is dict:
        entries = [(exact_key(k), exact_key(v)) for k, v in value.items()]
        return ["dict", *sorted(entries, key=lambda pair: json.dumps(pair[0], sort_keys=True))]
    raise TypeError(type(value).__name__)


def _bounds(group, kind, caller, phase, identity, value):
    verify_cpu_group(group)
    try:
        a, b = fingerprint((kind, caller, phase, exact_key(identity)))
        valid = True
    except (TypeError, ValueError):
        a, b, valid = -1, -1, False
    x, y = value
    payload = torch.tensor([a, -a, b, -b, x, -x, y, -y], dtype=torch.int64, device="cpu")
    dist.all_reduce(payload, op=dist.ReduceOp.MIN, group=group)
    lo_a, hi_a, lo_b, hi_b, lo_x, hi_x, lo_y, hi_y = payload.tolist()
    if not valid or (lo_a, -hi_a, lo_b, -hi_b) != (a, a, b, b):
        raise RuntimeError(f"TP8 logical identity or phase disagreement at {caller}/{phase}")
    return (lo_x, lo_y), (-hi_x, -hi_y)


def bounds(group, caller, phase, identity, value):
    """Scalar CPU votes are min/max in one collective, with phase validation."""
    least, greatest = _bounds(group, "scalar", caller, phase, identity, (value, 0))
    return least[0], greatest[0]


def exchange(group, caller, phase, identity, value):
    """Preserve rank-ordered values when ranks disagree on a compound vote."""
    try:
        a, b = fingerprint(exact_key(value))
        vote = a, b
    except (TypeError, ValueError):
        vote = -1, -1
    least, greatest = _bounds(group, "object", caller, phase, identity, vote)
    if least == greatest and least != (-1, -1):
        return (value,) * 8
    peers = [None] * 8
    dist.all_gather_object(peers, value, group=group)
    return tuple(peers)
