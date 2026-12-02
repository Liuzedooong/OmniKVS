"""Joined native Device head and new tail plus the authoritative missing partition."""
import torch

from missing_suffix.geometry import PAGE


def certify(batch, req, obj, slot):
    shape = obj['shape']
    row = batch.req_to_token_pool.req_to_token[slot, :shape.endpoint]
    expected = req.prefix_indices
    if len(expected) != shape.endpoint or len(row) != shape.endpoint or req.last_node != obj['device_node']:
        raise RuntimeError('missing suffix lost original head identity')
    torch._assert_async(((row == expected).all() & (row[:shape.head] >= PAGE).all()
                         & (row[shape.head:] >= 0).all() & (row[shape.head:] < PAGE).all()),
                        'native head or missing suffix slot ownership mismatch')
    obj['metadata_binding'] = (slot, req.rid, shape.endpoint)

