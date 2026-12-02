"""Worker hooks for a second, shape-bounded graph with live full-attention calls."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import fields, replace
import os
from types import SimpleNamespace

import torch

import resident
import full_tp


CAPTURE_MISSING = ContextVar('capture_missing_decode_graph', default=False)
REPLAY_MISSING = ContextVar('replay_missing_decode_graph', default=None)


from osdi_tp8_live import is_shared_witness
_SMOKE_NUMERICS = os.getenv("OSDI_TP8_SHARED_NUMERICS") == "1"


def create_backend(runner, base_backend):
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend

    runner._missing_graph_keys = {}
    runner._missing_capture_additions = 0
    actual = tuple(runner.capture_bs)
    # A 37-state two-overlap worker caps the configured B8 to real B7.
    runner._missing_peer_bucket = 8 if 8 in actual else 7 if 7 in actual else 0
    if not runner._missing_peer_bucket:
        raise RuntimeError(f'no eligible B7 or B8 in actual native buckets: {actual}')
    from ceiling_guard import GRAPH_ROWS
    if runner._missing_peer_bucket != GRAPH_ROWS:
        raise RuntimeError("ceiling scheduler requires the certified private decode bucket")
    runner._missing_capture_batches = (1, 2, 4, runner._missing_peer_bucket)
    runner._missing_peer_route = True
    runner._missing_enable_route = os.environ['OSDI_MISSING_DECODE_GRAPH_ROUTE'] == '1'
    if (runner.device != 'cuda' or runner.model_runner.tp_size != full_tp.SIZE or runner.pp_size != 1
            or runner.dp_size != 1 or not isinstance(runner.backend, FullCudaGraphBackend)
            or runner.captured_req_width != 1 or not runner.capture_forward_mode.is_decode()
            or runner.enable_pdmux or runner.enable_two_batch_overlap or runner.enable_torch_compile
            or runner.model_runner.lora_manager is not None or runner.attention_graph_variants is not None):
        raise RuntimeError('missing-suffix graph requires the signed TP layout and stock full decode')
    if not all(bs in runner.capture_bs for bs in runner._missing_capture_batches):
        raise RuntimeError('missing-suffix graph needs the configured exact stock capture buckets')

    base_capture = runner.backend.capture_one

    def capture_native(key, *args, **kwargs):
        before = memory(runner.device)
        result = base_capture(key, *args, **kwargs)
        after = memory(runner.device)
        resident.write('single_reader_native_decode_graph_capture', batch_size=key.size,
                       memory_before=before, memory_after=after,
                       memory_delta={name: after[name]-before[name] for name in after},
                       backend=type(runner.backend).__name__)
        return result

    runner.backend.capture_one = capture_native

    class Backend(base_backend):
        def _plain_logits(self, output):
            if (not isinstance(output, LogitsProcessorOutput) or output.next_token_logits is None
                    or any(f.name != 'next_token_logits' and getattr(output, f.name) is not None
                           for f in fields(output))):
                raise RuntimeError('unexpected decode output contract for missing-suffix graph')
            return output.next_token_logits

        def _alloc_full_buffer(self, output, size):
            return super()._alloc_full_buffer(self._plain_logits(output), size)

        def _copy_output_to_buffer(self, output, output_buffer, num_tokens):
            return super()._copy_output_to_buffer(self._plain_logits(output), output_buffer, num_tokens)

        def _slice_output(self, output, num_tokens):
            return LogitsProcessorOutput(next_token_logits=super()._slice_output(output, num_tokens))

    return Backend(runner)


def memory(device):
    free, total = torch.cuda.mem_get_info(device)
    return {'reserved': torch.cuda.memory_reserved(device), 'allocated': torch.cuda.memory_allocated(device),
            'device_used': total - free}


def capture_shape(runner, key, run_once, post_warmup_hook):
    if key.size not in runner._missing_capture_batches:
        return
    backend = runner._missing_decode_graph
    if key in runner._missing_graph_keys.values():
        raise RuntimeError('repeated missing-suffix decode capture')
    before = memory(runner.device)
    marker = CAPTURE_MISSING.set(True)
    try:
        with backend.capture_session(runner.stream):
            backend.capture_one(key, run_once, post_warmup_hook=post_warmup_hook)
    finally:
        CAPTURE_MISSING.reset(marker)
    after = memory(runner.device)
    added = {name: after[name] - before[name] for name in after}
    runner._missing_capture_additions += max(0, added['reserved'], added['device_used'])
    limit = int(os.environ['OSDI_MISSING_DECODE_GRAPH_EXTRA_BYTES'])
    graph = backend._graphs[key]
    layers = len(runner._replay_attn_backend().full_attn_layers)
    from osdi_tp8_geometry import profile_geometry
    if layers != len(profile_geometry().dense_ids) or len(graph._break_fns) != layers or len(graph._segments) != layers + 1:
        raise RuntimeError('graph did not isolate exactly the full-attention layers')
    resident.write('missing_suffix_decode_graph_capture', batch_size=key.size,
                   engine='upstream breakable', native_engine=type(runner.backend).__name__,
                   segments=len(graph._segments), attention_breaks=layers,
                   memory_before=before, memory_after=after, memory_delta=added,
                   cumulative_charged_bytes=runner._missing_capture_additions, limit_bytes=limit)
    if not full_tp.unanimous("private_graph_capture_budget", (key.size, limit),
                             runner._missing_capture_additions <= limit):
        raise RuntimeError('at least one rank exceeded the signed private decode graph budget')
    runner._missing_graph_keys[key.size] = key


def decode_cpu_slots(scheduled_batch):
    # ScheduleBatch updates the CPU mirror when rows are allocated, merged or
    # filtered. ForwardBatch normally discards it for decode. Share its real
    # per-iteration order while a private lease is live, with no D2H copy.
    if resident.ACTIVE:
        return getattr(scheduled_batch, 'req_pool_indices_cpu', None)
    return None


def _owners(batch):
    slots = batch.req_pool_indices_cpu
    if slots is None or slots.device.type != 'cpu' or slots.numel() != batch.batch_size:
        return []
    return [(slot, resident.ACTIVE[slot]) for slot in slots.tolist() if slot in resident.ACTIVE]


def graph_bucket(runner, raw_batch_size):
    if 5 <= raw_batch_size <= runner._missing_peer_bucket:
        return runner._missing_peer_bucket
    return 4 if raw_batch_size == 3 else raw_batch_size


def _not_eligible(batch, reason):
    for obj in resident.ACTIVE.values():
        shape = obj.get('shape')
        if shape is not None and reason not in obj.setdefault('decode_graph_rejections', set()):
            obj['decode_graph_rejections'].add(reason)
            resident.write('missing_suffix_decode_graph_ineligible', rid=obj['id'], reason=reason,
                           batch_size=batch.batch_size)
    return None


def _select_local(runner, batch):
    """Leave all unsupported private shapes on the existing eager branch."""
    if not runner._missing_enable_route or not batch.forward_mode.is_decode():
        return None
    bucket = graph_bucket(runner, batch.batch_size)
    if bucket == runner._missing_peer_bucket:
        if not runner._missing_peer_route:
            return _not_eligible(batch, 'peer_bucket_route_off')
        if ((runner.disable_padding and batch.batch_size != bucket)
                or not runner.capture_bs or batch.batch_size > runner.capture_bs[-1]
                or runner._pad_to_bucket(batch.batch_size, runner.capture_bs) != bucket):
            return _not_eligible(batch, 'incompatible_peer_bucket_padding')
    if bucket not in runner._missing_graph_keys:
        return _not_eligible(batch, 'capture_bucket')
    if batch.spec_info is not None or batch.return_logprob:
        return _not_eligible(batch, 'unsupported_decode_mode')
    if batch.seq_lens_cpu is None or batch.seq_lens_cpu.device.type != 'cpu':
        return _not_eligible(batch, 'missing_cpu_lengths')
    if any(index is not None and len(index) for index in
           (batch.mamba_clear_indices, batch.mamba_cow_src_indices, batch.mamba_cow_dst_indices)):
        return _not_eligible(batch, 'deferred_gdn_state')
    owners = _owners(batch)
    if not owners or (len(owners) > 1 and batch.batch_size not in (2, 3, 4)):
        return _not_eligible(batch, 'missing_or_unsupported_cpu_owners')
    if batch.batch_size == 3 and (
            runner.disable_padding or runner._pad_to_bucket(3, runner.capture_bs) != 4):
        return _not_eligible(batch, 'incompatible_b3_padding')
    if len({slot for slot, _ in owners}) != len(owners):
        return _not_eligible(batch, 'duplicate_private_slots')
    for slot, obj in owners:
        shape = obj.get('shape')
        if (shape is None or not obj.get('host') or obj['status'] != 'compressed'
                or obj.get('metadata_binding') != (slot, obj['id'], shape.endpoint)
                or tuple(obj['layers']) != tuple(owners[0][1]['layers'])):
            return _not_eligible(batch, 'private_owner_not_bound')
    return tuple(owners)


def select(runner, batch):
    local = _select_local(runner, batch)
    return full_tp.graph_owners(batch, local, "private_decode_graph",
                                graph_bucket(runner, batch.batch_size) if local is not None else None)


def select_tp8(runner, batch):
    # Graph selection and local replay eligibility have no model effects.
    # A rank without either still participates in this same Gloo phase.
    local = _select_local(runner, batch) if runner is not None else None
    if local is not None and not runner.can_run_graph(batch):
        local = None
    return full_tp.graph_owners(batch, local, "private_decode_graph",
                                graph_bucket(runner, batch.batch_size) if local is not None else None)


@contextmanager
def replay(runner, batch, selection):
    from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend

    owners = selection
    hybrid = runner._replay_attn_backend()
    triton = hybrid.full_attn_backend
    if isinstance(triton, HybridAttnBackend):
        triton = triton.decode_backend
    if (not isinstance(triton, TritonAttnBackend) or triton.use_mla or triton.dcp_size != 1
            or triton.use_sliding_window_kv_pool or triton.kv_index_translator.is_translating
            or runner._replay_graph_key != runner._missing_graph_keys[graph_bucket(runner, batch.batch_size)]
            or runner.bs != graph_bucket(runner, batch.batch_size) or runner.raw_bs != batch.batch_size):
        raise RuntimeError('live packed graph requires the supported native Triton metadata bucket')
    if any(owner is not resident.ACTIVE.get(slot) or owner['status'] != 'compressed'
           for slot, owner in owners):
        raise RuntimeError('private owner changed before split graph replay')
    if getattr(batch, '_osdi_rolling_triton_decode', None) is not None:
        raise RuntimeError('live decode ForwardBatch already holds a private attention plan')
    old_meta = triton.forward_metadata
    # The existing runner loaded the real native CSR and GDN slot buffers before this
    # call. Limit only the Python view of the native CSR to the live logical extent.
    live_meta = triton._build_cuda_graph_forward_metadata(batch.batch_size, batch.forward_mode, None)
    logical_tokens = sum(batch.seq_lens_cpu.tolist())
    if not 0 < logical_tokens <= live_meta.kv_indices.numel():
        raise RuntimeError('invalid live CSR length in missing-suffix decode')
    triton.forward_metadata = replace(live_meta, kv_indices=live_meta.kv_indices[:logical_tokens])
    frame = SimpleNamespace(batch=batch, graph_bs=runner.bs, triton=triton, owners=owners, layers=[], native_split_runner=runner)
    marker = REPLAY_MISSING.set(frame)
    before = resident.COUNTS['materialized_decode']
    mixed_before = resident.COUNTS['mixed_decode']
    try:
        yield
        if (resident.COUNTS['materialized_decode'] - before != len(frame.layers)
                or resident.COUNTS['mixed_decode'] - mixed_before != len(frame.layers) * (batch.batch_size > 1)
                or any(frame.layers != owner['layers'] or not owner['last_use']
                       or owner is not resident.ACTIVE.get(slot) for slot, owner in owners)):
            raise RuntimeError('split graph did not run authoritative attention for every layer and row')
        for slot, owner in owners:
            steps = owner.get('breakable_decode_steps', 0) + 1
            owner['breakable_decode_steps'] = steps
            plan = getattr(batch, "_osdi_rolling_triton_decode", None)
            entry = next((row for row in plan.rows if row.obj is owner), None) if plan else None
            lease = entry.reuse if entry is not None else None
            read_pages = entry.retained_pages if entry is not None else 0
            if plan and len(owners) == 1 and 1 <= batch.batch_size <= runner.bs <= 8:
                owner["_osdi_v3_completed_graph_view"] = (
                    batch.batch_size, runner.bs, owner.get("strict_multi_steps", {}).get("decode"))
            elif "_osdi_v3_completed_graph_view" in owner:
                del owner["_osdi_v3_completed_graph_view"]
            mode = (batch.batch_size, len(owners), read_pages)
            if (steps in (1, 2, 8, 16, 31) or mode != owner.get('last_breakable_decode_mode')
                    or (_SMOKE_NUMERICS and is_shared_witness(batch.forward_iter))):
                owner['last_breakable_decode_mode'] = mode
                resident.write('missing_suffix_decode_graph_replay', rid=owner['id'], batch_size=batch.batch_size,
                               step=steps, forward_iter=batch.forward_iter, graph_batch_size=runner.bs, layer_calls=len(frame.layers), request_slot=slot,
                               missing_tokens=owner['shape'].missing, kv_logical_tokens=logical_tokens,
                               unchanged_gdn_graph=True, private_owner_count=len(owners), native_view_pages_read=read_pages,
                               native_view_lease_id=lease.lease_id if lease is not None else None,
                               keeps_host_merge_order=bool(lease and lease.preserve_order),
                               private_rids=[live['id'] for _, live in owners])
    finally:
        REPLAY_MISSING.reset(marker)
        triton.forward_metadata = old_meta
        if hasattr(batch, '_osdi_rolling_triton_decode'):
            del batch._osdi_rolling_triton_decode


def break_attention(q, k, v, output, layer, save_kv_cache, kwargs):
    frame = REPLAY_MISSING.get()
    if frame is None:
        if not CAPTURE_MISSING.get():
            raise RuntimeError('missing-suffix attention replay without a live ForwardBatch')
        # Capture and warmups only need an initialized bridge at the stated address.
        output.zero_()
        return
    if (any(owner is not resident.ACTIVE.get(slot) or owner['status'] != 'compressed'
            for slot, owner in frame.owners)
            or q.shape[0] != frame.graph_bs or k is None or v is None or not save_kv_cache or kwargs):
        raise RuntimeError('live owner or token shape changed during split attention')
    rows = frame.batch.batch_size
    result = frame.triton.forward_decode(q[:rows], k[:rows], v[:rows], layer, frame.batch, save_kv_cache)
    if result.shape != output[:rows].shape or result.dtype != output.dtype:
        raise RuntimeError('split attention changed the graph bridge geometry or dtype')
    output[:rows].copy_(result)
    if rows != frame.graph_bs:
        output[rows:].zero_()
    frame.layers.append(layer.layer_id)
