"""Immutable per-admission placement decisions and non-mutating capacity probes.

Policy decisions are made before native Host allocation. The returned route is
carried by each FrameClaim; no resource snapshot is consulted during capture.
Capacity snapshots are advisory, not reservations or evidence of a causal loss.
"""
from dataclasses import dataclass
import os

POLICIES = ('off', 'observe', 'resource_temporal', 'opportunistic_temporal')
POLICY = os.environ.get('OSDI_PLACEMENT_POLICY', 'off')
STATIC_PLACEMENT = os.environ.get('REV15_ENCODE_PLACEMENT', 'default')
STATIC_POLICIES = ('default', 'cpu_temporal', 'cpu_kv')


@dataclass(frozen=True)
class Route:
    name: str
    kv_gpu: bool
    temporal_gpu: bool

    def gpu_encode(self, code):
        if type(code) is not int or code not in (0, 1, 2):
            raise ValueError('unsupported component code')
        return False if code == 0 else (self.kv_gpu if code == 1 else self.temporal_gpu)

    def fields(self):
        return {'route': self.name, 'kv_encode': 'gpu' if self.kv_gpu else 'cpu',
                'temporal_encode': 'gpu' if self.temporal_gpu else 'cpu'}


def static_route(mode, placement=None):
    placement = STATIC_PLACEMENT if placement is None else placement
    if mode not in ('GG', 'CG', 'CC') or placement not in STATIC_POLICIES:
        raise ValueError('unsupported placement mode or static policy')
    if placement != 'default' and mode != 'GG':
        raise ValueError('partial placement requires GG')
    return Route(placement if mode == 'GG' else mode.lower(),
                 mode == 'GG' and placement != 'cpu_kv',
                 mode == 'GG' and placement != 'cpu_temporal')


def validate_policy(mode, placement=None, policy=None):
    placement = STATIC_PLACEMENT if placement is None else placement
    policy = POLICY if policy is None else policy
    route = static_route(mode, placement)
    if policy not in POLICIES or policy == 'off':
        raise ValueError('placement observer overlay requires a non-off supported policy')
    if policy in ('resource_temporal', 'opportunistic_temporal') and (mode != 'GG' or placement != 'default'):
        raise ValueError(policy + ' requires GG default static placement')
    return route


def align_bytes(size, alignment):
    if type(size) is not int or size <= 0 or type(alignment) is not int or alignment <= 0:
        raise ValueError('invalid aligned byte requirement')
    return ((size + alignment - 1) // alignment) * alignment


def temporal_gate(gpu, host, cpu, *, raw_bytes, encoded_bytes,
                  cpu_action_sizes, cpu_max_jobs, cpu_max_bytes,
                  restore_reserved_jobs, restore_reserved_bytes):
    """A bounded capacity intervention, not a latency model.

    A CPU route is considered only when the current GPU pool cannot fit the
    next temporal frame by necessary free-space conditions, the whole CPU Host
    staging action could fit, and existing backup class capacity has room.
    Native atomic Host reservation remains authoritative after this probe.
    The index allowance is one pool alignment unit for one temporal index.
    """
    if any(x.get('poisoned') for x in (gpu, host, cpu)) or not cpu.get('accepting', True):
        return False, 'resource_unhealthy'
    if not raw_bytes or not encoded_bytes:
        return False, 'no_temporal_component'
    ga = gpu['alignment']; ha = host['alignment']
    raw_need = align_bytes(raw_bytes, ga)
    encoded_need = align_bytes(encoded_bytes, ga)
    gpu_need = raw_need + encoded_need + ga
    if gpu['free_bytes'] >= gpu_need and gpu['largest_free_block'] >= max(raw_need, encoded_need):
        return False, 'gpu_temporal_capacity_available'
    sizes = tuple(align_bytes(n, ha) for n in cpu_action_sizes)
    if not sizes:
        return False, 'empty_action'
    if host['free_bytes'] < sum(sizes) or host['largest_free_block'] < max(sizes):
        return False, 'host_cpu_action_insufficient'
    # Existing restore reservation must remain available. No additional class
    # reservation or CPU capacity is created by this policy.
    class_jobs = cpu_max_jobs - restore_reserved_jobs
    class_bytes = cpu_max_bytes - restore_reserved_bytes
    if cpu['queued'].get('kv', 0) or cpu['queued'].get('recurrent', 0):
        return False, 'cpu_backup_queue_nonempty'
    next_cpu_frame = align_bytes(raw_bytes, ha)
    if (cpu['outstanding_jobs'] + 1 > cpu_max_jobs or
            cpu['class_jobs']['backup'] + 1 > class_jobs or
            cpu['outstanding_bytes'] + next_cpu_frame > cpu_max_bytes or
            cpu['class_bytes']['backup'] + next_cpu_frame > class_bytes):
        return False, 'cpu_backup_capacity_insufficient'
    return True, 'gpu_temporal_capacity_insufficient_snapshot'


def opportunistic_temporal_gate(gpu, host, cpu, *, raw_bytes, encoded_bytes,
                                cpu_action_sizes, cpu_max_jobs, cpu_max_bytes,
                                restore_reserved_jobs, restore_reserved_bytes):
    """A CPU-temporal probe with Host and worker headroom, not a GPU busy test.

    GPU encoding remains the baseline for KV and the fallback for temporal.
    Whole-action Host reservation is still performed atomically by admission.
    Snapshot checks never reserve or permit a post-charge route change.
    """
    if any(x.get('poisoned') for x in (gpu, host, cpu)) or not cpu.get('accepting', True):
        return False, 'resource_unhealthy'
    if not raw_bytes or not encoded_bytes:
        return False, 'no_temporal_component'
    ha = host['alignment']
    sizes = tuple(align_bytes(n, ha) for n in cpu_action_sizes)
    if not sizes:
        return False, 'empty_action'
    if host['free_bytes'] < sum(sizes) or host['largest_free_block'] < max(sizes):
        return False, 'host_cpu_action_insufficient'
    class_jobs = cpu_max_jobs - restore_reserved_jobs
    class_bytes = cpu_max_bytes - restore_reserved_bytes
    if cpu['queued'].get('kv', 0) or cpu['queued'].get('recurrent', 0):
        return False, 'cpu_backup_queue_nonempty'
    next_cpu_frame = align_bytes(raw_bytes, ha)
    if (cpu['outstanding_jobs'] + 1 > cpu_max_jobs or
            cpu['class_jobs']['backup'] + 1 > class_jobs or
            cpu['outstanding_bytes'] + next_cpu_frame > cpu_max_bytes or
            cpu['class_bytes']['backup'] + next_cpu_frame > class_bytes):
        return False, 'cpu_backup_capacity_insufficient'
    return True, 'cpu_temporal_host_and_worker_capacity_available'


def claim_gpu(claim, code):
    """Validate route identity before using a committed frame reservation."""
    if code not in (0, 1, 2) or type(claim.encode_gpu) is not bool:
        raise ValueError('invalid claimed encode placement')
    if code == 0 and claim.encode_gpu:
        raise ValueError('exact convolution frame cannot be GPU encoded')
    return claim.encode_gpu


def frame_fields(spec):
    metadata = spec.metadata
    return {'action_attempt_id': metadata['action_attempt_id'],
            'intent_id': metadata['intent_id'], 'node_id': metadata['node_id'],
            'route': metadata['route'], 'frame_generation': spec.generation,
            'frame_key': list(spec.key)}

class RestoreSourceError(ValueError):
    def __init__(self, message, detail=None):
        self.detail = detail or {}
        super().__init__(message)


@dataclass(frozen=True)
class RestoreSourceView:
    future_identity: int
    plan_identity: int
    expected_keys: tuple
    intervals: tuple
    sealed_intervals: tuple
    lease_generations: tuple


def restore_source_intervals(ticket, stage, collect, interval):
    """Guard immutable source rows until the native ticket is retired.

    A completed plan may clear its sources before the native receipt is
    released. A cached integer-only view remains conservative in that gap;
    this cache neither retains tensors nor releases a pin/lease. Pending
    preparation without a completed plan still requires exact live collection.
    """
    from rev15_restore import RestorePlan, FrameSource, FrameRequest
    from rev15_lifecycle import ReadLease
    if stage not in ('pending', 'active', 'inflight'):
        raise RestoreSourceError('unknown restore ticket stage')
    try:
        expected = tuple(ticket.key[2])
        if not expected or len(set(expected)) != len(expected):
            raise ValueError('empty or duplicate expected native frames')
        if any(type(k) is not int or k <= 0 for k in expected):
            raise ValueError('invalid native Host frame key')
        expected = tuple(sorted(expected))
        future = ticket.future
        detail = {'ticket_stage': stage, 'restore_rid': ticket.key[0],
                  'restore_anchor': ticket.anchor,
                  'restore_attempt_id': getattr(ticket.key[3], 'attempt_id', None) if len(ticket.key) > 3 else None,
                  'expected_frames': len(expected), 'future_done': future.done()}
        prepared = None
        if future.done():
            try:
                prepared = future.result()
            except BaseException as exc:
                detail['preparation_exception'] = type(exc).__name__
                if stage != 'pending':
                    raise RestoreSourceError('non-pending restore preparation failed', detail)
        if prepared is None:
            if stage != 'pending':
                raise RestoreSourceError('non-pending restore has no completed immutable plan', detail)
            frames = collect(ticket.anchor)
            detail.update(source_view='pending_exact_collect', current_frames=len(frames))
            if set(frames) != set(expected):
                detail['missing_sample'] = sorted(set(expected) - set(frames))[:8]
                detail['added_sample'] = sorted(set(frames) - set(expected))[:8]
                raise RestoreSourceError('restore frame identity changed', detail)
            return tuple(interval(rows.host[slot]) for _, rows, slot in frames.values()), detail
        plan = getattr(prepared, 'plan', None)
        if not isinstance(plan, RestorePlan):
            raise RestoreSourceError('restore preparation has no verified RestorePlan', detail)
        detail.update(plan_started=plan.started, plan_done=plan.done)
        cached = getattr(ticket, '_osdi_restore_source_view', None)
        if cached is not None and (not isinstance(cached, RestoreSourceView) or
                cached.future_identity != id(future) or cached.plan_identity != id(plan) or
                cached.expected_keys != expected):
            raise RestoreSourceError('immutable restore source snapshot identity changed', detail)
        if plan.done:
            if cached is None:
                raise RestoreSourceError('completed restore plan has no retained source snapshot', detail)
            # Keep protecting the original native source through ticket
            # retirement; never infer zero protected rows from cleared sources.
            detail.update(source_view='retained_completed_plan', protected_intervals=len(cached.intervals))
            return cached.intervals, detail
        if stage == 'pending' and plan.started:
            raise RestoreSourceError('pending restore plan already launched DMA', detail)
        if not isinstance(prepared, dict) or set(prepared) != set(expected):
            raise RestoreSourceError('prepared map differs from native frame identity', detail)
        sources = tuple(plan.sources)
        if len(sources) != len(expected) or len({s.key for s in sources}) != len(sources):
            raise RestoreSourceError('incomplete or duplicate immutable restore source coverage', detail)
        intervals = []; sealed_intervals = []; generations = []
        for source in sources:
            if not isinstance(source, FrameSource) or not isinstance(source.request, FrameRequest):
                raise RestoreSourceError('untyped immutable restore source', detail)
            request = source.request
            native = request.sealed.data_ptr()
            identity = (id(request.pool), native)
            if (native not in prepared or prepared[native] is not source or
                    source.key != identity or request.key != identity):
                raise RestoreSourceError('immutable restore pool/native identity mismatch', detail)
            sealed = interval(request.sealed)
            sealed_intervals.append(sealed); intervals.append(sealed)
            intervals.append(interval(source.value))
            if source.lease is not None:
                lease = source.lease
                if (not isinstance(lease, ReadLease) or lease.key != identity or
                        type(lease.generation) is not int or lease.generation < 0 or
                        lease._released or lease._quarantined):
                    raise RestoreSourceError('immutable restore reader lease invalid', detail)
                # This is the existing registry's generation invariant. No
                # reader acquisition/release or source mutation occurs here.
                with lease._registry._lock:
                    _, frame = lease._registry._frame(lease.ticket_id, lease.key, lease.generation)
                    if interval(frame.spec.sealed) != sealed:
                        raise RestoreSourceError('restore lease generation names another Host row', detail)
                if bool(lease._dma_started) != bool(plan.started):
                    raise RestoreSourceError('restore reader/plan DMA state differs', detail)
                intervals.append(interval(lease.value))
                generations.append((lease.ticket_id, lease.generation, native))
        view = RestoreSourceView(id(future), id(plan), expected,
                                 tuple(sorted(set(intervals))),
                                 tuple(sorted(set(sealed_intervals))),
                                 tuple(sorted(generations)))
        if cached is not None and view != cached:
            raise RestoreSourceError('immutable source intervals changed while ticket live', detail)
        ticket._osdi_restore_source_view = view
        detail.update(source_view='immutable_prepared_plan', protected_intervals=len(view.intervals),
                      sealed_intervals=len(view.sealed_intervals),
                      lease_generations=list(view.lease_generations[:16]),
                      lease_generations_truncated=len(view.lease_generations) > 16)
        return view.intervals, detail
    except RestoreSourceError:
        raise
    except BaseException as exc:
        raise RestoreSourceError('uninspectable immutable restore state',
                                 {'ticket_stage': stage, 'error': type(exc).__name__}) from exc
