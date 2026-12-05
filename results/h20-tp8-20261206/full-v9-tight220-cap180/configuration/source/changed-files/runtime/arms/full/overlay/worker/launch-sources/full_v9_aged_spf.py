"""Deterministic queue-change-only aged shortest prompt ordering.

No clock, request identity, cache query, collective, or per-request log is used.
Only existing timing census rows obtain a cumulative summary via snapshot().
"""
import os

_LAST_STATS = None


def _stats(scheduler):
    global _LAST_STATS
    value=getattr(scheduler, '_osdi_aged_spf_stats', None)
    if value is None:
        value=dict(policy='AGED-SPF', alpha=int(os.environ.get('OSDI_AGED_SPF_ALPHA','2048')),
                   enqueue_calls=0, new_enqueues=0, retracted_enqueues=0, seq_now=0,
                   first_seq=None, last_seq=None, reorder_calls=0, order_changes=0,
                   tier0_observations=0, max_tier0=0, max_waiting=0)
        scheduler._osdi_aged_spf_stats=value
    _LAST_STATS=value
    return value


def enqueue(scheduler, req, is_retracted=False):
    stats=_stats(scheduler)
    if not hasattr(req, '_osdi_enqueue_seq'):
        scheduler._osdi_enqueue_seq=getattr(scheduler, '_osdi_enqueue_seq',0)+1
        req._osdi_enqueue_seq=scheduler._osdi_enqueue_seq
        stats['new_enqueues']+=1
        if stats['first_seq'] is None:stats['first_seq']=req._osdi_enqueue_seq
        stats['last_seq']=req._osdi_enqueue_seq
    retracted=bool(is_retracted or getattr(req,'retracted_stain',False))
    if retracted:req._osdi_aged_retracted=True
    stats['enqueue_calls']+=1
    stats['retracted_enqueues']+=int(retracted)
    stats['seq_now']=scheduler._osdi_enqueue_seq


def tier0(req):
    state=getattr(req,'_osdi_timing_state',None)
    return bool(getattr(req,'_osdi_aged_retracted',False)
                or getattr(req,'retracted_stain',False)
                or (state is not None and state['issued'] and state['noop_epochs'] is None))


def reorder(scheduler):
    stats=_stats(scheduler);queue=scheduler.waiting_queue
    pinned=[];pending=[]
    for req in queue:
        (pinned if tier0(req) else pending).append(req)
    seq_now=scheduler._osdi_enqueue_seq;alpha=stats['alpha']
    pending.sort(key=lambda req:(len(req.origin_input_ids)-alpha*(seq_now-req._osdi_enqueue_seq),req._osdi_enqueue_seq))
    ordered=pinned+pending
    stats['order_changes']+=int(any(a is not b for a,b in zip(queue,ordered)))
    queue[:]=ordered
    stats['reorder_calls']+=1
    stats['tier0_observations']+=len(pinned)
    stats['max_tier0']=max(stats['max_tier0'],len(pinned))
    stats['max_waiting']=max(stats['max_waiting'],len(queue))


def snapshot():
    return dict(_LAST_STATS) if _LAST_STATS is not None else None
