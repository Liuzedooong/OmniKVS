"""Compare a bounded native wait with opening an additional unshared rolling reader."""
from time import monotonic_ns


import os
from prices import load_prices

_path = os.getenv('OSDI_H20_WAIT_PRICES')
_prices = load_prices(_path) if _path else None
if _prices is not None:
    NATIVE_STEP_S = _prices['native_step_s']
    MAPPED_EXTRA_S_PER_TOKEN = _prices['mapped_extra_s_per_token']
    RESTORE_FIXED_S = _prices['restore_fixed_s']
    RESTORE_S_PER_TOKEN = _prices['restore_s_per_token']
MAX_HOLD_S = float(os.environ.get("OSDI_MAX_HOLD_S", "10.0"))
MIN_RELATIVE_SAVING = 0.15


def estimate(missing, wanted, available, remaining, footprints, page_size, *, pinned=0, resident_step_s=0.0):
    """Price rolling and waiting at the same peer/candidate decode progress."""
    if _prices is None or not footprints or remaining < 1 or available >= wanted:
        return None
    # The committed request-private tails are disjoint. Cached prefixes may
    # alias across peers. Count at most the largest shared-prefix footprint.
    steps = max(left for left, _, _ in footprints)
    release = max(0, max(prefix // page_size * page_size for _, _, prefix in footprints) - pinned)
    release += sum((committed - prefix) // page_size * page_size
                   for _, committed, prefix in footprints)
    step_s = NATIVE_STEP_S + resident_step_s
    wait_s = steps * step_s
    if available + release < wanted or not 0 < wait_s < MAX_HOLD_S:
        return None
    progress = min(steps, remaining)
    mixed_extra = progress * missing * MAPPED_EXTRA_S_PER_TOKEN
    serial_extra = progress * step_s + RESTORE_FIXED_S + missing * RESTORE_S_PER_TOKEN
    return dict(hold=mixed_extra > serial_extra * (1 + MIN_RELATIVE_SAVING),
                peer_remaining_steps=steps, common_progress_steps=progress,
                wait_s=wait_s, rolling_extra_s=mixed_extra, serial_extra_s=serial_extra,
                native_deficit_tokens=wanted - available, release_floor_tokens=release)


def wait_for_native_capacity(adder, req, shape, total_tokens, active, emit, *, proposal=None):
    """Re-evaluate after every stock NO_TOKEN, with a per-attempt liveness bound."""
    import full_tp

    if proposal is None and (shape.head or active):
        return False
    now = monotonic_ns()
    scope = full_tp.request(req)
    prior = getattr(req, "_osdi_rolling_cost_wait", None)
    if prior is not None and prior[0] != scope:
        prior = None
    expired = prior is not None and now - prior[1] >= MAX_HOLD_S * 1e9
    running = adder.running_batch
    peers = tuple(r for r in running.reqs if r is not req and not r.finished()) if running else ()
    footprints = []
    live_peers = []
    for peer in peers:
        if getattr(peer, "_osdi_host_resident", None) is not None or peer.kv.req_pool_idx is None:
            continue
        left = peer.sampling_params.max_new_tokens - len(peer.output_ids)
        committed = peer.kv.kv_committed_len
        protected = min(committed, peer.kv.cache_protected_len or 0)
        if left > 0 and committed > 0:
            footprints.append((left, committed, protected))
            live_peers.append(peer.rid)
    result = None
    if _prices is not None and footprints and not expired and (proposal is not None or len(footprints) == len(peers)):
        unshared = shape.missing
        if proposal is not None and active:
            new_pages = frozenset(proposal.host_slots[::adder.page_size])
            shared = set()
            for obj in active.values():
                witness = obj.get("single_reader_source")
                if witness is not None and witness.live():
                    shared.update(new_pages.intersection(obj["osdi_host_page_starts"]))
            unshared = max(0, shape.missing - len(shared)*adder.page_size)
        # Other owners keep their protected native heads. Their compressed
        # spans are never counted as native capacity released by a peer.
        still_pinned = shape.head + sum(obj["shape"].head for obj in active.values())
        resident_step = sum(obj["shape"].missing for obj in active.values()) * MAPPED_EXTRA_S_PER_TOKEN
        result = estimate(unshared, int(total_tokens), int(adder.rem_total_tokens),
                          req.sampling_params.max_new_tokens - len(req.output_ids), footprints, adder.page_size,
                          pinned=still_pinned, resident_step_s=resident_step)
    local = bool(result and result["hold"])
    hold = full_tp.unanimous("private_wait_native_cost", scope, local)
    if hold and prior is None:
        req._osdi_rolling_cost_wait = (scope, now)
        emit("missing_suffix_wait_for_native_cost", rid=req.rid, missing_tokens=shape.missing,
             peers=live_peers, **result)
    elif not hold and prior is not None and not getattr(req, "_osdi_rolling_cost_wait_released", False):
        req._osdi_rolling_cost_wait_released = True
        emit("missing_suffix_wait_for_native_cost_released", rid=req.rid,
             reason="deadline" if expired else "no_longer_advantageous", elapsed_ns=now-prior[1])
    return hold
