"""Limit private decode to the captured graph and forecast usable native releases."""
from time import monotonic_ns

from rolling_capacity_cost import _prices as WAIT_PRICES, MIN_RELATIVE_SAVING

if WAIT_PRICES is not None:
    MAPPED_EXTRA_S_PER_TOKEN = WAIT_PRICES["mapped_extra_s_per_token"]
    NATIVE_STEP_S = WAIT_PRICES["native_step_s"]
    RESTORE_FIXED_S = WAIT_PRICES["restore_fixed_s"]
    RESTORE_S_PER_TOKEN = WAIT_PRICES["restore_s_per_token"]


GRAPH_ROWS = 8
import os as _os
BACKFILL_NS = int(_os.environ.get("OSDI_BACKFILL_NS", str(8_000_000_000)))
HOLD_S = float(_os.environ.get("OSDI_HOLD_S", "10"))
LONG_ZERO_HEAD = 65_536


def owner_limit():
    return 1


def ledger():
    from missing_suffix.execution import PENDING
    import resident

    return (*resident.ACTIVE.values(), *PENDING.values())


def reject_once(req, key, emit, **data):
    if getattr(req, "_osdi_ceiling_rejection", None) != key:
        req._osdi_ceiling_rejection = key
        emit("missing_suffix_ceiling_deferred", rid=req.rid, reason=key, **data)


def allow_rolling(adder, req, active, pending, emit):
    import full_tp

    rows = adder.running_batch.batch_size() + len(adder.can_run_list)
    limit = owner_limit()
    count = len(active) + len(pending)
    room = GRAPH_ROWS if count == 0 or limit == 1 else 4
    allowed = count < limit and rows < room
    if full_tp.unanimous("ceiling_private_admission", full_tp.request(req), allowed):
        return True
    reason = "owner_limit" if count >= limit else "graph_rows"
    adder._osdi_ceiling_retryable = req.rid
    reject_once(req, reason, emit, occupied=count, running_and_staged=rows)
    return False


def slab_rolling_max_tokens():
    """Max missing tokens whose Q4 K+V frames fit in the GPU GG slab (zero PCIe streaming)."""
    import os
    override = os.environ.get("OSDI_SLAB_ROLLING_MAX_TOKENS")
    if override is not None:
        return int(override)
    from missing_suffix.geometry import FRAME_BYTES, GG_SLAB_BYTES, PAGE
    # Reserve ~30% of the shared GG slab for ordinary codec frames and rolling scratch.
    usable_bytes = (GG_SLAB_BYTES * 7) // 10
    return max(1, usable_bytes // (2 * FRAME_BYTES)) * PAGE


def allow_rolling_shape(adder, req, shape, emit):
    """Admit rolling only when the missing suffix fits in the GPU-resident Q4 slab."""
    import os
    import full_tp

    cap = slab_rolling_max_tokens()
    fits = (
        shape.missing <= cap
        or (adder.running_batch.is_empty() and not adder.can_run_list)
        or os.environ.get("OSDI_FULL_COST_DIAGNOSTIC_BYPASS") == "1"
    )
    if full_tp.unanimous("ceiling_slab_rolling_fit", full_tp.request(req), fits):
        return True
    # Intentionally do NOT set adder._osdi_ceiling_retryable: this request must
    # wait natively with zero per-tick spin and wake cleanly on peer departure
    # or write_ack_retry, while bounded backfill remains available for followers.
    reject_once(
        req,
        "exceeds_gpu_slab_rolling_cap",
        emit,
        head_tokens=shape.head,
        missing_tokens=shape.missing,
        cap_tokens=cap,
    )
    return False


def follower_footprint(req):
    output = req.sampling_params.max_new_tokens - len(req.output_ids)
    prompt = len(req.full_untruncated_fill_ids)
    return prompt, max(0, output)


def can_backfill(req, tree, allocator, private, *, adder):
    """Bill native allocation and lock opportunity at the stock match."""
    page = allocator.page_size
    prompt, remaining = follower_footprint(req)
    hit = len(req.prefix_indices)
    bill = dict(input_tokens=prompt, output_tokens_remaining=remaining, device_hit_tokens=hit,
                host_hit_tokens=req.host_hit_length, lock_evictable_charge_tokens=None)
    req._osdi_ceiling_growth_bill = bill
    if hit > prompt or (not hit) != tree.tree_core.is_root(req.last_node):
        bill["reason"] = "unknown_native_match"
        return False
    new_input = page_round(prompt - hit, page)
    new_output = page_round(remaining, page)
    growth = page_round(prompt - hit + remaining, page)
    bill.update(new_input_slots=new_input, new_output_slots=new_output, combined_growth_slots=growth)
    if remaining > 1024:
        bill["reason"] = "bounded_follower_output"
        return False

    # Use the same acquire and release as add_one_req. The probe neither
    # changes the match nor selects/commits a batch. Host hits still need
    # native FULL slots. The real adder independently validates all gates.
    free = allocator.available_size()
    before = tree.full_evictable_size()
    with adder._lock_node(req.last_node):
        after = tree.full_evictable_size()
        locked_budget = adder.rem_total_tokens
        unchanged_free = free == allocator.available_size()
    if not unchanged_free or tree.full_evictable_size() != before or not 0 <= before - after <= hit:
        bill["reason"] = "unstable_native_lock_bill"
        return False
    overhead = adder.per_req_token_overhead + adder._mamba_gap_budget_for_req(req)
    debit = growth + overhead
    native_demand = prompt - hit + adder._swa_new_tokens(req) + overhead
    handoff = max(obj["shape"].missing for obj in private)
    # A verified, revocable view can fund the future handoff floor. A new
    # native request must still fit after locking, without spending that view.
    recoverable = 0
    if len(private) == 1:
        owner = private[0]
        lease = owner.get("native_reuse")
        if lease is not None and lease.allocator is allocator and allocator.free_group is None:
            recoverable = paid_view_tokens(owner, page)
    open_capacity = free + before + recoverable
    protected = allocator.size // 10
    handoff_feasible = open_capacity >= handoff
    if handoff_feasible:
        protected = max(protected, handoff)
    available_after_debit = free + after - debit
    physical_slack = available_after_debit + recoverable - protected
    bounded = handoff_feasible or growth <= 8192
    allowed = bounded and available_after_debit >= 0 and physical_slack >= 0 and locked_budget > native_demand
    bill.update(free_tokens=free, evictable_before_lock_tokens=before,
                evictable_after_lock_tokens=after, lock_evictable_charge_tokens=before-after,
                locked_adder_remaining_tokens=locked_budget, native_adder_demand_tokens=native_demand,
                total_growth_debit_tokens=debit, handoff_floor_tokens=protected, handoff_was_feasible=handoff_feasible,
                revocable_handoff_tokens=recoverable, hard_supply_after_debit=available_after_debit,
                physical_slack_tokens=physical_slack, reason=(
                    "eligible" if allowed else "native_capacity" if bounded else "bounded_follower_work"))
    return allowed


def prefix_keys(tree, peer, protected, page):
    if protected < page:
        return frozenset()
    receipt = getattr(peer, "lock_receipt", None)
    node = getattr(peer, "last_node", None)
    core = getattr(tree, "tree_core", None)
    if core is None or receipt is None or receipt.node_id != node:
        return None
    stamp = (receipt, node, protected)
    prior = getattr(peer, "_osdi_ceiling_prefix_keys", None)
    if prior is not None and prior[0] == stamp:
        return prior[1]
    pages = (*core.get_prefix_hash_values(node), *core.get_hash_values(node))
    count = protected // page
    keys = frozenset(pages[:count]) if len(pages) >= count else None
    peer._osdi_ceiling_prefix_keys = stamp, keys
    return keys


def earliest_release(wanted, available, peers, page, step_s, *, still_pinned, pinned_unknown):
    """Find the first finishing cohort that frees enough native capacity."""
    ordered = sorted(peers, key=lambda r: r[0])
    released, private = set(), 0
    for index, (left, committed, protected, keys) in enumerate(ordered):
        wait_s = left * step_s
        if wait_s >= HOLD_S:
            break
        private += (committed - protected) // page * page
        if keys is not None:
            released.update(keys)
        if index + 1 < len(ordered) and ordered[index + 1][0] == left:
            continue
        surviving = set(still_pinned)
        unknown = pinned_unknown
        for _, _, before, prefix in ordered[index + 1:]:
            if prefix is None:
                unknown += before
            else:
                surviving.update(prefix)
        exposed_prefix = max(0, len(released - surviving) * page - unknown)
        freed = private + exposed_prefix
        if available + freed >= wanted:
            return left, wait_s, freed, index + 1
    return None


def wait_for_native_capacity(adder, req, shape, total_tokens, active, emit, *, proposal=None):
    import full_tp

    now = monotonic_ns()
    scope = full_tp.request(req)
    prior = getattr(req, "_osdi_rolling_cost_wait", None)
    if prior is not None and prior[0] != scope:
        prior = None
    opened = prior[1] if prior else now
    deadline_ns = opened + int(HOLD_S * 1e9)
    maximum_ns = opened + 90_000_000_000
    running = adder.running_batch
    peers = tuple(r for r in running.reqs if r is not req and not r.finished()) if running else ()
    page, tree = adder.page_size, adder.tree_cache
    available, wanted = int(adder.rem_total_tokens), int(total_tokens)
    remaining = req.sampling_params.max_new_tokens - len(req.output_ids)
    result = None
    bypassed = getattr(adder, "_osdi_v3_blocked_incumbent", None)
    if WAIT_PRICES is not None and now < maximum_ns and available < wanted and remaining > 0 and peers:
        pinned = current_candidate_keys(tree, req, shape, page, proposal)
        uncertain = shape.head if pinned is None else 0
        pinned = pinned or frozenset()
        footprints, survivors, active_costs, horizons = [], [], [], []
        paid_views = {}
        owners = {obj["id"]:obj for obj in active.values()}
        for peer in peers:
            left = peer.sampling_params.max_new_tokens - len(peer.output_ids)
            if left <= 0:
                continue
            horizons.append(left)
            obj = owners.get(peer.rid)
            if obj is not None:
                ready = paid_view_tokens(obj, page)
                if ready:
                    paid_views[id(obj["native_reuse"])] = ready
                active_costs.append((left, obj["shape"].missing - ready))
            committed = peer.kv.kv_committed_len
            protected = min(committed, peer.kv.cache_protected_len or 0)
            if (peer.kv.req_pool_idx is None or not committed or obj is not None
                    or getattr(peer, "_osdi_host_resident", None) is not None):
                uncertain += max(protected, obj["shape"].head if obj is not None else 0)
                survivors.append(left)
                continue
            footprints.append((left, committed, protected, prefix_keys(tree, peer, protected, page)))
        for peer in adder.can_run_list:
            if peer is not req and all(peer is not running_peer for running_peer in peers):
                uncertain += len(peer.prefix_indices) + peer.host_hit_length
                left = peer.sampling_params.max_new_tokens - len(peer.output_ids)
                if left > 0:
                    survivors.append(left)
        step_s, step_source = progress_step_time(req, scope, now, peers, active_costs)
        native_rate = None if active_costs else measured_native_step(tree, peers, now)
        if native_rate is not None:
            step_s, step_source = native_rate, "two_live_native_intervals"
        measured = native_rate is not None
        horizon_s = ((maximum_ns if measured else deadline_ns) - now) / 1e9
        forecast = release_at_stock_budget(wanted, available, footprints, page, pinned=pinned,
                                           uncertain=uncertain, survivors=survivors, step_s=step_s,
                                           horizon_s=horizon_s)
        if forecast is not None:
            steps, released, count = forecast
            cost = common_endpoint_cost(steps, remaining, shape.missing, active_costs, horizons, step_s)
            release_ns = now + int(cost["wait_s"] * 1e9)
            # Backfill normally uses resources that the blocked head cannot
            # spend. Opening a mapped reader also spends *every* peer's time.
            # Charge that externality before overriding the native incumbent.
            # At the head, the usual weighted throughput/tail comparison applies.
            no_backfill_gain = bypassed is not None and not (
                cost["rolling_all_group_completion_s"] < cost["native_all_group_completion_s"]
                and cost["rolling_added_jct_s"] * (1 + MIN_RELATIVE_SAVING) < cost["native_added_jct_s"])
            extended = release_ns >= deadline_ns and measured
            extension_proof = {}
            if extended:
                favorable, extension_proof = extended_wait_cost(steps, remaining, shape.missing, horizons, step_s, page)
                if favorable:
                    deadline_ns = maximum_ns
            if release_ns < deadline_ns and (extended or cost["prefer_native"] or no_backfill_gain):
                reason = ("measured_extended_release" if extended else
                          "blocked_head_retains_native" if no_backfill_gain else "earliest_release")
                result = dict(reason=reason, blocked_incumbent=bypassed, peer_remaining_steps=steps,
                              releasing_peers=count, release_floor_tokens=released,
                              release_monotonic_ns=release_ns, wait_deadline_monotonic_ns=deadline_ns,
                              native_step_s=step_s, native_step_source=step_source, peer_count=len(horizons),
                              candidate_remaining_steps=remaining, ready_paid_view_tokens=sum(paid_views.values()),
                              active_mapped_tokens=sum(tokens for _, tokens in active_costs), **cost, **extension_proof)
    hold = full_tp.unanimous("private_wait_native_cost", scope, result is not None)
    if hold:
        if prior is None:
            req._osdi_rolling_cost_wait = (scope, now, "earliest_release")
        last_reason = getattr(req, "_osdi_wait_receipt_reason", None)
        if getattr(req, "_osdi_ceiling_wait_state", None) != (scope, True) or result["reason"] != last_reason:
            req._osdi_ceiling_wait_state = (scope, True)
            req._osdi_wait_receipt_reason = result["reason"]
            emit("missing_suffix_wait_for_native_cost", rid=req.rid, missing_tokens=shape.missing,
                 peers=[r.rid for r in peers], longest_peer_steps=max(
                     r.sampling_params.max_new_tokens-len(r.output_ids) for r in peers),
                 native_deficit_tokens=wanted-available, **result)
    elif prior is not None and getattr(req, "_osdi_ceiling_wait_state", (scope, True)) == (scope, True):
        req._osdi_ceiling_wait_state = (scope, False)
        emit("missing_suffix_wait_for_native_cost_released", rid=req.rid,
             reason="deadline" if now >= deadline_ns else "no_longer_advantageous",
             elapsed_ns=now-prior[1])
    return hold


def page_round(tokens, page):
    return -(-tokens // page) * page


def paid_view_tokens(obj, page):
    """Read only physically allocated, ready, version-bound native pages."""
    lease, proof = obj.get("native_reuse"), obj.get("host_read_proof")
    if lease is None or proof is None or obj.get("status") != "compressed":
        return 0
    if lease.closed or not lease.ready.query() or not proof.live() or proof.owner.native_reuse is not lease:
        return 0
    pages = lease.pages
    if (not 0 < pages <= len(proof.pages) or pages * page > obj["shape"].missing
            or lease.slots.numel() != pages * page):
        return 0
    entry = lease.readers.get(proof.rid)
    if entry is None or entry[0] is not obj or entry[1] is not proof or entry[4] is not proof.pages:
        return 0
    if tuple(p.version for p in proof.pages[:pages]) != lease.key:
        return 0
    return pages * page


def common_endpoint_cost(steps, remaining, missing, active_costs, peer_horizons, step_s):
    """Price the focal and every current peer's remaining completion time."""
    def baseline(progress):
        return (progress * step_s
                + sum(min(horizon, progress) * tokens * MAPPED_EXTRA_S_PER_TOKEN
                      for horizon, tokens in active_costs))

    restore = RESTORE_FIXED_S + missing * RESTORE_S_PER_TOKEN
    mapped_step = missing * MAPPED_EXTRA_S_PER_TOKEN
    rolling_focal = baseline(remaining) + remaining * mapped_step
    native_focal = baseline(steps + remaining) + restore
    rolling_peers, native_peers = [], []
    rolling_work = remaining * mapped_step
    native_work = native_focal - baseline(remaining)
    for left in peer_horizons:
        mapped = min(left, remaining) * mapped_step
        pause = restore if left > steps else 0.0
        rolling_peers.append(baseline(left) + mapped)
        native_peers.append(baseline(left) + pause)
        rolling_work += mapped
        native_work += pause
    rolling_group = max(rolling_focal, baseline(steps) + min(steps, remaining) * mapped_step)
    all_rolling = max((rolling_group, *rolling_peers))
    all_native = max((native_focal, *native_peers))
    # Compare marginal wait/rolling work, so a long peer's common baseline
    # does not swallow the benefit of finishing at the earliest release.
    prefer_native = (native_focal <= rolling_group and all_native <= all_rolling
                     and rolling_work > native_work * (1 + MIN_RELATIVE_SAVING))
    return dict(wait_s=baseline(steps), restore_pause_s=restore,
                rolling_focal_completion_s=rolling_focal, native_focal_completion_s=native_focal,
                rolling_peers_sum_completion_s=sum(rolling_peers), native_peers_sum_completion_s=sum(native_peers),
                rolling_sum_jct_s=rolling_focal + sum(rolling_peers), native_sum_jct_s=native_focal + sum(native_peers),
                rolling_added_jct_s=rolling_work, native_added_jct_s=native_work,
                rolling_group_completion_s=rolling_group, native_group_completion_s=native_focal,
                rolling_all_group_completion_s=all_rolling, native_all_group_completion_s=all_native,
                prefer_native=prefer_native)


def progress_step_time(req, scope, now, peers, active_costs):
    """Use elapsed time and actual output progress from a stable live cohort."""
    positions = {(r.rid, r.cache_request_handle.attempt_id): len(r.output_ids) for r in peers}
    last = getattr(req, "_osdi_ceiling_peer_progress", None)
    if last is None or last[0] != scope or last[2].keys() != positions.keys():
        req._osdi_ceiling_peer_progress = scope, now, positions, None
        return NATIVE_STEP_S, "proxy"
    _, begin, previous, observed = last
    elapsed = now - begin
    if elapsed >= 250_000_000:
        growth = max(positions[key] - previous[key] for key in positions)
        if growth > 0:
            # The sampled duration already includes any active mapped work.
            # Remove that component before using the native baseline below.
            mapped = sum(tokens for _, tokens in active_costs) * MAPPED_EXTRA_S_PER_TOKEN
            measured = elapsed / 1e9 / growth - mapped
            observed = max(NATIVE_STEP_S, measured)
            req._osdi_ceiling_peer_progress = scope, now, positions, observed
    return (observed, "output_progress") if observed is not None else (NATIVE_STEP_S, "proxy")


def release_at_stock_budget(wanted, available, footprints, page, *, pinned, uncertain, survivors, step_s=None, horizon_s=None):
    """Find the earliest finishing cohort with a conservative slot forecast."""
    if step_s is None:
        step_s = NATIVE_STEP_S
    ordered = sorted(footprints, key=lambda row: row[0])
    exposed, private = set(), 0
    for index, (left, committed, protected, keys) in enumerate(ordered):
        if left * step_s >= (HOLD_S if horizon_s is None else horizon_s):
            break
        private += (committed - protected) // page * page
        if keys is not None:
            exposed.update(keys)
        later = ordered[index + 1:]
        if later and later[0][0] == left:
            continue
        covered, unknown = set(pinned), uncertain
        for _, _, before, prefix in later:
            if prefix is None:
                unknown += before
            else:
                covered.update(prefix)
        prefix_release = max(0, len(exposed - covered) * page - unknown)
        # Live decode rows outside the finishing cohort can each enter a
        # new page while we wait. Do not assume their future budget is free.
        future = sum(page_round(left, page) for _ in later)
        future += sum(page_round(min(left, horizon), page) for horizon in survivors)
        slots = private + prefix_release - future
        if available + slots > wanted:
            return left, slots, index + 1
    return None


def current_candidate_keys(tree, req, shape, page, proposal):
    if not shape.head:
        return frozenset()
    if proposal is None or req.last_node != proposal.device_node or len(req.prefix_indices) != shape.head:
        return None
    core, node = tree.tree_core, req.last_node
    pages = (*core.get_prefix_hash_values(node), *core.get_hash_values(node))
    return frozenset(pages) if len(pages) == shape.head // page else None


def observe_native_cadence(tree, running, previous, now):
    """Measure a stable, all-native cohort before a waiting request first arrives."""
    if WAIT_PRICES is None:
        return
    if (not running or not previous or not previous.forward_mode.is_decode()
            or len(running.reqs) != len(previous.reqs) or not running.reqs
            or any(r is not p or getattr(r, "_osdi_host_resident", None) is not None
                   or getattr(r, "cache_request_handle", None) is None
                   for r, p in zip(running.reqs, previous.reqs))):
        tree._osdi_native_cadence = None
        return
    keys = tuple((r.rid, r.cache_request_handle.attempt_id) for r in running.reqs)
    progress = tuple(len(r.output_ids) for r in running.reqs)
    saved = getattr(tree, "_osdi_native_cadence", None)
    if saved is None or saved[0] != keys:
        tree._osdi_native_cadence = (keys, now, progress, ())
        return
    _, start, initial, rates = saved
    if now - start < 250_000_000:
        return
    gains = [current - initial_row for current, initial_row in zip(progress, initial)]
    if min(gains) >= 4 and min(gains) == max(gains):
        rate = (now - start) / 1e9 / min(gains)
        rates = (*rates[-1:], rate)
    else:
        rates = ()
    tree._osdi_native_cadence = (keys, now, progress, rates)


def measured_native_step(tree, peers, now):
    record = getattr(tree, "_osdi_native_cadence", None)
    if record is None or len(record[3]) != 2 or not 0 <= now-record[1] <= 500_000_000:
        return None
    keys = tuple((r.rid, r.cache_request_handle.attempt_id) for r in peers)
    return max(record[3]) if keys == record[0] else None


def extended_wait_cost(steps, remaining, missing, peers, native_step, page):
    """Compare waiting with rolling until the same release, then free promotion.

    Price rolling optimistically using this model's frame size and slab capacity.
    """
    from missing_suffix.geometry import FRAME_BYTES, GG_SLAB_BYTES
    # Give rolling credit for the entire slab, including the ordinary reserve.
    free_pages = GG_SLAB_BYTES // (2 * FRAME_BYTES)
    effective = max(0, missing - free_pages * page)
    tax = effective * MAPPED_EXTRA_S_PER_TOKEN
    until_release = min(steps, remaining)
    restore = RESTORE_FIXED_S + missing * RESTORE_S_PER_TOKEN
    native_times = [(steps + remaining) * native_step + restore]
    rolling_times = [remaining * native_step + until_release * tax]
    wait_work = steps * native_step + restore
    rolling_work = until_release * tax
    for left in peers:
        stalled = min(left, until_release) * tax
        restore_delay = restore if left > steps else 0
        native_times.append(left * native_step + restore_delay)
        rolling_times.append(left * native_step + stalled)
        wait_work += restore_delay
        rolling_work += stalled
    favorable = (effective > 0 and max(native_times) <= max(rolling_times)
                 and wait_work * (1 + MIN_RELATIVE_SAVING) < rolling_work)
    return favorable, dict(extended_native_end_s=max(native_times), extended_rolling_end_s=max(rolling_times),
                           extended_wait_added_s=wait_work, extended_rolling_added_s=rolling_work,
                           optimistic_mapped_tokens=effective)


def head_shadow_steps(head, running_batch, allocator):
    """Return EASY-Backfilling shadow steps before running peers free enough native pool for head.

    Returns 0 whenever the currently running batch does NOT physically prevent `head`
    from fitting natively in `allocator.size` (preserving strict anti-starvation).
    """
    if head is None or running_batch is None or running_batch.is_empty():
        return 0
    head_need = len(getattr(head, "origin_input_ids", ()))
    if head_need <= 0 or head_need > allocator.size:
        return 0
    peers = []
    total_pinned = 0
    for req in running_batch.reqs:
        if req is head or req.finished():
            continue
        kv = getattr(req, "kv", None)
        committed = (getattr(kv, "kv_committed_len", 0) or 0) or len(getattr(req, "origin_input_ids", ()))
        left = max(1, req.sampling_params.max_new_tokens - len(req.output_ids))
        peers.append((left, committed))
        total_pinned += committed
    if allocator.size - total_pinned >= head_need:
        return 0
    peers.sort(key=lambda item: item[0])
    freed = 0
    for left, committed in peers:
        freed += committed
        if allocator.size - (total_pinned - freed) >= head_need:
            return left
    return peers[-1][0] if peers else 0
