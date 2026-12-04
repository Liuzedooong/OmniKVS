"""Reconstruct four-component native final ACKs from one rank's original trace.

This module has no I/O and changes no audit, trace, runtime, or acceptance flag.
Logical identifiers contain no PID, Host address, frame key, or local timestamp.
"""
from collections import Counter, defaultdict
from math import isfinite
from full_v2_trace_format import expand_events

FRAME_PHASES = ('rev15_frame_enqueued', 'rev15_frame_captured', 'rev15_frame_sealed')
BOUNDARIES = ('rev9_backup_submitted', 'osdi_placement_ticket_owners',
              'rev15_ticket_capture_complete', 'rev15_ticket_seal_complete')
COMPONENTS = frozenset(('k', 'v', 'temporal', 'conv'))


def ack_witnesses(events):
    """Return exact closed witnesses, partial owners, and evidence problems.

    The caller must supply the events belonging to one rank-ready PID. Repeated
    node IDs are disambiguated by consecutive owner-claim time intervals; an ACK
    before sealing or after the next claim is never used for the preceding owner.
    A legal owner containing fewer than four components is reported as partial,
    even if it closes successfully; it never contributes a four-component witness.
    """
    tickets = defaultdict(lambda: {'boundaries': defaultdict(list), 'frames': defaultdict(dict)})
    final_acks = defaultdict(list)
    problems, rank_ids, process_ids = [], set(), set()
    supplemental = 0

    def issue(code, **fields):
        problems.append(dict(code=code, **fields))

    def owner_key(row):
        return (row['action_attempt_id'], row['intent_id'], row['node_id'], row['route'])

    for row in expand_events(events):
        event = row.get('event')
        if event not in (*FRAME_PHASES, *BOUNDARIES, 'rev15_native_write_ack', 'rev15_tp2_final_ready_registration'):
            continue
        try:
            stamp = row['time_unix']
            if not isinstance(stamp, (int, float)) or not isfinite(stamp):
                raise ValueError('non-finite timestamp')
            if 'pid' in row:
                process_ids.add(row['pid'])
            if 'tp_rank' in row:
                rank_ids.add(row['tp_rank'])
            if event == 'rev15_native_write_ack':
                final_acks[row['ack_id']].append(stamp)
                continue
            if event == 'rev15_tp2_final_ready_registration':
                supplemental += 1
                continue
            seq = row['sequence']
            if type(seq) is not int or seq < 0:
                raise ValueError('invalid sequence')
            ticket = tickets[seq]
            if event in FRAME_PHASES:
                generation = row['frame_generation']
                if type(generation) is not int or generation < 0:
                    raise ValueError('invalid frame generation')
                key = (tuple(row['frame_key']), generation)
                if event in ticket['frames'][key]:
                    issue('duplicate_frame_phase', sequence=seq, phase=event)
                ticket['frames'][key][event] = (stamp, owner_key(row), row['component'],
                                                row['raw_bytes'], row['staging_bytes'])
            else:
                ticket['boundaries'][event].append(row)
        except (KeyError, TypeError, ValueError) as error:
            issue('invalid_event', event=event, detail=str(error))

    if len(process_ids) > 1 or len(rank_ids) > 1:
        issue('mixed_rank_or_pid', pids=sorted(process_ids), ranks=sorted(rank_ids))
    states = {}
    claims = defaultdict(list)
    partial = []
    totals = Counter()
    for seq, ticket in sorted(tickets.items()):
        before = len(problems)
        boundaries, frames = ticket['boundaries'], ticket['frames']
        if any(len(boundaries[name]) != 1 for name in BOUNDARIES):
            issue('ticket_boundary_count', sequence=seq,
                  counts={name: len(boundaries[name]) for name in BOUNDARIES})
            continue
        submitted, owners_event, captured, sealed = (boundaries[name][0] for name in BOUNDARIES)
        try:
            expected = {owner_key(owner): owner for owner in owners_event['owners']}
            if not expected or len(expected) != len(owners_event['owners']):
                issue('duplicate_or_empty_owners', sequence=seq)
            if not (submitted['time_unix'] <= owners_event['time_unix'] <= captured['time_unix'] <= sealed['time_unix']):
                issue('ticket_boundary_order', sequence=seq)
            observed = defaultdict(lambda: {'frames': 0, 'staging_bytes': 0, 'components': Counter()})
            for frame_id, phases in frames.items():
                if set(phases) != set(FRAME_PHASES):
                    issue('frame_phase_identity_mismatch', sequence=seq, phases=sorted(phases), generation=frame_id[1])
                    continue
                enqueued, capture_row, seal_row = (phases[name] for name in FRAME_PHASES)
                if not enqueued[1:] == capture_row[1:] == seal_row[1:]:
                    issue('frame_owner_component_or_size_drift', sequence=seq, generation=frame_id[1])
                if not (owners_event['time_unix'] <= enqueued[0] <= capture_row[0] <= seal_row[0] <= sealed['time_unix']
                        and capture_row[0] <= captured['time_unix']):
                    issue('frame_time_order', sequence=seq, generation=frame_id[1])
                owner, component, raw_bytes, staging_bytes = enqueued[1:]
                if component not in COMPONENTS or type(raw_bytes) is not int or raw_bytes <= 0 or type(staging_bytes) is not int or staging_bytes <= 0:
                    issue('invalid_frame_component_or_size', sequence=seq)
                observed[owner]['frames'] += 1
                observed[owner]['staging_bytes'] += staging_bytes
                observed[owner]['components'][component] += 1
            if set(observed) != set(expected):
                issue('ticket_owner_identity_mismatch', sequence=seq)
            expected_frame_count = sum(owner['frames'] for owner in expected.values())
            if not (captured['frames'] == sealed['frames'] == len(frames) == expected_frame_count):
                issue('ticket_frame_count_mismatch', sequence=seq, captured=captured['frames'], sealed=sealed['frames'],
                      distinct_frames=len(frames), expected_frames=expected_frame_count)
            components_by_owner = {}
            for owner, expected_owner in expected.items():
                observed_owner = observed.get(owner, {})
                if observed_owner.get('frames') != expected_owner['frames']:
                    issue('owner_frame_count_mismatch', sequence=seq, owner=owner)
                if ('staging_bytes' in expected_owner and observed_owner.get('staging_bytes') != expected_owner['staging_bytes']):
                    issue('owner_staging_bytes_mismatch', sequence=seq, owner=owner)
                components_by_owner[owner] = tuple(sorted(observed_owner.get('components', {}).items()))
                claims[owner[2]].append((owners_event['time_unix'], seq, owner))
            states[seq] = dict(valid=len(problems) == before, seal=sealed['time_unix'],
                               owners=set(expected), components=components_by_owner, acked=set())
            totals['frames'] += len(frames)
            totals['owners'] += len(expected)
        except (KeyError, TypeError, ValueError) as error:
            issue('invalid_ticket', sequence=seq, detail=str(error))

    matched_acks = 0
    for node, node_claims in claims.items():
        node_claims.sort()
        node_acks = sorted(final_acks.get(node, ()))
        if len(node_claims) != len(node_acks):
            issue('owner_ack_count_mismatch', node=node, claims=len(node_claims), acks=len(node_acks))
        for position, (claim_time, seq, owner) in enumerate(node_claims):
            end = node_claims[position+1][0] if position+1 < len(node_claims) else float('inf')
            in_window = [stamp for stamp in node_acks if claim_time <= stamp < end]
            if len(in_window) != 1:
                issue('owner_ack_interval_ambiguous', sequence=seq, owner=owner, acks=len(in_window))
                continue
            if in_window[0] < states[seq]['seal']:
                issue('ack_before_ticket_seal', sequence=seq, owner=owner)
                continue
            states[seq]['acked'].add(owner)
            matched_acks += 1
    all_ack_count = sum(map(len, final_acks.values()))
    if matched_acks != all_ack_count:
        issue('unmatched_native_final_acks', total=all_ack_count, matched=matched_acks)

    logical_ids = []
    closed_tickets = 0
    for seq, state in sorted(states.items()):
        if not state['valid'] or state['acked'] != state['owners']:
            issue('ticket_not_fully_closed', sequence=seq, owners=len(state['owners']), acked=len(state['acked']))
            continue
        closed_tickets += 1
        for owner in sorted(state['owners']):
            components = state['components'][owner]
            identifier = (seq, *owner, components)
            if {name for name, _ in components} == COMPONENTS:
                logical_ids.append(identifier)
            else:
                partial.append(identifier)
    return dict(logical_ids=logical_ids, count=len(logical_ids), partial_owner_ids=partial,
                partial_count=len(partial), tickets=len(tickets), closed_tickets=closed_tickets,
                frame_count=totals['frames'], owner_count=totals['owners'],
                native_final_acks=all_ack_count, matched_final_acks=matched_acks,
                supplemental_registration_events=supplemental, problems=problems,
                pass_=bool(logical_ids) and not problems)
