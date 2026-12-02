"""Run the held-out screen on the July 8 selection shard at the same source route."""
import argparse
from datetime import date, datetime, time, timezone
import json
from pathlib import Path

import audit_heldout_day as audit
from freeze_natural import PIN, SOURCE, file_sha, require, write_json

DAY = '2026-07-08'


def main(shard, preregistration, frozen_contract, receipt):
    audit.DAY = DAY
    audit.FIRST_MS = int(datetime.combine(date.fromisoformat(DAY), time.min, timezone.utc).timestamp()) * 1000
    audit.NEXT_MS = audit.FIRST_MS + 86_400_000
    audit.SHA = PIN
    audit.URI = SOURCE
    data = audit.screen(shard, preregistration)
    contract = json.loads(frozen_contract.read_bytes())
    require(contract['source_sha256'] == PIN, 'wrong reference contract source')
    windows = {w['id']: w for w in contract['union']['windows']}
    def key(row):
        return f"{row['session']}-{row['step']}"
    source_windows = {key(row['target']): row for row in data['fixed_arena_windows']}
    require(windows.keys() == source_windows.keys(), 'same-route windows differ from the frozen selection')
    for window, row in source_windows.items():
        expected = windows[window]
        require({key(p) for p in row['peers']} == set(expected['peers']) and
                (row['native_full_output_equiv'], row['compact_fixed_arena_equiv']) ==
                (expected['native_full_output_equiv'], expected['compact_fixed_arena_equiv']),
                f'reference window peer or geometry drift: {window}')
    data.update(schema='freeinference_reference_route_source_opportunity_v1',
                scope='prior positive selection shard, same published route as the holdout',
                reference_audit_sha256=file_sha(Path(__file__)),
                frozen_contract_sha256=file_sha(frozen_contract))
    write_json(receipt, data)
    print(json.dumps(data['counts']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('shard', 'preregistration', 'frozen_contract', 'receipt'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    main(args.shard, args.preregistration, args.frozen_contract, args.receipt)
