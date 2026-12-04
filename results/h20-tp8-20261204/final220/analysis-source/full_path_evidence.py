"""Read mandatory admission/bind and choice events from the verified Full archive."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
RECEIPT=HERE/'receipts/h20-20261204-final220-v01--full-final220-v01'
RUN=RECEIPT/'runs/h20-20261204-final220-v01/full-replay'


def main():
    verified=json.loads((RECEIPT/'verified.json').read_text());assert verified['payload_verified']
    path=RUN/'residency.jsonl';manifest=json.loads((RECEIPT/'manifest.json').read_text())
    expected=next(row for row in manifest['files'] if row['path']==str(path.relative_to(RECEIPT)))
    assert sha256(path.read_bytes()).hexdigest()==expected['sha256']
    counts=Counter();active=set();quotes=[];submits=[];executed=[];deferred=set();bound=[]
    for number,line in enumerate(path.open(),1):
        row=json.loads(line);event=row['event'];counts[event]+=1
        active.update(row.get('active_private_rids') or [])
        item=dict(line=number,record=row)
        if event=='history_plan_quote':quotes.append(item)
        if event=='history_plan_submit':submits.append(item)
        if event=='history_plan_executed':executed.append(item)
        if event=='missing_suffix_ceiling_deferred':deferred.add(row['rid'])
        if event in {'missing_suffix_admitted','missing_suffix_bound'}:bound.append(item)
    result=dict(original_archive_sha256=verified['sha256'],file=str(path),file_sha256=expected['sha256'],
        event_counts=dict(counts),mandatory_private_admit_or_bind_events=bound,
        nonempty_active_private_rids=sorted(active),
        cap_deferred_unique_requests=sorted(deferred),
        quotes=quotes,submits=submits,executed=executed,
        quoted_unique_requests=sorted({r['record']['rid'] for r in quotes}),
        quote_price_statuses=sorted({r['record'].get('price_status') for r in quotes}),
        submitted_actual_actions=sorted({r['record'].get('actual') for r in submits}),
        source_logging_contract=dict(
            admission='resident/missing_suffix/execution.py writes missing_suffix_admitted after actual admission',
            binding='The same module writes missing_suffix_bound with active_private_rids after actual bind',
            writer='resident/resident.py write() appends every called event; no replay verbosity filter'),
        observation='No actual private rolling admission/bind in this formal window' if not bound and not active else 'Private execution observed; inspect original events',
        causal_limit='Missing paired price and native choice are observed. This does not prove that supplying prices would select rolling or improve time.',
        no_new_experiment=True)
    out=HERE/'analysis-final220-v01/full-execution-path-evidence.json';out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in {'event_counts','quotes','submits','executed','mandatory_private_admit_or_bind_events','cap_deferred_unique_requests'}}))


if __name__=='__main__':main()
