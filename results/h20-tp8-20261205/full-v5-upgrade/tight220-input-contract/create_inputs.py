"""Freeze the new authorized schedule; never overwrite the old workload."""
from array import array
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT/'inputs-v10-tight220-20261205'
OLD_SHA = '06426b8374ba3b539aacfb866170ee37f9b1277434e6ee1caf1e3246a9fd2076'


def freeze(p, data):
    if p.exists():
        assert p.read_bytes() == data, 'Immutable input already differs: '+str(p)
    else:
        p.write_bytes(data)


def token_hash(tokens):
    assert sys.byteorder == 'little' and array('i').itemsize == 4
    return sha256(array('i', tokens).tobytes()).hexdigest()


def dag_times(rows, ttft, seconds_per_token):
    times = {}
    for row in rows:
        due = max([row['arrival_s']] + [times[e['id']][e['at']]+e['delay_s'] for e in row['after']])
        first = due+ttft
        times[row['id']] = dict(start=due, first=first,
                               end=first+max(0,row['max_new_tokens']-1)*seconds_per_token)
    return max(x['end'] for x in times.values())


def main():
    parent = ROOT/'inputs-v04/capacity220-scale055-candidate.json'
    raw = parent.read_bytes(); assert sha256(raw).hexdigest() == OLD_SHA
    old = json.loads(raw); assert len(old) == 220
    rows = []; identities = []; seen = set()
    for row in old:
        new = dict(row)
        new['arrival_s'] = round(row['arrival_s']/.55*.15,9)
        new['after'] = [dict(e,delay_s=round(min(15.,e['delay_s']*.15),9)) for e in row['after']]
        assert all(e['id'] in seen for e in new['after'])
        assert all({k:v for k,v in a.items() if k!='delay_s'} == {k:v for k,v in b.items() if k!='delay_s'}
                   for a,b in zip(row['after'],new['after']))
        assert {k:v for k,v in row.items() if k not in {'arrival_s','after'}} == {
            k:v for k,v in new.items() if k not in {'arrival_s','after'}}
        identities.append(dict(id=row['id'],input_tokens=len(row['input_ids']),
            input_i32le_sha256=token_hash(row['input_ids']),max_new_tokens=row['max_new_tokens'],
            dependency_id_and_trigger=[dict(id=e['id'],at=e['at']) for e in row['after']]))
        seen.add(row['id']); rows.append(new)
    assert len({r['id'] for r in rows}) == 220
    assert sum(r['max_new_tokens'] for r in rows) == 120009
    profile = json.loads((ROOT/'source-h20-v09-full-v4/config/h20.json').read_text())
    original_profile = dict(profile); profile['ssd_gib'] = 56
    assert {k:v for k,v in profile.items() if k!='ssd_gib'} == {k:v for k,v in original_profile.items() if k!='ssd_gib'}
    assert profile['native_slots'] == 393216 and profile['recurrent_slots'] == 197 and profile['host_cap_mib_per_rank'] == 10240
    capacity = dict(schema='tight220_uniform_capacity_v1',apply_to_arms=['raw','strong-gg','full','naive'],
        ssd_cap_gib=56,ssd_high_gib=48,ssd_low_gib=38,
        ssd_backend_high_percent=100*48/56,ssd_backend_low_percent=100*38/56,
        host_total_mib_per_rank=10240,native_slots_per_rank=393216,mamba_slots_per_rank=197,
        source_policy='external uniform launch input; no baseline algorithm or worker source change')
    OUT.mkdir(exist_ok=True)
    encode = lambda x:(json.dumps(x,sort_keys=True,separators=(',',':'))+'\n').encode()
    wire = encode(rows); wire_path = OUT/'tight220-scale015-delay015-cap15.json'
    freeze(wire_path,wire);freeze(OUT/'profile.json',encode(profile));freeze(OUT/'capacity.json',encode(capacity))
    receipt = dict(schema='tight220_freeze_receipt_v1',epoch=time.time(),old_workload=str(parent),old_wire_sha256=OLD_SHA,
        workload=str(wire_path),wire_sha256=sha256(wire).hexdigest(),wire_bytes=len(wire),
        arrival_scale_absolute=.15,old_arrival_scale=.55,dependency_delay_multiplier=.15,dependency_delay_cap_s=15,
        requests=220,total_output_tokens=120009,total_input_tokens=sum(len(r['input_ids']) for r in rows),
        last_planned_arrival_s=max(r['arrival_s'] for r in rows),
        dependency_edges=sum(len(r['after']) for r in rows),
        dependency_trigger_counts=dict(Counter(e['at'] for r in rows for e in r['after'])),
        all_payloads_and_edge_triggers_unchanged=True,request_identities=identities,
        profile=str(OUT/'profile.json'),profile_sha256=sha256((OUT/'profile.json').read_bytes()).hexdigest(),
        uniform_capacity=str(OUT/'capacity.json'),capacity_sha256=sha256((OUT/'capacity.json').read_bytes()).hexdigest(),
        zero_service_DAG_lower_bound_s=dag_times(rows,0.,0.),
        conditional_no_queue_model=dict(TTFT_s=.2,decode_seconds_per_token=.01,makespan_s=dag_times(rows,.2,.01)),
        limits=['The10ms/token estimate is a conditional model, not a physical hardware lower bound.',
                'Two original start-trigger edges are preserved; they are not silently converted to end dependencies.',
                'Original deterministic performance token workload retained; no new language-quality claim.',
                'Old220/0.55 input and all old measured results remain unchanged.'])
    if (OUT/'FREEZE_RECEIPT.json').exists():
        prior=json.loads((OUT/'FREEZE_RECEIPT.json').read_text());assert prior['wire_sha256']==receipt['wire_sha256']
    else:(OUT/'FREEZE_RECEIPT.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    assert sha256(parent.read_bytes()).hexdigest()==OLD_SHA
    print(json.dumps({k:receipt[k] for k in ['wire_sha256','wire_bytes','requests','total_output_tokens','dependency_edges',
        'dependency_trigger_counts','zero_service_DAG_lower_bound_s','conditional_no_queue_model']},ensure_ascii=False))


if __name__=='__main__':main()
