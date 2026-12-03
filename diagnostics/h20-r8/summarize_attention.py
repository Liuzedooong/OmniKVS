"""Read-only diagnostic summary. Never qualifies formal experiments."""
from pathlib import Path
from collections import defaultdict,Counter
import json,hashlib

def summarize(lane):
 lane=Path(lane);ready={json.loads((lane/f'rank-{i}-ready.json').read_text())['pid']:i for i in range(8)}
 events=defaultdict(list);h=hashlib.sha256()
 with (lane/'residency.jsonl').open('rb') as f:
  for line in f:
   h.update(line)
   if b'"tp8_attention_diagnostic"' not in line:continue
   row=json.loads(line);assert row['pid'] in ready and row['tp_rank']==ready[row['pid']]
   events[row['tp_rank']].append(row)
 results={};layers=set(range(3,48,4))
 for rank in range(8):
  rows=events[rank];frames=defaultdict(list)
  for r in rows:frames[(r['forward_iter'],tuple(r['output_indices']))].append(r)
  bad=[r for r in rows if not r['passed']]
  results[str(rank)]={'observations':len(rows),'frames':len(frames),'layers':sorted({r['layer'] for r in rows}),
   'complete_12_layers_per_observed_frame':bool(frames) and all(len(rs)==12 and {r['layer'] for r in rs}==layers for rs in frames.values()),
   'output_indices':sorted({i for r in rows for i in r['output_indices']}),'differing_observations':len(bad),
   'first_difference':min(bad,key=lambda r:(min(r['output_indices']),r['layer'])) if bad else None,
   'split_difference_observations':sum(r['actual_splits']!=r['stock_splits'] for r in rows),
   'total_bf16_mismatches':sum(sum(r['mismatched_bf16_words']) for r in rows),'max_abs':max([x for r in rows for x in r['max_abs']] or [None]),
   'graph_buckets':sorted({r['graph_batch_size'] for r in rows}),'stock_buckets':sorted({r['stock_batch_size'] for r in rows})}
 out=json.loads((lane/'outputs.json').read_text());contract=json.loads((lane/'requests.json').read_text())
 return {'scope':'same Q/native K/V attention only; not full-model equivalence or formal qualification','formal_ready':False,
 'residency_sha256':h.hexdigest(),'ranks':results,'all_ranks_complete_observed_frames':all(x['complete_12_layers_per_observed_frame'] for x in results.values()),
 'all_observed_attention_equal':bool(events) and all(x['observations'] and x['differing_observations']==0 for x in results.values()),
 'completed_requests':len(out),'contract_requests':len(contract),'output_lengths':{k:len(v['tokens']) for k,v in out.items()},
 'all_request_lengths_preserved':set(out)==set(contract) and all(len(out[k]['tokens'])==contract[k]['max_new_tokens'] for k in out),
 'physical_drain_exists':(lane/'physical-drain.json').exists(),'private_check':json.loads((lane/'private-branch-check.json').read_text()) if (lane/'private-branch-check.json').exists() else None}

if __name__=='__main__':
 import sys
 print(json.dumps(summarize(sys.argv[1]),indent=2))
