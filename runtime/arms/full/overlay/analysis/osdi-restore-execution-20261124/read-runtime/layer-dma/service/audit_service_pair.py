"""Fail-closed comparison of controlled service arms with one live DMA toggle."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from statistics import median
import sys

from qualify_service import CAP, ENDPOINT, EXPERIMENT, FULL, HEAD, HOST, NATURAL, fixture
from layer_dma_plan import FRAME_BYTES, align, debit_bytes, payload_bytes
from missing_suffix.geometry import PAGE_SIDE_BYTES
sys.path.insert(0, str(EXPERIMENT.parent / 'osdi-agent-resident-service-20261123' / 'freeinference'))
from audit_service import indexes, verify_sse
from pair_qualification import p
from audit_weka import require, sse_stalls


LAYER_COUNT = 16
DIM = 256


def read(path):
    return json.loads(path.read_bytes())


def read_lines(path, names, rid=None):
    needles = [n.encode() for n in names]
    rid_bytes = rid.encode() if rid else None
    with path.open('rb') as stream:
        for line in stream:
            if not any(n in line for n in needles) or (rid_bytes and rid_bytes not in line):
                continue
            event = json.loads(line)
            if event['event'] in names and (rid is None or event.get('rid') == rid):
                yield event


def startup_receipt(run, physical, first_wire_wall):
    warm, = read_lines(run/'residency.jsonl',('missing_suffix_dma_startup_prewarmer',))
    pages = 2
    raw_bytes = 2*pages*FRAME_BYTES
    work_bytes = 2*pages*PAGE_SIDE_BYTES
    require((run/'dma-startup-complete').is_file() and warm['warm_source']=='fixed HICHQ4 dummy'
            and warm['wall_ns']<first_wire_wall and warm['elapsed_cuda_ms']>0 and warm['elapsed_host_ms']>0
            and warm['pages_per_bank']==pages and warm['copies']==LAYER_COUNT and warm['native_pages_added']==0
            and warm['host_src_bytes']==raw_bytes and warm['host_pointer_bytes']==4*pages*8
            and warm['returned_host_bytes']==warm['host_loan_bytes']==align(raw_bytes+4*pages*8)
            and warm['gg_work_bytes']==work_bytes and warm['gg_staging_bytes']==debit_bytes(pages)
            and warm['returned_gg_bytes']==work_bytes+debit_bytes(pages)
            and warm['payload_bytes']==LAYER_COUNT*payload_bytes(pages),
            'startup did not execute/return the fixed same-budget prewarm')
    with (run/'device-memory.csv').open() as fd:
        samples = [(round(datetime.strptime(t,'%Y/%m/%d %H:%M:%S.%f').timestamp()*1e9),int(used)*2**20)
                   for t,used,_ in csv.reader(fd)]
    before = warm['physical_before']
    fenced = (warm['physical_live'],warm['physical_after'])
    in_window = [v for t,v in samples if warm['started_wall_ns']<=t<=warm['wall_ns']]
    live_peak = max([before['device_used'], *[r['device_used'] for r in fenced], *in_window])
    charged_extra = max(live_peak-before['device_used'],*(r['reserved']-before['reserved'] for r in fenced))
    require(physical['charged_graph_growth']+charged_extra<=physical['graph_limit_bytes'],
            'additional prewarm allocations exceeded the 64 MiB shared headroom')
    launch_file = run.with_name(run.name+'-launch.json')
    ready_wall = (run/'ready.json').stat().st_mtime_ns
    launch_wall = launch_file.stat().st_mtime_ns
    require(launch_wall<=warm['started_wall_ns']<=warm['wall_ns']<=ready_wall,
            'startup prewarm was outside the authoritative launch/readiness window')
    return warm | dict(window_sample_count=len(in_window), observed_peak_hbm_bytes=live_peak,
                       observed_additional_hbm_bytes=charged_extra,
                       launch_to_ready_ms=(ready_wall-launch_wall)/1e6)


def audit(run, rows, mode):
    require((run/'arm-drained').is_file(), 'arm did not drain')
    profile = read(run/'resident-profile.json')
    budget = profile['gpu_scratch_and_decode_graph_cap']
    physical = read(run/'graph-physical-budget.json')
    info = read(run/'server-info.json')
    ready = read(run/'ready.json')
    pid = ready['wave']['pid']
    require(info['max_total_tokens'] == CAP and info['page_size'] == DIM
            and info['prefill_attention_backend'] == 'fa3' and info['attention_backend'] == 'triton'
            and not info['disable_overlap_schedule'] and ready['admission']['gpu_timing'] == '1'
            and profile['layer_dma']['mode'] == mode and profile['layer_dma']['source_audit']
            and profile['layer_dma']['native_pages_added'] == profile['charged_full_pages'] == 0
            and budget['gg_bytes'] == physical['allocated_gg_bytes'] == 448*2**20
            and budget['graph_growth_limit'] == physical['graph_limit_bytes'] == 64*2**20
            and physical['charged_graph_growth'] <= physical['graph_limit_bytes'],
            'physical runtime, graph or budget drift')
    receipt = read(run/'dma-fixture-client.json')
    require(receipt['inputs'] == {k: {f: v for f, v in r.items() if f != 'payload'} for k, r in rows.items()},
            'frozen request receipt mismatch')
    metrics = {}
    trace = p.Trace(run)
    step, kernels, _, _, _, _ = indexes(trace,pid)
    target_id = rows['target']['rid']
    offer = read(run/'target.json')['wire_monotonic_ns']
    for key,row in rows.items():
        rid = row['rid']
        result = read(run/(key+'.json'))
        digest = verify_sse(run/(key+'.sse'),row,result)
        requests = step[rid]
        events = sorted(kernels[rid],key=lambda e:e['launch_ns'])
        require(events and len(events)==len(requests) and result['meta']['num_retractions']==0,
                'missing positive GPU prefill or nonmatched retry '+key)
        for event,(batch,request) in zip(events,requests,strict=True):
            require(event['end_ns']>event['start_ns'] and event['rids']==[r['rid'] for r in batch['requests']]
                    and request['extend_tokens']>0 and event['extend_tokens']==sum(r['extend_tokens'] for r in batch['requests']),
                    'prefill timing not bound to real request '+key)
        p95, max_gap, _ = sse_stalls(result,offer)
        metrics[key]=dict(first_step=requests[0][1], positive_cuda_prefill_steps=len(events),
            inclusive_cuda_prefill_ms=sum(e['end_ns']-e['start_ns'] for e in events)/1e6,
            ttft_s=(result['first_token_monotonic_ns']-result['wire_monotonic_ns'])/1e9,
            jct_s=(result['end_monotonic_ns']-result['wire_monotonic_ns'])/1e9,
            p95_sse_gap_ms=p95*1e3 if p95 is not None else None,
            max_sse_gap_ms=max_gap*1e3 if max_gap is not None else None,
            sse=result['token_progress'], output=result['output_ids'], text_sha256=digest)
    target=metrics['target']
    require(target['first_step']['extend_start'] == ENDPOINT and target['first_step']['extend_tokens'] == 1600,
            'target did not start from the exact 133632-token endpoint')

    gap = read(run/'dma-gap-evicted.json')
    site = run/'residency.jsonl'
    kinds = ('missing_suffix_authenticated','missing_suffix_admitted','missing_suffix_slab_released',
             'missing_suffix_dma_sealed_headers', 'missing_suffix_dma_leased', 'missing_suffix_dma_released',
             'missing_suffix_frontier_committed', 'missing_suffix_promoted',
             'missing_suffix_dma_mapped_fallback', 'missing_suffix_decode_graph_replay')
    events=list(read_lines(site,kinds,target_id))
    event=lambda name: [r for r in events if r['event']==name]
    auth, = event('missing_suffix_authenticated')
    header, = event('missing_suffix_dma_sealed_headers')
    admitted, = event('missing_suffix_admitted')
    terminal, = event('missing_suffix_slab_released')
    require(auth['head_tokens']==HEAD and auth['missing_tokens']==HOST and auth['no_extra_full_slots']
            and auth['device_node']==gap['head_node'] and len(gap['edges'])>0 and gap['freed_tokens']==HOST
            and str(auth['anchor_hash'])==gap['edges'][0]['hash']
            and admitted['native_rejected'] and admitted['real_lock']
            and admitted['initial_tokens']-admitted['charged_tokens']==HOST
            and header['logical_pages']==HOST//DIM and terminal['slab']['poisoned'] is False
            and terminal['slab']['quarantined_leases']==0 and auth['slab_lease_id']==terminal['lease_id']
            and not event('missing_suffix_frontier_committed') and not event('missing_suffix_promoted')
            and not event('missing_suffix_dma_mapped_fallback'), 'changed source, fallback, lease or native admission')
    if header.get('digest_scope') == 'hichq4-kv-symbols-and-scales':
        require(header['source_digest_bytes']==LAYER_COUNT*payload_bytes(HOST//DIM)
                and header['source_digest_host_ms']>0,'incomplete effective encoded K/V digest')
    warm = None
    if profile.get('startup_dma_prewarm'):
        require(header.get('digest_on_prepare_worker') is True, 'live source audit ran off the qualified prepare path')
        warm = startup_receipt(run, physical, read(run/'middle.json')['wire_wall_ns'])
    representation = trace.events('host-compression.jsonl', ('rev15_restore_representation',), pid)
    proof, = [r for r in representation['rev15_restore_representation']
              if r.get('rid')==target_id and r.get('anchor')==auth['anchor'] and r['attempt_id']==auth['attempt_id']]
    require(proof['crc_verified_frames']==2*(HOST//DIM)+1,'full sealed source not authenticated')
    replay = event('missing_suffix_decode_graph_replay')
    require(replay and len(replay)>=5 and all(x['batch_size']==3 and x['graph_batch_size']==4
              and x['layer_calls']==LAYER_COUNT and x['missing_tokens']==HOST for x in replay),
            'expected real three-row graph and full missing span')
    cuda = [r for r in read_lines(run/'host-compression.jsonl',('hq_cuda_interval',))
            if r['operation']=='decode_layer_dma' and target_id in r['rids']]
    rids={rows[key]['rid'] for key in FULL}
    require(len(cuda)>=100 and all(set(r['rids'])==rids and r['ran_graph'] and r['end_ns']>r['start_ns'] for r in cuda),
            'expected whole target decode with both true peers and GPU timing')
    started, finished = event('missing_suffix_dma_leased'),event('missing_suffix_dma_released')
    first_layer = None
    if mode=='mapped':
        require(not started and not finished,'control moved data on the private DMA route')
    else:
        a, = started
        b, = finished
        require(a['lease_id']==b['lease_id'] and a['primary_lease_id']==terminal['lease_id']
                and a['staging_bytes']==debit_bytes(HOST//DIM)
                and a['ordinary_frame_bytes']==auth['gg_frame_bound_bytes']
                and max(0,a['slab']['largest_free_block'])>=a['ordinary_frame_bytes']
                and a['native_pages_added']==0 and b['steps']==len(cuda)
                and b['layers']==LAYER_COUNT*b['steps'] and b['last_copy_seen']
                and b['payload_bytes']==b['layers']*payload_bytes(HOST//DIM),
                'wrong private double-buffer reservation, consumption or completion')
        if warm is not None:
            first_layer, = read_lines(site,('missing_suffix_dma_first_layer_timing',),target_id)
            require(all(first_layer['cpu_ms'][k]>0 for k in ('allocate_ms','range_copy_submit_ms','inverse_submit_ms'))
                    and first_layer['cuda_ms']['range_copy']>0 and first_layer['cuda_ms']['inverse']>0
                    and first_layer['cuda_ms']['wait']>=0, 'missing first actual DMA submit/use boundaries')

    offers = list(read_lines(run/'client-timeline.jsonl',('dma_peers_before_target',)))
    both, = offers
    require(both['inflight']['peer']>=8 and both['inflight']['short_peer']>=1
            and all(metrics[k]['sse'][0][1]<=offer<metrics[k]['sse'][-1][1] for k in ('peer','short_peer')),
            'both real SSE streams absent at target wire')
    _, peer8, _ = next(x for x in metrics['peer']['sse'] if x[0]>=8)
    last_token = max(metrics[k]['sse'][-1][1] for k in FULL)
    durations = [(r['end_ns']-r['start_ns'])/1e6 for r in cuda]
    return dict(profile=profile, physical=physical, metrics=metrics, source_sha256=header['sha256'],
                source_digest_scope=header.get('digest_scope','legacy-padded-header-4k'),
                source_digest_host_ms=header.get('source_digest_host_ms'),
                anchor=auth['anchor_hash'], common_primary_bytes=auth['slab_lease_bytes'],
                decode_steps=len(cuda), decode_cuda_median_ms=median(durations),
                decode_first_cuda_ms=durations[0], decode_steady_cuda_median_ms=median(durations[1:]),
                b3_steps=cuda, private_allocation=started, private_release=finished,
                startup_prewarm=warm, first_live_dma_layer_timing=first_layer,
                headers_to_authenticated_ms=(auth['wall_ns']-header['wall_ns'])/1e6,
                peer8_to_all_last_s=(last_token-peer8)/1e9,
                target_wire_to_all_last_s=(last_token-offer)/1e9)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    if len(sys.argv) > 1 and sys.argv[1] == '--mapped-only':
        parser.add_argument('mapped', type=Path)
        args=parser.parse_args(sys.argv[2:])
        audit(args.mapped,fixture(),'mapped')
        print('LAYER_DMA_SERVICE_MAPPED_ARM_PASS')
        return
    for field in ('mapped','dma','out'):
        parser.add_argument(field,type=Path)
    parser.add_argument('--diagnose-source', action='store_true',
                        help='write a diagnostic receipt when the exact encoded source is unresolved')
    args=parser.parse_args()
    rows=fixture()
    control=audit(args.mapped,rows,'mapped')
    candidate=audit(args.dma,rows,'dma')
    for key in rows:
        require(control['metrics'][key]['output']==candidate['metrics'][key]['output'],
                'ordered output drift '+key)
    for field in ('anchor','common_primary_bytes','source_digest_scope'):
        require(control[field]==candidate[field], 'unmatched logical endpoint, budget or digest scope: '+field)
    effective_match = (control['source_digest_scope']=='hichq4-kv-symbols-and-scales'
                       and control['source_sha256']==candidate['source_sha256'])
    fingerprints = lambda arm: {k: v['overlay_sha256'] for k, v in arm['profile']['source_sha256'].items()}
    require(fingerprints(control)==fingerprints(candidate)
            and control['physical']['charged_graph_growth']==candidate['physical']['charged_graph_growth'],
            'different worker source or actual captured graph budget')
    require(bool(control['startup_prewarm'])==bool(candidate['startup_prewarm']), 'startup prewarm treatment drift')
    startup = None
    if control['startup_prewarm'] is not None:
        excess_ms = candidate['decode_first_cuda_ms'] - candidate['decode_steady_cuda_median_ms']
        versus_mapped_ms = candidate['decode_first_cuda_ms'] - control['decode_first_cuda_ms']
        startup = dict(first_minus_steady_ms=excess_ms, first_dma_minus_mapped_ms=versus_mapped_ms,
                       prespecified_ms=50, long_first_step_removed=max(excess_ms,versus_mapped_ms)<=50)
    with args.out.open('x') as fd:
        status = 'LAYER_DMA_SERVICE_PAIR_PASS' if effective_match else 'LAYER_DMA_SERVICE_PAIR_SOURCE_UNRESOLVED'
        json.dump(dict(status=status, exact_encoded_kv_match=effective_match,
                       startup=startup,mapped=control,dma=candidate),fd,indent=2)
        fd.write('\n')
    print(status)
    if not effective_match and not args.diagnose_source:
        raise SystemExit(1)


if __name__=='__main__':
    main()

