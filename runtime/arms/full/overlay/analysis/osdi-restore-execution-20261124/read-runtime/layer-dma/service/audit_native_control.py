"""Bind the full native admission wait and restore to the same three service requests."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from audit_service_pair import indexes, p, read, read_lines, require, sse_stalls, verify_sse
from qualify_service import CAP, ENDPOINT, FULL, HEAD, HOST, NATIVE_DISABLED_RID, fixture


def audit(native, mapped, pair):
    rows = fixture()
    require((native/'arm-drained').is_file(), 'native worker did not drain')
    profile = read(native/'resident-profile.json')
    info = read(native/'server-info.json')
    budget = read(native/'graph-physical-budget.json')
    ready = read(native/'ready.json')
    require(profile['fixture_missing_suffix_eligible_rid']==NATIVE_DISABLED_RID
            and profile['layer_dma']['mode']=='mapped' and profile['charged_full_pages']==0
            and info['max_total_tokens']==CAP and info['page_size']==256
            and info['prefill_attention_backend']=='fa3' and info['attention_backend']=='triton'
            and not info['disable_overlap_schedule'] and ready['admission']['gpu_timing']=='1',
            'native control environment drift')
    require(pair['status'] in ('LAYER_DMA_SERVICE_PAIR_PASS','LAYER_DMA_SERVICE_PAIR_SOURCE_UNRESOLVED')
            and budget['allocated_gg_bytes']==pair['mapped']['physical']['allocated_gg_bytes']==448*2**20
            and budget['graph_limit_bytes']==pair['mapped']['physical']['graph_limit_bytes']==64*2**20
            and budget['charged_graph_growth']==pair['mapped']['physical']['charged_graph_growth']
            and {k:v['overlay_sha256'] for k,v in profile['source_sha256'].items()}==
                {k:v['overlay_sha256'] for k,v in pair['mapped']['profile']['source_sha256'].items()},
            'native control physical graph or worker source drift')
    require(read(native/'dma-gap-evicted.json')==read(mapped/'dma-gap-evicted.json')
            and read(native/'dma-fixture-client.json')==read(mapped/'dma-fixture-client.json'),
            'different eviction or request fixture')
    trace = p.Trace(native)
    pid = ready['wave']['pid']
    prefill, gpu, matches, _, host, _ = indexes(trace,pid)
    target = read(native/'target.json')
    offer = target['wire_monotonic_ns']
    rid = rows['target']['rid']
    metrics, output_equal = {}, {}
    for key,row in rows.items():
        result = read(native/(key+'.json'))
        verify_sse(native/(key+'.sse'),row,result)
        req = row['rid']
        work = sorted(gpu[req],key=lambda x:x['launch_ns'])
        steps = prefill[req]
        require(work and len(work)==len(steps),'missing positive native prefill '+key)
        for event,(batch,step) in zip(work,steps,strict=True):
            require(result['wire_monotonic_ns']<=event['launch_ns']<result['end_monotonic_ns']
                    and event['end_ns']>event['start_ns'] and step['extend_tokens']>0
                    and event['rids']==[r['rid'] for r in batch['requests']]
                    and event['extend_tokens']==sum(r['extend_tokens'] for r in batch['requests']),
                    'unbound native prefill timing '+key)
        p95,max_gap,_ = sse_stalls(result,offer)
        metrics[key] = dict(
            first_step=steps[0][1], prefill_launch_ns=work[0]['launch_ns'],
            inclusive_cuda_prefill_ms=sum(e['end_ns']-e['start_ns'] for e in work)/1e6,
            positive_cuda_prefill_steps=len(work), retractions=result['meta']['num_retractions'],
            ttft_s=(result['first_token_monotonic_ns']-result['wire_monotonic_ns'])/1e9,
            jct_s=(result['end_monotonic_ns']-result['wire_monotonic_ns'])/1e9,
            p95_sse_gap_ms=p95*1e3, max_sse_gap_ms=max_gap*1e3, sse=result['token_progress'],
            output_sha256=result['output_sha256'])
        expected = pair['mapped']['metrics'][key]['output']
        output_equal[key] = result['output_ids']==expected

    step = metrics['target']['first_step']
    launch = metrics['target']['prefill_launch_ns']
    gates = [r for r in host['osdi_weka_native_admission'] if r.get('rid')==rid
             and r['attempt_id']==step['attempt_id'] and offer<=r['monotonic_ns']<=launch]
    capacities = [r for r in gates if r['decision']=='NO_TOKEN' and not r['committed']
                  and r['matched_device_tokens']==HEAD and r['host_hit_tokens']==HOST
                  and not r['host_loaded_tokens'] and r['running_batch_size']==2]
    require(capacities,'missing native FULL refusal with the original gap and both peers')
    refusal = min(capacities,key=lambda r:r['monotonic_ns'])
    later = [r for r in gates if r['committed'] and r['monotonic_ns']>refusal['monotonic_ns']
             and r['host_loaded_tokens']==HOST]
    require(later,'native gate did not later commit the whole restored suffix')
    require(step['extend_start']==ENDPOINT and step['extend_tokens']==1600
            and (step['cached_device'],step['cached_host'],step['cached_storage'])==(HEAD,HOST,0),
            'target did not consume the same endpoint as an ordinary native FULL restore')
    anchor = read(native/'dma-gap-evicted.json')['edges'][0]['node']
    endpoint = sha256(pair['mapped']['anchor'].encode()).hexdigest()
    require(any(r['best_match']['node']==anchor and r['best_match']['backuped']
                and r['device_tokens']==HEAD and r['host_hit_length']==HOST
                and len(p.nodepath(r['best_match']))==ENDPOINT//256
                and p.nodepath(r['best_match'])[-1]==endpoint
                for r in matches[rid] if offer <= r['monotonic_ns'] <= refusal['monotonic_ns']),
            'no signed native Host endpoint at the original refusal')
    crc = trace.events('host-compression.jsonl',('rev15_restore_representation',),pid)['rev15_restore_representation']
    def same_source(e):
        return e.get('rid')==rid and e['anchor']==anchor and e['attempt_id']==step['attempt_id']

    loads = [r for r in host['rev15_native_host_load'] if r.get('rid')==rid and r['node']==anchor and r['accepted']]
    require(len(loads)==1 and any(same_source(r) and r['crc_verified_frames']==2*(HOST//256)+1 for r in crc)
            and any(same_source(r) for r in host['rev15_restore_h2d_complete'])
            and any(same_source(r) and {c['component'] for c in r['components']}=={'k','v','temporal','conv'}
                    for r in host['hq_restore_component_identity']),
            'native restore lacks whole-range CRC, components or H2D completion')
    private = ('missing_suffix_admitted','missing_suffix_authenticated','missing_suffix_dma_leased')
    require(not list(read_lines(native/'residency.jsonl',private,rid)), 'private path took the native control')
    cuda = [r for r in read_lines(native/'host-compression.jsonl',('hq_cuda_interval',))
            if r['operation']=='decode_layer_dma' and rid in r['rids']]
    require(cuda and all(r['ran_graph'] and r['end_ns']>r['start_ns'] for r in cuda),
            'missing true target native graph CUDA steps')
    peers = {k:metrics[k]['sse'] for k in ('peer','short_peer')}
    require(all(flow[0][1]<=offer<flow[-1][1] for flow in peers.values()), 'native target offered without both SSE peers')
    require(all(flow[0][1]<=refusal['monotonic_ns']<flow[-1][1] for flow in peers.values()),
            'both peers must remain in flight at the identified native refusal')
    peer8 = next(ts for count,ts,_ in peers['peer'] if count>=8)
    terminal = max(metrics[k]['sse'][-1][1] for k in FULL)
    comparable = all(output_equal.values()) and not any(x['retractions'] for x in metrics.values())
    return dict(status='WHOLE_NATIVE_MATCHED_SERVICE_PASS' if comparable else 'WHOLE_NATIVE_OUTPUT_OR_RETRACTION_DRIFT',
                native_run=str(native), mapped_run=str(mapped), physical=budget, metrics=metrics,
                comparison_scope='same fixture, capacity, source endpoint and outputs; native scheduler wait changes live batch',
                identical_ordered_outputs=output_equal, endpoint_digest=endpoint, native_load=loads[0],
                first_refusal=refusal, first_admission=min(later,key=lambda r:r['monotonic_ns']),
                refusal_to_gpu_launch_s=(launch-refusal['monotonic_ns'])/1e9,
                peer8_to_all_last_s=(terminal-peer8)/1e9, target_wire_to_all_last_s=(terminal-offer)/1e9,
                target_decode_cuda_steps=len(cuda), target_decode_batch_size_counts=Counter(len(r['rids']) for r in cuda),
                target_decode_median_ms=median((r['end_ns']-r['start_ns'])/1e6 for r in cuda))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('native','mapped','pair','out'):
        parser.add_argument(name,type=Path)
    opts = parser.parse_args()
    result = audit(opts.native,opts.mapped,read(opts.pair))
    with opts.out.open('x') as stream:
        json.dump(result,stream,indent=2)
        stream.write('\n')
    print(result['status'])
