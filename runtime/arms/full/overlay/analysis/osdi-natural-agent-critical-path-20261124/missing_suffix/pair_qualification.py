"""Pair the drained short partial/native correctness qualification and memory receipts."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from qualify import fixture, TARGET, CAP
from missing_suffix.overlay import ROOT

sys.path.insert(0, str(ROOT/'analysis'/'osdi-agent-resident-service-20261123'/'freeinference'))
from audit_service import indexes, verify_sse
from audit_weka import p, require, sse_stalls

TARGET_SECTION = 'target'


def target_anchor(trace, pid, rows, attempt_id, target_wire_ns):
    """Join the actual published radix endpoint and real target CRC to the same node."""
    prep = trace.events('residency.jsonl', ('mirror_qualify_evict',), None)
    forced, = [e for e in prep['mirror_qualify_evict'] if e['phase']=='initial']
    node = forced['node']
    h = trace.events('host-compression.jsonl', ('osdi_finish_checkpoint_backup',
                     'rev15_restore_representation','rev15_native_host_load','rev15_restore_h2d_complete'), pid)
    donor, = [e for e in h['osdi_finish_checkpoint_backup'] if e.get('rid')==rows['donor']['rid']
              and e['node']==node and e['protected_tokens']==8192]
    victims = trace.events('rev17-telemetry.jsonl', ('rev17_device_victim',), pid)
    victim, = [e for e in victims['rev17_device_victim'] if e['before']['node']==node
               and e['before']['backuped'] and not e['before']['full_device_evicted']
               and e['after']['node']==node and e['after']['full_device_evicted']]
    chain = p.nodepath(victim['before'])
    require(len(chain)==32 and chain==p.nodepath(victim['after']) and forced['after']-forced['before']==4096
            and victim['time_unix_ns'] <= forced['wall_ns'] < target_wire_ns, 'invalid radix eviction identity')
    publications = trace.events('placement-policy.jsonl', ('osdi_placement_native_host_published',), pid)
    ack, = [e for e in publications['osdi_placement_native_host_published']
            if e['monotonic_ns'] < victim['monotonic_ns'] and any(
                x['node']==node and x['endpoint_page_digest']==chain[-1] and x['full_host_indices']==4096
                and x['mamba_host_indices']==1 and x['backuped_identity_registered']
                for x in e['after']['nodes'])]
    eligible = lambda e: e.get('rid')==TARGET and e.get('anchor')==node and e.get('attempt_id')==attempt_id
    crc, = [e for e in h['rev15_restore_representation'] if eligible(e) and e['crc_verified_frames']==33]
    require(round(crc['time_unix']*1e9) > target_wire_ns, 'pre-target CRC receipt')
    done, = [e for e in h['rev15_restore_h2d_complete'] if eligible(e)
             and e['time_unix'] >= crc['time_unix']]
    native_load = [e for e in h['rev15_native_host_load'] if e.get('rid')==TARGET and e['node']==node and e['accepted']]
    return dict(node=node, ordered_page_digests=chain, donor_publication=donor,
                actual_host_ack=ack, device_victim=victim, fixture_evict=forced, authenticated_target=crc,
                authenticated_target_release=done, native_load=native_load)


def audit(run, mode, rows):
    require((run/'arm-drained').is_file(), 'qualification not drained ' + str(run))
    trace = p.Trace(run)
    profile, info, ready, variant = (
        trace.doc(name + '.json') for name in ('resident-profile', 'server-info', 'ready', 'variant'))
    require(profile['qualification'] and profile['native_cap_tokens'] == info['max_total_tokens'] == CAP
            and profile['charged_full_pages'] == 0 and not info['disable_overlap_schedule']
            and info['page_size'] == 256 and info['prefill_attention_backend'] == 'fa3'
            and info['attention_backend'] == 'triton' and ready['budget']['budget_pass']
            and ready['admission']['gpu_timing'] == '1', 'common launch geometry drift')
    proof = trace.doc('missing-suffix-proof.json')
    require(proof['status'] == ('MISSING_SUFFIX_QUALIFICATION_PASS' if mode == 'partial' else
                                'MISSING_SUFFIX_NATIVE_CONTROL_PASS')
            and proof['fixture'] == {k: v['payload_sha256'] for k,v in rows.items()}, 'wrong frozen fixture')
    pid = ready['wave']['pid']
    steps, kernels, matches, decode, _, _ = indexes(trace, pid)
    receipt = {}
    for key, row in rows.items():
        client = trace.doc(key+'.json')
        rid = row['rid']
        text = verify_sse(run/(key+'.sse'), row, client)
        n = sorted(kernels[rid], key=lambda e:e['launch_ns'])
        s = steps[rid]
        require(n and len(n)==len(s) and decode[rid] and client['meta']['num_retractions']==0,
                'missing true GPU work or nonequivalent retry ' + key)
        for gpu,(batch,request) in zip(n,s,strict=True):
            require(gpu['end_ns'] > gpu['start_ns'] and gpu['rids'] == [q['rid'] for q in batch['requests']]
                    and gpu['extend_tokens'] == sum(q['extend_tokens'] for q in batch['requests'])
                    and request['extend_tokens'] > 0, 'unbound CUDA timeline ' + key)
        last_lookups = [x for x in matches[rid] if x['attempt_id']==s[0][1]['attempt_id']
                        and x['monotonic_ns'] <= n[0]['launch_ns']]
        require(s[-1][1]['extend_end'] >= row['input_tokens'], 'missing full extend ' + key)
        lookup = last_lookups[-1] if last_lookups else None
        p95,max_gap,stalls = sse_stalls(client, trace.doc('target.json')['wire_monotonic_ns'])
        receipt[key] = dict(payload_sha256=client['payload_sha256'], input_sha256=client['input_sha256'],
                            output_sha256=client['output_sha256'], output_ids=client['output_ids'],
                            response_sha256=client['response_sha256'], output_text_sha256=text,
                            ttft_s=(client['first_token_monotonic_ns']-client['wire_monotonic_ns'])/1e9,
                            jct_s=(client['end_monotonic_ns']-client['wire_monotonic_ns'])/1e9,
                            positive_cuda_steps=len(n), inclusive_batch_prefill_gpu_ms=sum(
                                e['end_ns']-e['start_ns'] for e in n)/1e6,
                            decode_launches=len(decode[rid]), first_step=s[0][1],
                            source_match=lookup['best_match'] if lookup else None,
                            head_match=lookup['last_device'] if lookup else None,
                            source_endpoint=p.nodepath(lookup['best_match']) if lookup else None,
                            initial_match_evidence='rev17_req_match' if lookup else 'not emitted for qualification request ID',
                            sse_progress=client['token_progress'], p95_sse_gap_s=p95,max_sse_gap_s=max_gap,
                            sse_stalls=stalls)
    target = receipt[TARGET_SECTION]
    anchor = target_anchor(trace,pid,rows,target['first_step']['attempt_id'],trace.doc('target.json')['wire_wall_ns'])
    if target['source_endpoint'] is not None:
        require(target['source_endpoint']==anchor['ordered_page_digests'],'observer and fixture anchor differ')
    target['source_endpoint'] = anchor['ordered_page_digests']
    target['source_endpoint_evidence'] = 'published native Host anchor, actual eviction and per-attempt restore CRC'
    ext = trace.events('host-compression.jsonl', ('rev15_restore_representation',
                       'hq_restore_component_identity', 'osdi_hq_service_verified'), pid)
    formats = [x for x in ext['osdi_hq_service_verified'] if x['format']=='HICHQ4-v1'
               and x['component_formats']=={'k':'HICHQ4-v1','v':'HICHQ4-v1','temporal':'HICHQ4-v1','conv':'raw_exact'}]
    require(len(formats)==1 and formats[0]['gpu_scratch_bytes']==512*1024**2,'different source format or slab')
    require(target['first_step']['extend_start']==8192 and len(target['source_endpoint'])==32,
            'target did not adopt frozen endpoint')
    representation = [e for e in ext['rev15_restore_representation'] if e.get('rid')==TARGET]
    require(representation and sum(e['crc_verified_frames'] for e in representation)>=33,
            'missing target K+V+temporal CRC receipt')
    details = dict(target_anchor_binding=anchor)

    if mode == 'partial':
        auth, = [e for e in proof['residency'] if e['event']=='missing_suffix_authenticated']
        released, = [e for e in proof['residency'] if e['event']=='missing_suffix_slab_released']
        admitted, = [e for e in proof['residency'] if e['event']=='missing_suffix_admitted']
        require(auth['source_format']=='HICHQ4-v1' and auth['workspace_dtype']=='torch.bfloat16'
                and auth['host_route']=='mapped_authenticated_hichq' and auth['missing_pages']==16
                and auth['head_tokens']==4096 and auth['state_physical_slot']>0
                and {e['kind'] for e in auth['state_components']}=={'temporal','conv'}
                and all(e['layers']>0 for e in auth['state_components'])
                and {e['kind']:e['representation'] for e in auth['state_components']}
                    =={'temporal':'int4','conv':'raw_exact'}
                and auth['anchor']==anchor['node']
                and sha256(auth['anchor_hash'].encode()).hexdigest()==target['source_endpoint'][-1]
                and auth['attempt_id']==target['first_step']['attempt_id']
                and any(e['anchor']==auth['anchor'] and e['attempt_id']==auth['attempt_id']
                        and e['crc_verified_frames']==33 for e in representation)
                and auth['device_node']==admitted['raw_head_node']
                and admitted['real_lock'] and auth['slab_lease_id']==released['lease_id']
                and released['slab']['quarantined_leases']==0, 'invalid source, dtype, state or physical release')
        details.update(auth=auth, slab_release=released,
                       fallback=[e for e in proof['residency'] if e['event'] in
                                 ('missing_suffix_fallback','missing_suffix_slab_defer')],
                       promotion=[e for e in proof['residency'] if e['event']=='missing_suffix_promoted'])
    else:
        native_components = [e for e in ext['hq_restore_component_identity'] if e.get('rid')==TARGET]
        require(len(anchor['native_load'])==1 and any(e['anchor']==anchor['node'] and
                    e['attempt_id']==target['first_step']['attempt_id'] and
                    {c['component'] for c in e['components']}=={'k','v','temporal','conv'}
                    for e in native_components),'missing native accepted four-component endpoint receipt')
        details.update(native_components=native_components)
    peaks = proof['allocator_peaks']
    require(peaks and all(e['torch_max_reserved_bytes']>=e['torch_max_allocated_bytes']>0
                         and e['device_used_at_sample_bytes']>0 for e in peaks), 'missing allocator peak samples')
    peaks_max = {k:max(e[k] for e in peaks) for k in
                 ('torch_max_reserved_bytes','torch_max_allocated_bytes','device_used_at_sample_bytes')}
    with (run/'device-memory.csv').open() as stream:
        samples = [(stamp, int(used), int(total)) for stamp,used,total in csv.reader(stream)]
    require(len(samples) > 1 and all(0 < used <= total for _,used,total in samples),
            'missing sampled device memory high water')
    peaks_max['device_high_water_sampled_bytes'] = max(used for _,used,_ in samples)*1024**2
    return dict(model=info['served_model_name'], dtype=info['dtype'], kv_cache_dtype=info['kv_cache_dtype'],
                device=ready.get('gpu_uuid',ready['wave'].get('gpu_uuid')), source=variant.get('crc_source_sha256'),
                rows=receipt, crc=representation, peaks=peaks, peaks_max=peaks_max, **details)


def pair(native, partial, numerical):
    require(native['model']==partial['model'] and native['dtype']==partial['dtype']
            and native['kv_cache_dtype']==partial['kv_cache_dtype']
            and native['device'] and native['device']==partial['device']
            and native['source'] and native['source']==partial['source'], 'model, dtype, CRC or GPU drift')
    require(native['rows']['target']['source_endpoint']==partial['rows']['target']['source_endpoint'],
            'endpoints differ in logical chained page identity')
    require(numerical.get('status')=='MISSING_SUFFIX_NUMERICAL_PASS'
            and len(numerical.get('cases',()))>=4 and all(e['mapped_values_exact'] and
                e['rel_l2']<.007 and e['normalized_linf']<.02 for e in numerical['cases']),
            'matching-representation numerical qualification required')
    comparisons = {}
    for key,n in native['rows'].items():
        c = partial['rows'][key]
        require(n['payload_sha256']==c['payload_sha256'] and n['input_sha256']==c['input_sha256'],
                'unpaired immutable request ' + key)
        first = next((i for i,(a,b) in enumerate(zip(n['output_ids'],c['output_ids'],strict=True)) if a!=b),None)
        comparisons[key] = dict(equal_outputs=first is None, first_differing_output_index=first,
                                ttft_delta_s=c['ttft_s']-n['ttft_s'],jct_delta_s=c['jct_s']-n['jct_s'])
    deltas = {k:partial['peaks_max'][k]-v for k,v in native['peaks_max'].items()}
    return dict(status='MISSING_SUFFIX_CORRECTNESS_PAIR_PASS', comparisons=comparisons,
                extra_allocator_peak_requires_proven_common_reserve=any(d>0 for d in deltas.values()),
                peak_delta_partial_minus_native_bytes=deltas,
                peak_boundary='driver use is sampled; compare actual batch/query shapes before peak attribution',
                native=native, partial=partial,numerical=numerical)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('native','partial','numerical','out'):
        parser.add_argument(arg,type=Path)
    a=parser.parse_args()
    rows=fixture()
    raw=a.numerical.read_bytes()
    result=pair(audit(a.native,'native',rows),audit(a.partial,'partial',rows),json.loads(raw))
    result['numerical_sha256']=sha256(raw).hexdigest()
    with a.out.open('x') as stream:
        json.dump(result,stream,indent=2)
        stream.write('\n')
