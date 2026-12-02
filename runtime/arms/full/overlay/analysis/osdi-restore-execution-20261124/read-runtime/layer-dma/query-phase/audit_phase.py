"""Fail closed unless the shorter GG lease and single compact upload were actually used."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

from qualify_phase import CAP, ENDPOINT, HEAD, HERE, HOST, MODES, fixture

sys.path.insert(0,str(HERE.parent/'service'))
from audit_service_pair import indexes, p, read, read_lines, require, sse_stalls, verify_sse
from layer_dma_plan import FRAME_BYTES, LAYERS, align, debit_bytes, payload_bytes


def fingerprints(profile,run):
    return {k:(v['overlay_sha256'],v['target'].replace('/'+run.name+'/','/<run>/'))
            for k,v in profile['source_sha256'].items()}


def audit(run, mode, rows):
    require((run/'arm-drained').is_file(),'phase arm did not drain')
    profile = read(run/'resident-profile.json')
    startup = read(run/'dma-startup-budget.json')
    ready = read(run/'ready.json')
    info = read(run/'server-info.json')
    budget = read(run/'graph-physical-budget.json')
    retire,whole,_ = MODES[mode]
    require(profile['retire_unused_prefill_outputs']==bool(retire)
            and profile['keep_complete_gg_compact_source']==bool(whole)
            and profile['promote_only_from_free'] and profile['charged_full_pages']==0
            and budget['allocated_gg_bytes']==448*2**20
            and budget['charged_graph_growth']+startup['additional_device_bytes_at_fences']<=64*2**20
            and info['max_total_tokens']==CAP and not info['disable_overlap_schedule']
            and info['prefill_attention_backend']=='fa3' and info['attention_backend']=='triton'
            and ready['admission']['gpu_timing']=='1','fixture physical settings changed')
    keys = ('target','peer','short_peer')
    consume = read(run/'dma-fixture-client.json')
    require(consume['inputs']=={k:{f:v for f,v in r.items() if f!='payload'} for k,r in rows.items()},
            'different archived request bodies')
    trace = p.Trace(run)
    pid = ready['wave']['pid']
    steps,kernels,_,_,_,_ = indexes(trace,pid)
    offer = read(run/'target.json')['wire_monotonic_ns']
    rid = rows['target']['rid']
    metrics, outputs = {}, {}
    for k, row in rows.items():
        r = read(run/(k+'.json'))
        verify_sse(run/(k+'.sse'),row,r)
        outputs[k] = r['output_ids']
        scheduled = steps[row['rid']]
        cuda = sorted(kernels[row['rid']],key=lambda e:e['launch_ns'])
        require(cuda and len(cuda)==len(scheduled) and r['meta']['num_retractions']==0,
                'missing positive prefill or unexpected retry '+k)
        for e,(batch,req) in zip(cuda,scheduled,strict=True):
            require(e['end_ns']>e['start_ns'] and req['extend_tokens']>0
                    and e['rids']==[q['rid'] for q in batch['requests']]
                    and e['extend_tokens']==sum(q['extend_tokens'] for q in batch['requests']),
                    'GPU timing not tied to a real scheduler extend')
        q95,maximum,_ = sse_stalls(r,offer)
        metrics[k] = dict(ttft_s=(r['first_token_monotonic_ns']-r['wire_monotonic_ns'])/1e9,
                          jct_s=(r['end_monotonic_ns']-r['wire_monotonic_ns'])/1e9,
                          gpu_prefill_ms=sum(x['end_ns']-x['start_ns'] for x in cuda)/1e6,
                          gpu_prefill_steps=len(cuda),sse_p95_s=q95,sse_max_s=maximum,
                          sse=r['token_progress'])
    first = steps[rid][0][1]
    require(first['extend_start']==ENDPOINT and first['extend_tokens']==1552,'different actual cache endpoint or query')
    require(all(metrics[k]['sse'][0][1]<=offer<metrics[k]['sse'][-1][1] for k in ('peer','short_peer')),
            'two true in-flight SSE peers are required')
    before=read(run/'dma-gap-evicted.json')
    names=('missing_suffix_authenticated','missing_suffix_admitted','missing_suffix_dma_sealed_headers',
           'missing_suffix_slab_released','missing_suffix_prefill_workspace_returned',
           'missing_suffix_dma_leased','missing_suffix_dma_released','missing_suffix_gg_full_leased',
           'missing_suffix_gg_full_released','missing_suffix_promoted')
    events=list(read_lines(run/'residency.jsonl',names,rid))
    by = lambda name:[e for e in events if e['event']==name]
    auth, = by(names[0])
    commit, = by(names[1])
    header, = by(names[2])
    release, = by(names[3])
    phase = by(names[4])
    pages = HOST//256
    require(auth['head_tokens']==HEAD and auth['missing_tokens']==before['freed_tokens']==HOST
            and auth['device_node']==before['head_node'] and auth['anchor_hash']==before['edges'][0]['hash']
            and commit['native_rejected'] and commit['real_lock'] and auth['slab_lease_id']==release['lease_id']
            and release['slab']['quarantined_bytes']==0 and not by(names[-1])
            and header['digest_scope']=='hichq4-kv-symbols-and-scales'
            and header['source_digest_bytes']==LAYERS*payload_bytes(pages) and header['digest_on_prepare_worker'],
            'bad actual adoption, promotion, terminal fence or payload cert')
    require(len(phase)==retire,'different workspace phase actually ran')
    if retire:
        e, = phase
        want = align(auth['partial_output_bytes'])+align(auth['merge_lse_bytes'])-40960
        require(e['lease_id']==release['lease_id'] and e['previous_gg_bytes']==auth['slab_lease_bytes']
                and e['decode_gg_bytes']==e['previous_gg_bytes']-want
                and e['freed_gg_bytes']==want>0,'wrong actual lease suffix returned')
    prefix = 'missing_suffix_gg_full_' if whole else 'missing_suffix_dma_'
    loan, = by(prefix+'leased')
    returned, = by(prefix+'released')
    require(loan['primary_lease_id']==returned['primary_lease_id']==auth['slab_lease_id']
            and loan['lease_id']==returned['lease_id'] and returned['last_copy_seen']
            and loan['slab']['largest_free_block']>=auth['gg_frame_bound_bytes']
            and loan['host_pointer_charged_bytes']==4096 and loan['native_pages_added']==0
            and (not retire or loan['wall_ns']>=phase[0]['wall_ns']),
            'wrong actual staged source receipt')
    if whole:
        require(loan['staging_bytes']==2*pages*FRAME_BYTES+4096
                and returned['copy_bytes_once']==2*pages*FRAME_BYTES
                and returned['returned_host_pointer_bytes']==4096,'all compact frames were not uploaded once')
    else:
        require(loan['staging_bytes']==debit_bytes(pages)
                and returned['payload_bytes']==returned['layers']*payload_bytes(pages)
                and returned['host_pointer_returned_bytes']==4096,'different rolling copy geometry')
    interval = [e for e in read_lines(run/'host-compression.jsonl',('hq_cuda_interval',))
                if e['operation']=='decode_layer_dma' and rid in e['rids']]
    mixed = [e for e in interval if set(e['rids'])=={rows[k]['rid'] for k in keys}]
    require(len(mixed)>=64 and all(e['ran_graph'] and e['end_ns']>e['start_ns'] for e in interval)
            and returned['layers']==returned['steps']*LAYERS and returned['steps']>=len(interval)-4,
            'missing actual graph CUDA and decode use of the measured lease')
    first = next(t for n,t,_ in metrics['peer']['sse'] if n>=8)
    return dict(mode=mode,profile=profile,mount_fingerprints=fingerprints(profile,run),
                graph_bytes=budget['charged_graph_growth'],metrics=metrics,
                outputs=outputs,logical_anchor=sha256(auth['anchor_hash'].encode()).hexdigest(),source_sha256=header['sha256'],
                loan=loan,returned=returned,phase=phase,actual_triple_decode_steps=len(mixed),
                triple_cuda_ms_median=median((e['end_ns']-e['start_ns'])/1e6 for e in mixed),
                peer8_to_all_last_s=(max(metrics[k]['sse'][-1][1] for k in keys)-first)/1e9)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    if len(sys.argv)>1 and sys.argv[1]=='--single':
        parser.add_argument('mode',choices=MODES)
        parser.add_argument('run',type=Path)
        args=parser.parse_args(sys.argv[2:])
        audit(args.run,args.mode,fixture())
        print('QUERY_PHASE_ARM_PASS',args.mode)
        raise SystemExit
    for name in (*MODES,'out'):
        parser.add_argument(name.replace('-','_'),type=Path)
    args=parser.parse_args()
    rows=fixture()
    arms=[audit(getattr(args,k.replace('-','_')),k,rows) for k in MODES]
    for field in ('graph_bytes','outputs','logical_anchor','source_sha256'):
        require(all(a[field]==arms[0][field] for a in arms), 'cross-arm drift in '+field)
    require(all(a['mount_fingerprints']==arms[0]['mount_fingerprints'] for a in arms),
            'cross-arm worker overlay drift')
    with args.out.open('x') as fd:
        json.dump(dict(status='PHASE_AND_COMPLETE_GG_SOURCE_PAIR_PASS',arms=arms),fd,indent=2)
        fd.write('\n')
