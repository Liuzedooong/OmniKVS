"""Local-only request/trace diagnosis. Original experiment files are never modified."""
from pathlib import Path
import csv, json, math, datetime, collections, re, bisect

D=Path(__file__).resolve().parent
L=D.parent
SYSTEM=json.loads((L/'four-arm-valid-fa3-v05-index/SYSTEM_EVIDENCE.json').read_text())
ARMS=['naive','strong-gg','full']

def read(p):return json.loads(Path(p).read_text())
def utc(t):return datetime.datetime.fromtimestamp(t,datetime.timezone.utc).isoformat()
def dump(name,value):(D/name).write_text(json.dumps(value,ensure_ascii=False,indent=2))
def table(name,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (D/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for row in rows:w.writerow({k:json.dumps(v,ensure_ascii=False,separators=(',',':')) if isinstance(v,(list,dict)) else v for k,v in row.items()})

def main():
    wire=read(L/'input/formal-fa3-proposal-v01/wire.json')
    specs={r['id']:{**{k:v for k,v in r.items() if k!='input_ids'},'prompt_tokens':len(r['input_ids'])} for r in wire};del wire
    tables={};outputs={};allrows=[];edges=[];prefill={};sources={};artifact_rows=[];server_rows=[];gaps=[]
    for arm in ARMS:
        sys=SYSTEM['arms'][arm];lane=Path(sys['lane']);o=read(lane/'outputs.json');outputs[arm]=o;arrivals=read(lane/'replay-arrivals.json');origin=arrivals['start_mono_s']
        prefill[arm]={r['request']:r for r in sys['submitted_prefill']['by_request_rank'] if r['rank']==0}
        sources[arm]={'lane':str(lane),'source_system_evidence':str(L/'four-arm-valid-fa3-v05-index/SYSTEM_EVIDENCE.json'),'original_complete_trace_verified':sys['original_full_trace_local_verified']}
        rows=[]
        for name,row in o.items():
            m=row['meta'];s=specs[name];start=row['start_mono_ns']/1e9;first=row['first_mono_ns']/1e9;end=row['ended_mono_ns']/1e9
            gates=[s['arrival_s']]
            for edge in s.get('after',[]):
                field={'start':'start_mono_ns','first':'first_mono_ns','end':'ended_mono_ns'}[edge['at']];t=o[edge['id']][field]/1e9-origin+edge['delay_s'];gates.append(t)
                edges.append({'arm':arm,'request':name,'parent':edge['id'],'at':edge['at'],'delay_s':edge['delay_s'],'gate_ready_from_replay_s':t,'child_offered_from_replay_s':arrivals['requests'][name]['offered_s']})
            recv=m['request_received_ts'];forward=m['forward_entry_time'];pf=m['prefill_finished_time'];sent=m['response_sent_to_client_ts'];finish=m['request_finished_ts'];cache=row.get('cache_tokens',{})
            r={'arm':arm,'node':sys['measurement_node'],'request':name,'rid':m['id'],'segment':s.get('segment'),'join':bool(s.get('join')),'prompt_tokens':s['prompt_tokens'],'output_tokens':len(row['tokens']),
               'receive_utc':utc(recv),'receive_epoch_s':recv,'first_forward_epoch_s':forward,'prefill_finished_epoch_s':pf,'first_response_epoch_s':sent,'finished_epoch_s':finish,
               'client_start_from_replay_s':start-origin,'client_first_from_replay_s':first-origin,'client_finish_from_replay_s':end-origin,'client_ttft_s':first-start,'client_generate_window_s':end-first,'client_jct_s':end-start,
               'server_queue_reported_s':m['queue_time'],'server_receive_to_forward_s':forward-recv,'server_forward_to_prefill_finished_s':pf-forward,'server_prefill_to_response_s':sent-pf,'server_response_to_finished_s':finish-sent,'server_e2e_s':finish-recv,
               'causal_ready_from_replay_s':max(gates),'offered_from_replay_s':arrivals['requests'][name]['offered_s'],'offer_delay_after_causal_ready_s':arrivals['requests'][name]['offered_s']-max(gates),
               'client_thread_delay_after_offer_s':start-origin-arrivals['requests'][name]['offered_s'],'declared_arrival_s':s['arrival_s'],'dependencies':s.get('after',[]),
               'submitted_prefill_tokens':prefill[arm][name]['submitted_extend_tokens'],'prefill_submissions':prefill[arm][name]['submissions'],'submitted_overlap_tokens':prefill[arm][name]['submitted_range_overlap_tokens'],
               'cache_device_tokens':cache.get('device',0),'cache_host_tokens':cache.get('host',0),'cache_storage_tokens':cache.get('storage',0),'num_retractions':m.get('num_retractions'),
               'source_outputs':str(lane/'outputs.json')+'#'+name,'source_sse':str(lane/'sse'/(name+'.sse')),'submitted_first_source_line':prefill[arm][name]['first_line']}
            for when,t in [('receive',recv),('forward',forward),('first_response',sent)]:
                r['server_outstanding_at_'+when]=sum(x['meta']['request_received_ts']<=t<x['meta']['request_finished_ts'] for x in o.values())
                r['server_queue_pending_at_'+when]=sum(x['meta']['request_received_ts']<=t<x['meta']['forward_entry_time'] for x in o.values())
                r['responding_requests_at_'+when]=sum(x['meta']['response_sent_to_client_ts']<=t<x['meta']['request_finished_ts'] for x in o.values())
            rows.append(r)
        tables[arm]={r['request']:r for r in rows};allrows+=rows
        begin=min(r['receive_epoch_s'] for r in rows);end=max(r['finished_epoch_s'] for r in rows)
        t=read(lane/'triton-replay.json')
        for path,meta in t['after_responses']['files'].items():
            if path in t['before_replay']['files']:continue
            mt=meta['mtime_ns']/1e9
            artifact_rows.append({'arm':arm,'artifact':path,**meta,'mtime_utc':utc(mt),'inside_formal_window':begin<=mt<=end,'outstanding_requests':[r['request'] for r in rows if r['receive_epoch_s']<=mt<r['finished_epoch_s']],'before_first_response':[r['request'] for r in rows if r['receive_epoch_s']<=mt<r['first_response_epoch_s']],'source':str(lane/'triton-replay.json'),'limitation':'Artifact mtime is an observation, not compile start/end or GPU stall duration.'})
        ts_re=re.compile(r'^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)(?:[^\]]*? TP(\d+))?\]')
        for lineno,line in enumerate((lane/'server.log').open(),1):
            if 'Decode batch' not in line and 'Prefill batch' not in line:continue
            mt=ts_re.match(line)
            if not mt:continue
            epoch=datetime.datetime.strptime(mt[1],'%Y-%m-%d %H:%M:%S').replace(tzinfo=datetime.timezone.utc).timestamp()
            if epoch<math.floor(begin) or epoch>math.ceil(end):continue
            vals={k.strip():v.strip() for k,v in re.findall(r'([#\w ()/-]+): ([^,\n]+)',line)}
            def number(key):
                val=vals.get(key)
                if val is None:return None
                return float(val) if '.' in val else int(val)
            r={'arm':arm,'epoch_s_rounded':epoch,'utc':utc(epoch),'tp_rank':int(mt[2]) if mt[2] else None,'batch':'decode' if 'Decode batch' in line else 'prefill','running_requests':number('#running-req'),'queued_requests':number('#queue-req'),'new_tokens':number('#new-token'),'cached_tokens':number('#cached-token'),'pending_tokens':number('#pending-token'),'generation_throughput_token_s':number('gen throughput (token/s)'),'input_throughput_token_s':number('input throughput (token/s)'),'source':str(lane/'server.log'),'line':lineno,'raw':line.strip()}
            r['server_outstanding_requests']=[x['request'] for x in rows if x['receive_epoch_s']<=epoch<x['finished_epoch_s']]
            r['before_first_response_requests']=[x['request'] for x in rows if x['receive_epoch_s']<=epoch<x['first_response_epoch_s']]
            server_rows.append(r)
        batch=[r for r in server_rows if r['arm']==arm and r['tp_rank']==0];batch.sort(key=lambda r:(r['epoch_s_rounded'],r['line']))
        for prev,nxt in zip(batch,batch[1:]):
            gap=nxt['epoch_s_rounded']-prev['epoch_s_rounded']
            if gap<5:continue
            mid=(prev['epoch_s_rounded']+nxt['epoch_s_rounded'])/2
            gaps.append({'arm':arm,'start_utc':prev['utc'],'end_utc':nxt['utc'],'start_epoch_s':prev['epoch_s_rounded'],'end_epoch_s':nxt['epoch_s_rounded'],'gap_s_rounded':gap,'before_batch':prev['batch'],'after_batch':nxt['batch'],'previous_line':prev['line'],'next_line':nxt['line'],'outstanding_at_midpoint':[r['request'] for r in rows if r['receive_epoch_s']<=mid<r['finished_epoch_s']],'source':str(lane/'server.log'),'interpretation':'Gap in rate-limited TP0 batch logging, not proven GPU idle/deadtime.'})
    comparison=[]
    for name in specs:
        n=tables['naive'][name];s=tables['strong-gg'][name];f=tables['full'][name]
        r={'request':name,'prompt_tokens':n['prompt_tokens'],'output_tokens':n['output_tokens'],'segment':n['segment'],'join':n['join'],'strong_minus_naive_prefill_tokens':s['submitted_prefill_tokens']-n['submitted_prefill_tokens'],'full_minus_naive_prefill_tokens':f['submitted_prefill_tokens']-n['submitted_prefill_tokens'],'strong_minus_naive_jct_s':s['client_jct_s']-n['client_jct_s'],'full_minus_naive_jct_s':f['client_jct_s']-n['client_jct_s']}
        for arm,t in [('naive',n),('strong',s),('full',f)]:
            for key in ['submitted_prefill_tokens','cache_device_tokens','cache_host_tokens','cache_storage_tokens','server_queue_reported_s','server_forward_to_prefill_finished_s','client_ttft_s','client_generate_window_s','client_jct_s','server_outstanding_at_receive','source_outputs','submitted_first_source_line']:r[arm+'_'+key]=t[key]
        comparison.append(r)
    table('request_timeline.csv',allrows);table('dependency_gates.csv',edges);table('same_input_prefill_comparison.csv',comparison);table('server_batch_windows.csv',server_rows);table('server_batch_log_gaps.csv',gaps);table('jit_artifact_associations.csv',artifact_rows)
    dump('request_timeline.json',tables);dump('provenance.json',sources)
    top={arm:{metric:sorted(tables[arm].values(),key=lambda r:r[metric],reverse=True)[:12] for metric in ['client_ttft_s','client_jct_s','server_queue_reported_s','client_generate_window_s']} for arm in ['strong-gg','full']}
    top['strong_vs_naive_prefill_delta']=sorted(comparison,key=lambda r:r['strong_minus_naive_prefill_tokens'],reverse=True)[:20]
    top['full_vs_naive_prefill_delta']=sorted(comparison,key=lambda r:r['full_minus_naive_prefill_tokens'],reverse=True)[:20]
    dump('top_requests_initial.json',top)
    print(json.dumps({'request_rows':len(allrows),'dependency_rows':len(edges),'batch_rows':len(server_rows),'log_gap_rows':len(gaps),'artifacts':len(artifact_rows),'top_queue':{a:[{k:r[k] for k in ['request','server_queue_reported_s','server_forward_to_prefill_finished_s','client_generate_window_s','client_jct_s','prompt_tokens','submitted_prefill_tokens','server_outstanding_at_receive']} for r in top[a]['server_queue_reported_s'][:5]] for a in ['strong-gg','full']},'strong_prefill_delta':[{k:r[k] for k in ['request','strong_minus_naive_prefill_tokens','strong_minus_naive_jct_s']} for r in top['strong_vs_naive_prefill_delta'][:8]]},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
