#!/usr/bin/env python3
"""Candidate teacher-forced real-restore workload; NOT yet integrated or GPU-tested.

Designed for replay.py to call run(url, out, config) in a future frozen bundle.
Raw publishes token IDs from nonstream chat, isolated by salt; each arm uses
those exact IDs in /generate. No SSE is fabricated.
"""
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import time


def canonical(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


def sha(x):
    return hashlib.sha256(x).hexdigest()


def write(path, value, exclusive=False):
    with Path(path).open('x' if exclusive else 'w') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def prompt_spec(payload):
    # Streaming and cache identity do not affect chat messages or sampling.
    return {k:v for k,v in payload.items() if k not in ('rid', 'cache_salt', 'stream', 'stream_options', 'return_token_ids', 'return_prompt_token_ids', 'logprobs', 'top_logprobs')}


def valid_ids(x):
    return isinstance(x, list) and bool(x) and all(type(t) is int and t >= 0 for t in x)


def parse_reference(http, raw, rid, expected_budget, source_sha):
    r=json.loads(raw)
    if http!=200 or r.get('id')!=rid or len(r.get('choices',[]))!=1:
        raise ValueError('reference response identity/status mismatch')
    c=r['choices'][0]; usage=r.get('usage') or {}
    prompt=c.get('prompt_token_ids'); output=c.get('response_token_ids')
    if not valid_ids(prompt) or not valid_ids(output): raise ValueError('missing real token IDs')
    if usage.get('prompt_tokens') != len(prompt) or usage.get('completion_tokens') != len(output):
        raise ValueError('reference token IDs/usage mismatch')
    if len(output) != expected_budget or c.get('finish_reason') != 'length' or len(output)<128:
        raise ValueError('reference output did not reach declared length')
    return {'schema':'osdi_teacher_reference_v1','rid':rid,'source_payload_sha256':source_sha,
            'prompt_ids':prompt,'continuation_ids':output,'prompt_ids_sha256':sha(canonical(prompt)),
            'continuation_ids_sha256':sha(canonical(output)), 'usage':usage,
            'cached_tokens_details':(r.get('sglext') or {}).get('cached_tokens_details'),
            'response_sha256':sha(raw)}


def make_score(reference, rid, salt=None, start_offset=-1):
    p=reference['prompt_ids']; y=reference['continuation_ids']
    start=len(p)+start_offset
    if start_offset not in (-1,0) or start<1: raise ValueError('invalid score boundary')
    payload={'rid':rid,'input_ids':p+y,'return_logprob':True,'logprob_start_len':start,
             'sampling_params':{'max_new_tokens':0,'temperature':0},'stream':False}
    if salt is not None:payload['cache_salt']=salt
    return payload


def parse_score(http, raw, payload, reference):
    r=json.loads(raw); meta=r.get('meta_info') or {}; ids=payload['input_ids']; start=payload['logprob_start_len']
    if http!=200 or meta.get('id')!=payload['rid'] or meta.get('prompt_tokens')!=len(ids) or meta.get('completion_tokens')!=0:
        raise ValueError('score response identity/status/length mismatch')
    rows=meta.get('input_token_logprobs')
    if not isinstance(rows,list) or len(rows)!=len(ids)-start:
        raise ValueError('score logprob length mismatch')
    values=[]
    for expected, row in zip(ids[start:], rows):
        if not isinstance(row,(list,tuple)) or len(row)<2 or row[1]!=expected:
            raise ValueError('score logprob token IDs do not align')
        lp=row[0]
        if lp is None and not values:
            values.append(None)  # SGLang regular input logprobs use a leading sentinel.
        elif type(lp) in (float,int) and math.isfinite(lp):
            values.append(float(lp))
        else: raise ValueError('score logprob missing/nonfinite after first position')
    skip=len(reference['prompt_ids'])-start
    continuation=values[skip:]
    if len(continuation)!=len(reference['continuation_ids']):raise ValueError('continuation score length mismatch')
    expected_missing = 1 if start == len(reference['prompt_ids']) else 0
    if sum(x is None for x in continuation) != expected_missing or (expected_missing and continuation[0] is not None):
        raise ValueError('unexpected continuation logprob sentinel')
    return {'schema':'osdi_teacher_score_v1','rid':payload['rid'],'logprob_start_len':start,
            'prompt_length':len(reference['prompt_ids']),'continuation_ids_sha256':reference['continuation_ids_sha256'],
            'prompt_ids_sha256':reference['prompt_ids_sha256'],'input_ids_sha256':sha(canonical(ids)),
            'request_sha256':sha(canonical(payload)), 'response_sha256':sha(raw),
            'cached_tokens_details':meta.get('cached_tokens_details'), 'prompt_tokens':meta['prompt_tokens'],
            'completion_tokens':meta.get('completion_tokens'), 'input_token_logprobs':rows, 'continuation_logprobs':continuation,
            'score_semantics':'input logprob for the exact continuation token at each position; identity and length checked'}


def compare_scores(candidate, cold):
    if candidate['prompt_ids_sha256']!=cold['prompt_ids_sha256'] or candidate['continuation_ids_sha256']!=cold['continuation_ids_sha256']:
        raise ValueError('different fixed token IDs')
    a,b=candidate['continuation_logprobs'],cold['continuation_logprobs']
    if not a or len(a)!=len(b):raise ValueError('different score lengths')
    # NLL_delta is positive when candidate assigns less likelihood to fixed tokens.
    delta=[y-x for x,y in zip(a,b)]
    ordered=sorted(delta)
    def q(v):return ordered[round((len(ordered)-1)*v)]
    return {'tokens':len(delta),'mean_nll_delta':sum(delta)/len(delta),
            'median_nll_delta':q(.5),'p95_nll_delta':q(.95),
            'max_abs_nll_delta':max(map(abs,delta)), 'per_token_nll_delta':delta}


async def _call(exchange, host, port, path, payload, seconds):
    return await asyncio.wait_for(exchange(host,port,path,payload),seconds)


async def run(url, out, config):
    import short_replay as short
    from audit import read_trace
    from replay import control
    out=Path(out); start=time.monotonic(); deadline=start+config['total_s']
    rows,input_sha=short.load(config); item=rows[-1]; host,port=short.url_target(url)
    modes=[r['mode'] for r in read_trace(out/'host-compression.jsonl',live=True) if r.get('event')=='rev15_runtime_verified']
    if len(modes)!=1 or modes[0] not in ('NATIVE_RAW','GG'):raise ValueError('teacher forced requires GG/Raw')
    mode=modes[0]; pair=short.ROOT/'analysis'/config['pair_id']; refpath=pair/'teacher-reference.json'
    cold_id='osdi-teacher-reference'; base=item['payload']
    write(out/'teacher-plan.json',{'schema':'osdi_teacher_plan_v1','pair_id':config['pair_id'],
        'profile':config['profile'],'mode':mode,'input_sha256':input_sha,
        'source_payload_sha256':item['payload_sha256'], 'prompt_spec_sha256':sha(canonical(prompt_spec(base))),
        'definition':'fixed captured token IDs; native /generate input token logprobs; one target revisit; no repeated restoration claim'})
    active_rid=None
    try:
        if mode=='NATIVE_RAW':
            active_rid=cold_id
            # Original messages/model/sampling unchanged. Non-stream gives actual IDs.
            p={k:v for k,v in base.items() if k not in ('stream_options','rid')}
            p.update(stream=False,rid=cold_id,return_token_ids=True,cache_salt='teacher-ref:'+config['pair_id'])
            write(out/'teacher-reference-request.json',p)
            status,data=await _call(short.exchange,host,port,'/v1/chat/completions',p,config['teacher_reference_timeout_s'])
            (out/'teacher-reference-response.json').write_bytes(data)
            write(out/'teacher-reference-http.json',{'status':status,'rid':cold_id,'path':'/v1/chat/completions'})
            ref=parse_reference(status,data,cold_id,base['max_tokens'],item['payload_sha256'])
            ref['pair_id']=config['pair_id'];ref['input_sha256']=input_sha
            ref['prompt_spec_sha256']=sha(canonical(prompt_spec(p)))
            if ref['prompt_spec_sha256']!=sha(canonical(prompt_spec(base))):raise ValueError('reference prompt specification drift')
            write(out/'teacher-reference.json',ref)
            # The other arm cannot consume partial JSON. Existing file means unsafe reuse.
            if refpath.exists():raise FileExistsError('reference already exists')
            tmp=pair/('teacher-reference.tmp-'+str(os.getpid()))
            write(tmp,ref,exclusive=True);os.link(tmp,refpath);tmp.unlink()
        else:
            ref_deadline=min(deadline,time.monotonic()+config['teacher_reference_wait_s'])
            while not refpath.exists():
                if time.monotonic()>=ref_deadline:raise TimeoutError('Raw reference not published')
                await asyncio.sleep(.25)
            ref=json.loads(refpath.read_text());write(out/'teacher-reference.json',ref)
        if ref['pair_id']!=config['pair_id'] or ref['input_sha256']!=input_sha or ref['source_payload_sha256']!=item['payload_sha256'] or ref['prompt_spec_sha256']!=sha(canonical(prompt_spec(base))):
            raise ValueError('reference source/pair mismatch')
        # Detect corruption before sending IDs.
        if sha(canonical(ref['prompt_ids']))!=ref['prompt_ids_sha256'] or sha(canonical(ref['continuation_ids']))!=ref['continuation_ids_sha256']:
            raise ValueError('reference token digest mismatch')
        write(out/'workload-plan.json',{'config':config,'target_roots':[item['root']],
            'pressure_roots':list(dict.fromkeys(x['root'] for x in rows if x['stage'].startswith('pressure'))),
            'expected_requests':[{'root':item['root'],'turn':item['parent_turn_index'],'role':'target','stage':'revisit'}],
            'stages':[x['stage'] for x in rows]})
        short.emit(out,'hooks_installed',kind='teacher_forced_restore')
        records=[]
        with (out/'short-records.jsonl').open('x') as log:
            for source in rows:
                stage=source['stage']; target=stage=='revisit';rid='osdi-short-'+stage;active_rid=rid
                identity={'source_trace_id':source['root'],'source_kind':'captured_wire',
                    'source_outer_idx':source['source_outer_idx'],'conversation_id':source['root'],
                    'turn_index':source['parent_turn_index'],'group':'pressure' if stage.startswith('pressure') else 'target',
                    'expected_rid':rid,'stage':stage,'phase':'target' if target else ('pressure' if stage.startswith('pressure') else 'warm'),'phase_label':stage}
                control(out,identity['phase'],len(records),'fixed teacher-forced stage',1,stage)
                ready=time.time_ns();short.emit(out,'request_ready',root=source['root'],ready_wall_ns=ready,**identity)
                timeout=min(config['request_timeout_s'],deadline-time.monotonic()-config['final_wait_s'])
                if timeout<=0:raise TimeoutError('workload deadline')
                payload=make_score(ref,rid) if target else {**source['payload'],'rid':rid}
                row={'stage':stage,'output_budget':0 if target else payload['max_tokens'],'start_ns':time.time_ns(),'status':'started'}
                def sent():
                    row['sent_ns']=time.time_ns();short.emit(out,'request_dispatch',ready_wall_ns=ready,client_wait_ns=row['sent_ns']-ready,admission_cap=1,admission_occupancy=1,**identity)
                if target:write(out/'teacher-target-request.json',payload)
                try:
                    http,body=await asyncio.wait_for(short.exchange(host,port,'/generate' if target else '/v1/chat/completions',payload,sent),timeout)
                except Exception as exc:
                    row.update(status='error',error=f'{type(exc).__name__}: {exc}',end_ns=time.time_ns())
                    short.emit(out,'request_terminal',**identity,status='error',http_status=None,server_rid=None,
                        ready_wall_ns=ready,request_start_ns=row.get('sent_ns',row['start_ns']),request_end_ns=row['end_ns'],
                        output_budget=row['output_budget'],payload_sha256=sha(canonical(payload)),error=row['error'])
                    records.append(row);log.write(json.dumps(row)+'\n');log.flush()
                    raise
                if target:
                    (out/'teacher-target-response.json').write_bytes(body)
                    write(out/'teacher-target-http.json',{'status':http,'rid':rid,'path':'/generate'})
                    try:
                        score=parse_score(http,body,payload,ref)
                    except Exception as exc:
                        row.update(status='error',error=f'{type(exc).__name__}: {exc}',end_ns=time.time_ns())
                        short.emit(out,'request_terminal',**identity,status='error',http_status=http,server_rid=rid,
                            ready_wall_ns=ready,request_start_ns=row.get('sent_ns',row['start_ns']),request_end_ns=row['end_ns'],
                            output_budget=0,payload_sha256=sha(canonical(payload)),error=row['error'])
                        records.append(row);log.write(json.dumps(row)+'\n');log.flush()
                        raise
                    write(out/'teacher-target-score.json',score)
                    row.update(http_status=http,rid=rid,usage={'prompt_tokens':score['prompt_tokens'],'completion_tokens':score['completion_tokens']},
                               cached_tokens_details=score['cached_tokens_details'],finish_reasons=['scored'],status='success')
                else:
                    try:row.update(http_status=http,**short.parse_sse(body))
                    except Exception as exc:
                        row.update(status='error',error=f'{type(exc).__name__}: {exc}',end_ns=time.time_ns())
                        short.emit(out,'request_terminal',**identity,status='error',http_status=http,server_rid=None,
                            ready_wall_ns=ready,request_start_ns=row.get('sent_ns',row['start_ns']),request_end_ns=row['end_ns'],
                            output_budget=row['output_budget'],payload_sha256=sha(canonical(payload)),error=row['error'])
                        records.append(row);log.write(json.dumps(row)+'\n');log.flush()
                        raise
                    count=(row['usage'] or {}).get('completion_tokens');reasons=set(row['finish_reasons'])
                    row['status']='success' if http==200 and row['done'] and row['rid']==rid and type(count) is int and 0<count<=row['output_budget'] and (reasons=={'stop'} or reasons=={'length'} and count==row['output_budget']) else 'incomplete'
                row['end_ns']=time.time_ns()
                short.emit(out,'request_terminal',**identity,status=row['status'],http_status=http,
                    server_rid=row.get('rid'),ready_wall_ns=ready,request_start_ns=row.get('sent_ns',row['start_ns']),
                    request_end_ns=row['end_ns'],output_budget=row['output_budget'],usage=row.get('usage'),
                    cached_tokens_details=row.get('cached_tokens_details'),finish_reasons=row.get('finish_reasons'),
                    payload_sha256=sha(canonical(payload)),original_payload_sha256=source['payload_sha256'],ready_to_first_token_ns=None,
                    timing_note='Teacher forcing scores input IDs; not a generation latency measurement.')
                records.append(row);log.write(json.dumps(row)+'\n');log.flush()
                if row['status']!='success':raise RuntimeError(stage+' incomplete')
                if stage in ('seed',rows[-2]['stage']):
                    drain=await short.wait_drained(out,mode,row['end_ns'],config['seal_wait_s'],deadline-config['final_wait_s'])
                    if drain['status']!='PASS':raise RuntimeError(stage+' drain not observed')
        # Raw-only independent salted cold scores: same IDs and both boundaries.
        if mode=='NATIVE_RAW':
            for offset in (-1,0):
                rid='osdi-teacher-cold-'+str(-offset);active_rid=rid
                payload=make_score(ref,rid,salt='teacher-cold:'+config['pair_id']+':'+str(offset),start_offset=offset)
                remaining=deadline-time.monotonic()
                if remaining<=0:raise TimeoutError('cold scoring deadline')
                write(out/('teacher-cold-request-'+str(-offset)+'.json'),payload)
                status,body=await _call(short.exchange,host,port,'/generate',payload,min(remaining,config['teacher_score_timeout_s']))
                (out/('teacher-cold-response-'+str(-offset)+'.json')).write_bytes(body)
                write(out/('teacher-cold-http-'+str(-offset)+'.json'),{'status':status,'rid':rid,'path':'/generate'})
                write(out/('teacher-cold-score-'+str(-offset)+'.json'),parse_score(status,body,payload,ref))
        await asyncio.sleep(min(config['final_wait_s'],max(0,deadline-time.monotonic())))
        control(out,'stop',len(records)+1,'teacher workload ended',1,'stop')
        write(out/'probe-summary.json',{'status':'PASS','mode':mode,'records':records,
              'scope':'Execution only; adoption, identity, alignment and NLL require independent audit.'})
        return 0
    except Exception as exc:
        control(out,'stop',0,'teacher workload failed',1,'stop')
        write(out/'teacher-error.json',{'rid':active_rid,'error':f'{type(exc).__name__}: {exc}'})
        write(out/'probe-summary.json',{'status':'INCONCLUSIVE','failure':f'{type(exc).__name__}: {exc}'})
        return 2
