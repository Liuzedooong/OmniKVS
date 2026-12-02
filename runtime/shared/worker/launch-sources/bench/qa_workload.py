"""Bounded LongBench native-checkpoint QA candidate. Not deployed or GPU-tested."""
import asyncio
import json
import os
from pathlib import Path
import time
from qa_core import canonical,sha_bytes,sha_file,load_samples
from qa_reset import reset_once,wait_idle


def write(path,data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def under(root,path):
    p=(root/path).resolve(strict=True);p.relative_to(root);return p


def native_request(ids,rid,budget,salt):
    if not isinstance(ids,list) or not ids or any(type(x) is not int or x<0 for x in ids):raise ValueError('invalid input IDs')
    if type(budget) is not int or budget<1:raise ValueError('invalid output budget')
    return {'rid':rid,'input_ids':ids,'sampling_params':{'temperature':0,'max_new_tokens':budget},
            'cache_salt':salt,'return_logprob':False,'stream':False}


def parse_native(http,raw,payload):
    r=json.loads(raw);meta=r.get('meta_info') or {};ids=r.get('output_ids');text=r.get('text')
    finish=meta.get('finish_reason') or {};count=meta.get('completion_tokens');budget=payload['sampling_params']['max_new_tokens']
    if (http!=200 or meta.get('id')!=payload['rid'] or meta.get('prompt_tokens')!=len(payload['input_ids']) or
        not isinstance(ids,list) or type(count) is not int or count!=len(ids) or not 0<count<=budget or
        any(type(x) is not int or x<0 for x in ids) or not isinstance(text,str) or
        finish.get('type') not in ('stop','length') or (finish.get('type')=='length' and count!=budget)):
        raise ValueError('native generation incomplete or identity/budget mismatch')
    return {'rid':payload['rid'],'http_status':http,'response_sha256':sha_bytes(raw),'request_sha256':sha_bytes(canonical(payload)),
            'prompt_tokens':meta['prompt_tokens'],'completion_tokens':count,'cached_tokens_details':meta.get('cached_tokens_details'),
            'finish_reason':finish,'text':text,'output_ids':ids}


async def native(short,host,port,out,stem,payload,deadline,timeout,on_sent=None):
    write(out/(stem+'-request.json'),payload)
    remaining=min(timeout,deadline-time.monotonic());started=time.time_ns();sent_ns=None
    status=None;raw=None;error=None
    def sent():
        nonlocal sent_ns
        sent_ns=time.time_ns()
        if on_sent:on_sent()
    try:
        if remaining<=0:raise TimeoutError('deadline before '+stem)
        status,raw=await asyncio.wait_for(short.exchange(host,port,'/generate',payload,sent),remaining)
        (out/(stem+'-response.json')).write_bytes(raw)
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        write(out/(stem+'-http.json'),{'status':status,'rid':payload['rid'],'path':'/generate',
              'start_ns':started,'sent_ns':sent_ns,'end_ns':time.time_ns(),
              'received':raw is not None,'error':error if error is not None else ('interrupted' if raw is None else None)})
    try:return parse_native(status,raw,payload)
    except Exception as exc:
        meta=json.loads((out/(stem+'-http.json')).read_text());meta['parse_error']=f'{type(exc).__name__}: {exc}'
        write(out/(stem+'-http.json'),meta)
        raise


async def actual_cache(out,row,deadline):
    from audit import read_trace
    from metrics import cache_evidence
    last=None
    while time.monotonic()<deadline:
        telemetry=read_trace(out/'rev16-metrics.jsonl',live=True)
        last=cache_evidence(row['rid'],{'cached_tokens_details':row.get('cached_tokens_details')},telemetry,[])
        if last['adopted_tokens'] is not None:return last
        await asyncio.sleep(.1)
    raise TimeoutError('RID cache attribution unavailable: '+repr(last))


async def pressure(short,host,port,directory,item,rid,salt,deadline,timeout):
    payload={**item['payload'],'rid':rid,'cache_salt':salt}
    stem='pressure-'+rid;write(directory/(stem+'-request.json'),payload)
    remaining=min(timeout,deadline-time.monotonic());started=time.time_ns();sent_ns=None
    status=None;raw=None;error=None
    def sent():
        nonlocal sent_ns
        sent_ns=time.time_ns()
    try:
        if remaining<=0:raise TimeoutError('deadline before pressure')
        status,raw=await asyncio.wait_for(short.exchange(host,port,'/v1/chat/completions',payload,sent),remaining)
        (directory/(stem+'-response.sse')).write_bytes(raw)
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        write(directory/(stem+'-http.json'),{'status':status,'rid':rid,'path':'/v1/chat/completions',
              'start_ns':started,'sent_ns':sent_ns,'end_ns':time.time_ns(),
              'received':raw is not None,'error':error if error is not None else ('interrupted' if raw is None else None)})
    try:
        parsed=short.parse_sse(raw);count=(parsed['usage'] or {}).get('completion_tokens');reasons=set(parsed['finish_reasons'])
        budget=payload['max_tokens']
        if not(status==200 and parsed['done'] and parsed['rid']==rid and type(count) is int and 0<count<=budget and (reasons=={'stop'} or reasons=={'length'} and count==budget)):
            raise ValueError('pressure request incomplete')
    except Exception as exc:
        meta=json.loads((directory/(stem+'-http.json')).read_text());meta['parse_error']=f'{type(exc).__name__}: {exc}'
        write(directory/(stem+'-http.json'),meta)
        raise
    return {'rid':rid,'input_tokens':(parsed['usage'] or {}).get('prompt_tokens'),'completion_tokens':count,
            'request_sha256':sha_bytes(canonical(payload)),'response_sha256':sha_bytes(raw)}


def assert_expected_pressure(rows,protocol):
    for row,stage in rows:
        expected=protocol['pressure']['historical_input_tokens'][stage]
        if row['input_tokens']!=expected:raise ValueError(f'pressure token geometry drift for {stage}: {row["input_tokens"]} != {expected}')


async def run(url,out,config):
    import short_replay as short
    from audit import read_trace
    from replay import control
    from protocol import read,BENCH
    out=Path(out).resolve();root=short.ROOT;start=time.monotonic();deadline=start+config['total_s']
    if out.parent!=root/'analysis' or not out.name.startswith('osdi-'):raise ValueError('unsafe owned run directory')
    manifest=under(root,config['qa_manifest']);samples_path=under(root,config['qa_inputs']);protocol_path=under(root,config['qa_protocol'])
    samples,protocol=load_samples(samples_path,manifest,protocol_path,pilot=config['qa_pilot'])
    if sha_file(protocol_path)!=config['qa_protocol_sha256']:raise ValueError('QA protocol drift')
    if sha_file(under(root,config['inputs']))!=protocol['short_inputs_sha256']:raise ValueError('pressure source drift')
    if config['total_s']!=protocol['per_tier_workload_seconds'] or read(out/'manifest.json')['config']['hard_seconds']!=protocol['per_tier_hard_seconds']:
        raise ValueError('QA deadline drift')
    source,_=short.load(config);by_stage={r['stage']:r for r in source}
    mode_rows=[r['mode'] for r in read_trace(out/'host-compression.jsonl',live=True) if r.get('event')=='rev15_runtime_verified']
    if len(mode_rows)!=1 or mode_rows[0] not in ('GG','NATIVE_RAW'):raise ValueError('QA requires GG/Raw')
    mode=mode_rows[0];tier=config['coverage_tier'];stages=protocol['pressure'][tier]
    host,port=short.url_target(url);site=read(BENCH/'site.json');ssd_root=site['ssd_root'];timeout=config['request_timeout_s']
    expected=[{'root':r['id'],'turn':2,'role':'target','stage':'answer'} for r in samples]
    write(out/'workload-plan.json',{'config':config,'target_roots':[r['id'] for r in samples],
                                   'expected_requests':expected,'pressure_roots':[],
                                   'scope':'LongBench QA; tier-specific restore and correct-answer scores audited separately'})
    cases={r['id']:{'id':r['id'],'dataset':r['dataset'],'status':'not_dispatched'} for r in samples}
    qadir=out/'qa';qadir.mkdir();fatal=None
    def save():write(out/'qa-cases.json',{'mode':mode,'pilot':config['qa_pilot'],'cases':[cases[r['id']] for r in samples]})
    save();short.emit(out,'hooks_installed',kind='longbench_restore_qa')
    try:
        for idx,sample in enumerate(samples):
            sid=sample['id'];case=cases[sid];directory=qadir/f'{idx:02d}-{sid}';directory.mkdir()
            if time.monotonic()+config['final_wait_s']>=deadline:
                fatal='workload deadline reached before sample';break
            case.update(status='started',index=idx);save();case_salt='qa-case:'+config['pair_id']+':'+sid
            prefix=sample['input_ids'][:sample['prefix_tokens']];last_ns=time.time_ns()
            try:
                # Raw cold reference precedes reset, so it cannot pollute the
                # formal target cache. Unique salt and zero-adoption are audited.
                if mode=='NATIVE_RAW':
                    case['stage']='cold';save()
                    cold=native_request(sample['input_ids'],f'qa-{idx}-cold',sample['max_new_tokens'],'qa-cold:'+config['pair_id']+':'+sid)
                    coldrow=await native(short,host,port,directory,'cold',cold,deadline,timeout)
                    ccache=await actual_cache(out,coldrow,min(deadline,time.monotonic()+8))
                    write(directory/'cold-cache.json',ccache)
                    if ccache['adopted_tokens']!={'device':0,'host':0,'storage':0}:raise RuntimeError('cold reference cache not zero')
                # Exact same key as formal seed/target; prove it was cached
                # before reset so a zero-hit after reset is meaningful.
                case['stage']='canary_create';save()
                canary=native_request(prefix,f'qa-{idx}-canary-create',1,case_salt)
                await native(short,host,port,directory,'canary-create',canary,deadline,timeout)
                await wait_idle(out,mode,time.time_ns(),min(deadline,time.monotonic()+30))
                case['stage']='canary_before';save()
                before=native_request(prefix,f'qa-{idx}-canary-before',1,case_salt)
                before_row=await native(short,host,port,directory,'canary-before',before,deadline,timeout)
                before_cache=await actual_cache(out,before_row,min(deadline,time.monotonic()+8))
                write(directory/'canary-before-cache.json',before_cache)
                if sum(before_cache['adopted_tokens'].values())<=0:raise RuntimeError('canary key was never proven cached')
                case['stage']='reset_before_canary';save()
                await reset_once(short,url,out,mode,deadline,ssd_root,directory/'reset-before-canary.json')
                case['stage']='canary_after';save()
                after=native_request(prefix,f'qa-{idx}-canary-after',1,case_salt)
                after_row=await native(short,host,port,directory,'canary-after',after,deadline,timeout)
                after_cache=await actual_cache(out,after_row,min(deadline,time.monotonic()+8))
                write(directory/'canary-after-cache.json',after_cache)
                if after_cache['adopted_tokens']!={'device':0,'host':0,'storage':0}:raise RuntimeError('cleared canary still cached')
                case['stage']='reset_before_case';save()
                await reset_once(short,url,out,mode,deadline,ssd_root,directory/'reset-before-case.json')
            except Exception as exc:
                case.update(status='reset_or_cold_failure',error=f'{type(exc).__name__}: {exc}')
                fatal='isolation not established; remaining cases not dispatched';save();break
            try:
                case['stage']='seed';save()
                seed=native_request(prefix,f'qa-{idx}-seed',1,case_salt)
                await native(short,host,port,directory,'seed',seed,deadline,timeout)
                await wait_idle(out,mode,time.time_ns(),min(deadline,time.monotonic()+30))
                observed=[]
                for j,stage in enumerate(stages):
                    case['stage']=f'pressure_{j}_{stage}';save()
                    pr=await pressure(short,host,port,directory,by_stage[stage],f'qa-{idx}-p{j}',
                        f'qa-pressure:{config["pair_id"]}:{sid}:{j}',deadline,timeout)
                    observed.append((pr,stage))
                assert_expected_pressure(observed,protocol)
                write(directory/'pressure-summary.json',[{'stage':stage,**r} for r,stage in observed])
                await wait_idle(out,mode,time.time_ns(),min(deadline,time.monotonic()+30))
                case['stage']='answer';save()
                rid=f'qa-{idx}-answer';payload=native_request(sample['input_ids'],rid,sample['max_new_tokens'],case_salt)
                identity={'source_trace_id':sid,'source_kind':'longbench_qa','source_outer_idx':idx,'conversation_id':sid,
                          'turn_index':2,'group':'target','expected_rid':rid,'stage':'answer','phase':'target','phase_label':'answer'}
                ready=time.time_ns();short.emit(out,'request_ready',root=sid,ready_wall_ns=ready,**identity)
                sent_ns=None
                def sent():
                    nonlocal sent_ns
                    sent_ns=time.time_ns();short.emit(out,'request_dispatch',ready_wall_ns=ready,client_wait_ns=sent_ns-ready,
                        admission_cap=1,admission_occupancy=1,**identity)
                try:
                    answer=await native(short,host,port,directory,'answer',payload,deadline,timeout,on_sent=sent)
                    end=time.time_ns();case.update(status='success',target_rid=rid,response_sha256=answer['response_sha256'])
                    short.emit(out,'request_terminal',**identity,status='success',http_status=answer['http_status'],server_rid=answer['rid'],
                        ready_wall_ns=ready,request_start_ns=sent_ns or ready,request_end_ns=end,output_budget=sample['max_new_tokens'],
                        usage={'prompt_tokens':answer['prompt_tokens'],'completion_tokens':answer['completion_tokens']},
                        cached_tokens_details=answer['cached_tokens_details'],finish_reasons=[answer['finish_reason']['type']],
                        payload_sha256=answer['request_sha256'],ready_to_first_token_ns=None)
                except Exception as exc:
                    end=time.time_ns();case.update(status='target_failure',target_rid=rid,error=f'{type(exc).__name__}: {exc}')
                    short.emit(out,'request_terminal',**identity,status='error',server_rid=None,ready_wall_ns=ready,
                        request_start_ns=sent_ns or ready,request_end_ns=end,output_budget=sample['max_new_tokens'],
                        payload_sha256=sha_bytes(canonical(payload)),error=case['error'])
            except Exception as exc:
                case.update(status='stage_failure',error=f'{type(exc).__name__}: {exc}')
            save()
    finally:
        control(out,'stop',0,'QA workload ended',1,'stop');save()
    done=fatal is None and all(c['status']=='success' for c in cases.values())
    write(out/'probe-summary.json',{'status':'PASS' if done else 'INCONCLUSIVE','failure':fatal,
        'mode':mode,'cases_expected':len(samples),'cases_success':sum(c['status']=='success' for c in cases.values()),
        'scope':'Execution only; sample-tier adoption, restore identity, gold F1 and coverage require independent audit.'})
    return 0 if done else 2
