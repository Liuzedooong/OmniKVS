"""Independent offline LongBench QA + true tier-adoption coverage audit."""
import json
from pathlib import Path
import statistics
from qa_core import canonical,sha_bytes,sha_file,load_samples,snapshot_valid,official_qa_score,max_gold_score
from qa_workload import native_request,parse_native


def load(p):return json.loads(Path(p).read_text())


def read_native(directory,stem,expected):
    request=load(directory/(stem+'-request.json'));http=load(directory/(stem+'-http.json'))
    raw=(directory/(stem+'-response.json')).read_bytes()
    if request!=expected or http.get('rid')!=expected['rid'] or http.get('path')!='/generate' or http.get('received') is not True or http.get('error') is not None or http.get('parse_error'):raise ValueError('native request mismatch '+stem)
    if not all(type(http.get(k)) is int for k in ('start_ns','sent_ns','end_ns')) or not http['start_ns']<=http['sent_ns']<=http['end_ns']:
        raise ValueError('native request timestamp mismatch '+stem)
    return parse_native(http['status'],raw,request),http


def read_pressure(directory,stage,index,pair,sid,short_payload,expected_tokens):
    rid=f'qa-{index}-p{stage[0]}';source_stage=stage[1]
    stem='pressure-'+rid;request=load(directory/(stem+'-request.json'));http=load(directory/(stem+'-http.json'))
    expected={**short_payload,'rid':rid,'cache_salt':f'qa-pressure:{pair}:{sid}:{stage[0]}'}
    if request!=expected or http.get('rid')!=rid or http.get('path')!='/v1/chat/completions' or http.get('status')!=200 or http.get('received') is not True or http.get('error') is not None or http.get('parse_error'):
        raise ValueError('pressure request mismatch')
    if not all(type(http.get(k)) is int for k in ('start_ns','sent_ns','end_ns')) or not http['start_ns']<=http['sent_ns']<=http['end_ns']:
        raise ValueError('pressure timestamps invalid')
    ids=set();usage=None;finish=[];done=False
    for line in (directory/(stem+'-response.sse')).read_text().splitlines():
        if not line.startswith('data:'):continue
        value=line[5:].strip()
        if value=='[DONE]':done=True;continue
        e=json.loads(value)
        if e.get('id'):ids.add(e['id'])
        if isinstance(e.get('usage'),dict):usage=e['usage']
        finish.extend(x['finish_reason'] for x in e.get('choices',[]) if x.get('finish_reason'))
    count=(usage or {}).get('completion_tokens');budget=request['max_tokens']
    if not(done and ids=={rid} and (usage or {}).get('prompt_tokens')==expected_tokens and type(count) is int and 0<count<=budget and (finish==['stop'] or finish==['length'] and count==budget)):
        raise ValueError('pressure response or token geometry invalid '+source_stage)
    return http


def reset_proven(path,trace):
    d=load(path)
    if d.get('status')!='PASS' or d.get('scan1',{}).get('file_count')!=0 or d.get('scan2',{}).get('file_count')!=0:
        raise ValueError('reset not fully proven')
    mount=d.get('mount') or {};cache=str(Path(mount.get('mount_source',''))/'cache')
    if mount.get('mount_destination')!='/ssd' or mount.get('backend')!='POSIX' or mount.get('storage_dir')!='/ssd/cache' or d['scan1'].get('path')!=cache or d['scan2'].get('path')!=cache:
        raise ValueError('reset mount evidence mismatch')
    for name,kind in (('flush_observer','qa_flush_observed'),('clear_observer','qa_storage_clear_observed')):
        e=d[name]
        if not snapshot_valid(e,kind) or e not in trace:raise ValueError('reset observer evidence missing')
    if d['flush_http']['status']!=200 or d['clear_http']['status']!=200:raise ValueError('reset HTTP failure')
    if any(d[k].get('status')!='PASS' for k in ('pre_drain','post_flush_drain','post_clear_drain')):raise ValueError('joint drain missing')
    if not d['started_wall_ns']<=d['flush_http']['start_ns']<=d['flush_observer']['wall_ns']<=d['clear_http']['start_ns']<=d['clear_observer']['wall_ns']<=d['completed_wall_ns']:
        raise ValueError('reset event ordering failure')
    return d


def coverage_decision(cases,protocol,pilot=False):
    eligible=[x for x in cases if x.get('qualified_restore') is True]
    counts={task:sum(x['dataset']==task for x in eligible) for task in ('hotpotqa','qasper')}
    threshold=protocol['min_full_tier_coverage']
    passed=(len(eligible)==2 and counts=={'hotpotqa':1,'qasper':1}) if pilot else (len(eligible)>=threshold['total'] and counts['hotpotqa']>=threshold['hotpotqa'] and counts['qasper']>=threshold['qasper'])
    return {'qualifying':len(eligible),'planned':len(cases),'by_task':counts,
            'rule':protocol['pilot_rule'] if pilot else threshold,'pass':passed}


def audit(raw,gg,samples_path,manifest_path,protocol_path,metric_path,pilot=False):
    from metrics import audit_run,cache_evidence
    raw,gg=Path(raw),Path(gg)
    result={'schema':'osdi_longbench_qa_audit_v1','status':'INCONCLUSIVE','pilot':pilot,
            'scope':'Fixed LongBench examples, actual tier restoration and official QA F1; no equivalence or performance claim.',
            'checks':{},'cases':[]}
    try:
        samples,protocol=load_samples(samples_path,manifest_path,protocol_path,pilot=pilot)
        result['cases']=[{'id':s['id'],'dataset':s['dataset'],'raw_status':'unknown','gg_status':'unknown','qualified_restore':False} for s in samples]
        score=official_qa_score(metric_path);source=load(gg/'workload-plan.json')['config'];
        tier=source['coverage_tier'];pair=source['pair_id'];stages=protocol['pressure'][tier]
        rawplan=load(raw/'workload-plan.json')['config'];
        rm,gm=load(raw/'manifest.json'),load(gg/'manifest.json');ra,ga=audit_run(raw),audit_run(gg)
        qa_root=Path(source['qa_root']).resolve()
        for cfg_key,actual in (('qa_inputs',samples_path),('qa_manifest',manifest_path),('qa_protocol',protocol_path)):
            declared=(qa_root/source[cfg_key]).resolve(strict=True);declared.relative_to(qa_root)
            if declared!=Path(actual).resolve(strict=True):raise ValueError('QA input path mismatch: '+cfg_key)
        if sha_file(protocol_path)!=source['qa_protocol_sha256']:raise ValueError('QA protocol SHA mismatch')
        short_path=qa_root/source['inputs']
        if sha_file(short_path)!=protocol['short_inputs_sha256']:raise ValueError('pressure source SHA mismatch')
        pressure_by_stage={r['stage']:r['payload'] for r in load(short_path)['items']}
        raw_cases={r['id']:r for r in load(raw/'qa-cases.json')['cases']};gg_cases={r['id']:r for r in load(gg/'qa-cases.json')['cases']}
        traces={};telemetry={};result['trace_errors']={}
        for label,path in [('raw',raw),('gg',gg)]:
            for destination,name in ((traces,'qa-reset-trace.jsonl'),(telemetry,'rev16-metrics.jsonl')):
                try:destination[label]=[json.loads(x) for x in (path/name).read_text().splitlines() if x]
                except (OSError,ValueError) as exc:
                    destination[label]=[];result['trace_errors'][label+'/'+name]=f'{type(exc).__name__}: {exc}'
        def cache(label,row):return cache_evidence(row['rid'],{'cached_tokens_details':row.get('cached_tokens_details')},telemetry[label],[])
        def target(audit,id):
            matches=[r for r in audit['requests'] if r['root']==id and r['fixed_target']]
            return matches[0] if len(matches)==1 else None
        same_sources=(rm['image']==gm['image'] and rm['model']==gm['model'] and rm['bundle']==gm['bundle'] and rm['source_sha256']==gm['source_sha256'])
        shared=('host_total_mb','hbm_tokens','context_length','mamba_cache','max_running','raw_pool_mb','restore_mb','checkpoint_policy','restore_policy','restore_effective_sha')
        same_resources=all(k in rm['config'] and k in gm['config'] and rm['config'][k]==gm['config'][k] for k in shared)
        result['checks']={'same_model_bundle_sources_and_pair':same_sources and rawplan['pair_id']==pair,
            'same_shared_resources_and_policies':same_resources and rm['checkpoint']==gm['checkpoint'] and rm['restore']==gm['restore'],
            'run_execution_valid':ra['mode']=='NATIVE_RAW' and ga['mode']=='GG' and ra['execution_validity']['status']==ga['execution_validity']['status']=='PASS',
            'same_declared_cohort':rawplan==source and rawplan['qa_pilot'] is pilot and source['qa_pilot'] is pilot and len(raw_cases)==len(gg_cases)==len(samples) and set(raw_cases)==set(gg_cases)=={s['id'] for s in samples}}
        zero={'device':0,'host':0,'storage':0};tier_key={'host':'host','ssd':'storage'}[tier]
        for index,sample in enumerate(samples):
            sid=sample['id'];boundary=sample['prefix_tokens']-1
            out={'id':sid,'dataset':sample['dataset'],'raw_status':raw_cases.get(sid,{}).get('status','not_dispatched'),
                 'gg_status':gg_cases.get(sid,{}).get('status','not_dispatched'),'qualified_restore':False,
                 'expected_prefix_boundary':boundary,'errors':{}}
            salt='qa-case:'+pair+':'+sid;prefix=sample['input_ids'][:sample['prefix_tokens']]
            dirs={label:path/'qa'/f'{index:02d}-{sid}' for label,path in [('raw',raw),('gg',gg)]}
            # Structural score validity is independent from reset/coverage; retain
            # each available official score even when another stage is missing.
            scored={}
            requests=[('raw_cold','raw','cold',native_request(sample['input_ids'],f'qa-{index}-cold',sample['max_new_tokens'],'qa-cold:'+pair+':'+sid)),
                      ('raw_revisit','raw','answer',native_request(sample['input_ids'],f'qa-{index}-answer',sample['max_new_tokens'],salt)),
                      ('gg_revisit','gg','answer',native_request(sample['input_ids'],f'qa-{index}-answer',sample['max_new_tokens'],salt))]
            for name,label,stem,request in requests:
                try:
                    answer,http=read_native(dirs[label],stem,request)
                    value=max_gold_score(score,answer['text'],sample['answers'])
                    scored[name]=(answer,http,value);out[name+'_f1']=value
                    out[name+'_response_sha256']=answer['response_sha256'];out[name+'_score_valid']=True
                except (OSError,ValueError,KeyError,TypeError) as exc:
                    out[name+'_score_valid']=False;out['errors'][name]=f'{type(exc).__name__}: {exc}'
            if 'raw_cold' in scored and 'gg_revisit' in scored:
                out['paired_f1_delta']=scored['gg_revisit'][2]-scored['raw_cold'][2]
            if 'raw_cold' in scored:
                try:
                    cold_cache=cache('raw',scored['raw_cold'][0]);out['raw_cold_cache']=cold_cache
                    out['raw_cold_zero_proven']=cold_cache['adopted_tokens']==zero
                except (OSError,ValueError,KeyError,TypeError) as exc:
                    out['raw_cold_zero_proven']=False;out['errors']['raw_cold_cache']=f'{type(exc).__name__}: {exc}'
            try:
                evidence={}
                for label,path in [('raw',raw),('gg',gg)]:
                    directory=dirs[label];canary=[]
                    for stem in ('canary-create','canary-before','canary-after','seed'):
                        rid=f'qa-{index}-{stem}';canary.append(read_native(directory,stem,native_request(prefix,rid,1,salt)))
                    before_cache=cache(label,canary[1][0]);after_cache=cache(label,canary[2][0])
                    if before_cache['adopted_tokens'] is None or sum(before_cache['adopted_tokens'].values())<=0 or after_cache['adopted_tokens']!=zero:
                        raise ValueError('canary cannot prove old key invalidation')
                    reset1=reset_proven(directory/'reset-before-canary.json',traces[label]);reset2=reset_proven(directory/'reset-before-case.json',traces[label])
                    phttp=[]
                    for j,stage in enumerate(stages):
                        phttp.append(read_pressure(directory,(j,stage),index,pair,sid,pressure_by_stage[stage],protocol['pressure']['historical_input_tokens'][stage]))
                    answer,answer_http=read_native(directory,'answer',native_request(sample['input_ids'],f'qa-{index}-answer',sample['max_new_tokens'],salt))
                    if not(canary[0][1]['end_ns']<=canary[1][1]['start_ns']<=canary[1][1]['end_ns']<=reset1['started_wall_ns']<=reset1['completed_wall_ns']<=canary[2][1]['start_ns']<=canary[2][1]['end_ns']<=reset2['started_wall_ns']<=reset2['completed_wall_ns']<=canary[3][1]['start_ns']<=canary[3][1]['end_ns']<=phttp[0]['start_ns'] and all(x['end_ns']<=y['start_ns'] for x,y in zip(phttp,phttp[1:])) and phttp[-1]['end_ns']<=answer_http['start_ns']):
                        raise ValueError('case/reset/pressure/target order invalid')
                    evidence[label]={'before':before_cache,'after':after_cache,'answer':answer,'answer_http':answer_http,
                                     'canary_create_http':canary[0][1]}
                cold,cold_http,_=scored['raw_cold']
                if not out.get('raw_cold_zero_proven'):raise ValueError('raw cold reference not zero-cache')
                if cold_http['end_ns']>evidence['raw']['canary_create_http']['start_ns']:
                    raise ValueError('raw cold reference did not precede isolation reset')
                rt,gt=target(ra,sid),target(ga,sid);tc=(gt or {}).get('cache',{});adopt=tc.get('adopted_tokens')
                out.update(gg_cache=tc,raw_cache=(rt or {}).get('cache'))
                if adopt is not None:
                    total=sum(adopt.values());out['gg_adopted_total']=total;out['gg_restore_fraction_of_seed_boundary']=total/boundary
                    if total>boundary:raise ValueError('adopted prefix exceeds frozen seed boundary')
                qualified=bool(gt and gt['status']=='success' and gt.get('rid')==f'qa-{index}-answer' and
                    gt.get('payload_sha256')==evidence['gg']['answer']['request_sha256'] and adopt and
                    adopt.get(tier_key,0)>0 and tc.get('restore_identity_verified') is True)
                out['qualified_restore']=qualified
            except (OSError,ValueError,KeyError,TypeError,ZeroDivisionError) as exc:
                out['errors']['restore_or_isolation']=f'{type(exc).__name__}: {exc}'
            result['cases'][index]=out
        result['coverage']=coverage_decision(result['cases'],protocol,pilot)
        coverage=result['coverage']['pass']
        result['task_f1']={}
        for task in ('hotpotqa','qasper'):
            planned=[x for x in result['cases'] if x['dataset']==task];matched=[x for x in planned if 'paired_f1_delta' in x];restored=[x for x in matched if x['qualified_restore']]
            result['task_f1'][task]={'planned':len(planned),'paired_scored':len(matched),'restored_scored':len(restored)}
            for key in ('raw_cold','raw_revisit','gg_revisit'):
                values=[x[key+'_f1'] for x in planned if x.get(key+'_score_valid') is True]
                result['task_f1'][task][key]={'count':len(values),'mean_f1':statistics.mean(values) if values else None}
            result['task_f1'][task]['raw_cold_zero_proven_count']=sum(x.get('raw_cold_zero_proven') is True for x in planned)
            zero_proven=[x for x in matched if x.get('raw_cold_zero_proven') is True]
            result['task_f1'][task]['paired_structural_mean_gg_minus_raw_reference']=statistics.mean(x['paired_f1_delta'] for x in matched) if matched else None
            result['task_f1'][task]['paired_zero_cache_proven_count']=len(zero_proven)
            result['task_f1'][task]['paired_zero_cache_proven_mean_gg_minus_raw_cold']=statistics.mean(x['paired_f1_delta'] for x in zero_proven) if zero_proven else None
            result['task_f1'][task]['restored_mean_gg_minus_raw_cold']=statistics.mean(x['paired_f1_delta'] for x in restored) if restored else None
        result['checks']['coverage']=coverage
        result['status']=('PILOT_QUALIFIED' if pilot else 'COVERAGE_QUALIFIED') if all(result['checks'].values()) else 'INCONCLUSIVE'
    except (OSError,ValueError,KeyError,TypeError) as exc:result['error']=f'{type(exc).__name__}: {exc}'
    return result
