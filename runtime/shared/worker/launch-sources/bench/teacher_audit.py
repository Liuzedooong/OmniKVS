#!/usr/bin/env python3
"""Candidate offline audit for quality-teacher-workload; not yet integrated."""
import hashlib
import json
import math
from pathlib import Path


def canonical(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def prompt_spec(payload):
    return {k:v for k,v in payload.items() if k not in ('rid','cache_salt','stream','stream_options','return_token_ids','return_prompt_token_ids','logprobs','top_logprobs')}


ALIGNMENT_MAX_ABS_NLL_DELTA = 0.01  # Predeclared numerical reproducibility control, not a quality threshold.

def verify_score(score, ref, offset, response_path, request_path, http_path, expected_salt=None):
    ids=ref['prompt_ids']+ref['continuation_ids']; p=len(ref['prompt_ids']); start=p+offset
    raw=Path(response_path).read_bytes(); response=json.loads(raw); meta=response.get('meta_info') or {}
    request=load(request_path); http=load(http_path)
    if http != {'status':200,'rid':score['rid'],'path':'/generate'} or request.get('rid')!=score['rid'] or request.get('input_ids')!=ids or request.get('logprob_start_len')!=start or request.get('return_logprob') is not True or request.get('sampling_params')!={'max_new_tokens':0,'temperature':0} or request.get('stream') is not False or request.get('cache_salt')!=expected_salt or sha(canonical(request))!=score['request_sha256']:
        raise ValueError('scoring request, salt or HTTP proof mismatch')
    rows=score['input_token_logprobs']; lps=score['continuation_logprobs']
    if sha(raw)!=score['response_sha256'] or meta.get('id')!=score['rid'] or meta.get('prompt_tokens')!=len(ids) or meta.get('completion_tokens')!=0 or score['completion_tokens']!=0 or meta.get('input_token_logprobs')!=rows:
        raise ValueError('score raw response does not match summary')
    if score['prompt_ids_sha256']!=sha(canonical(ref['prompt_ids'])) or score['continuation_ids_sha256']!=sha(canonical(ref['continuation_ids'])) or score['input_ids_sha256']!=sha(canonical(ids)):
        raise ValueError('fixed token ID hash mismatch')
    if score['logprob_start_len']!=start or len(rows)!=len(ids)-start or len(lps)!=len(ref['continuation_ids']):raise ValueError('score range mismatch')
    if any(not isinstance(x,list) or len(x)<2 or x[1]!=y for x,y in zip(rows,ids[start:])):raise ValueError('score ID mismatch')
    if rows[0][0] is not None or any(type(x[0]) not in (int,float) or not math.isfinite(x[0]) for x in rows[1:]):raise ValueError('bad logprob sentinel')
    if lps!=[x[0] for x in rows[p-start:]]:raise ValueError('score value mismatch')
    return True


def compare(a,b,skip=0):
    left=a['continuation_logprobs'][skip:];right=b['continuation_logprobs'][skip:]
    if not left or len(left)!=len(right) or any(type(v) not in (float,int) or not math.isfinite(v) for v in left+right):raise ValueError('invalid aligned scores')
    d=[y-x for x,y in zip(left,right)];ordered=sorted(d)
    return {'tokens':len(d),'mean_nll_delta':sum(d)/len(d),'median_nll_delta':ordered[round((len(d)-1)*.5)],
            'p95_nll_delta':ordered[round((len(d)-1)*.95)],'max_abs_nll_delta':max(map(abs,d)),
            'per_token_nll_delta':d}


def audit(raw,gg):
    from metrics import audit_run,cache_evidence
    raw,gg=Path(raw),Path(gg)
    doc={'schema':'osdi_teacher_audit_v1','status':'INCONCLUSIVE','checks':{},
         'scope':'Fixed continuation token IDs; single intended restore. Not a task-accuracy benchmark or a repeated-restore result.',
         'threshold':'No task-quality equivalence threshold is defined. Report paired per-token NLL differences and raw control.'}
    try:
        rp,gp=load(raw/'teacher-plan.json'),load(gg/'teacher-plan.json')
        ref,gr=load(raw/'teacher-reference.json'),load(gg/'teacher-reference.json')
        rs,gs=load(raw/'teacher-target-score.json'),load(gg/'teacher-target-score.json')
        c1,c0=load(raw/'teacher-cold-score-1.json'),load(raw/'teacher-cold-score-0.json')
        rm,gm=load(raw/'manifest.json'),load(gg/'manifest.json');ra,ga=audit_run(raw),audit_run(gg)
        pair=rp['pair_id']
        for score,offset,folder,stem,salt in ((rs,-1,raw,'target',None),(gs,-1,gg,'target',None),(c1,-1,raw,'cold-1','teacher-cold:'+pair+':-1'),(c0,0,raw,'cold-0','teacher-cold:'+pair+':0')):
            suffix=stem.replace('cold-','')
            response=folder/('teacher-target-response.json' if stem=='target' else 'teacher-cold-response-'+suffix+'.json')
            request=folder/('teacher-target-request.json' if stem=='target' else 'teacher-cold-request-'+suffix+'.json')
            http=folder/('teacher-target-http.json' if stem=='target' else 'teacher-cold-http-'+suffix+'.json')
            verify_score(score,ref,offset,response,request,http,salt)
        reference_raw=(raw/'teacher-reference-response.json').read_bytes(); reference_response=json.loads(reference_raw)
        reference_request=load(raw/'teacher-reference-request.json');reference_http=load(raw/'teacher-reference-http.json')
        if reference_http != {'status':200,'rid':ref['rid'],'path':'/v1/chat/completions'} or reference_request.get('rid')!=ref['rid'] or reference_request.get('cache_salt')!='teacher-ref:'+pair or reference_request.get('return_token_ids') is not True or reference_request.get('stream') is not False or sha(canonical(prompt_spec(reference_request)))!=ref['prompt_spec_sha256']:
            raise ValueError('reference request or HTTP proof mismatch')
        if sha(reference_raw)!=ref['response_sha256'] or reference_response['id']!=ref['rid'] or len(reference_response['choices'])!=1 or reference_response['choices'][0]['prompt_token_ids']!=ref['prompt_ids'] or reference_response['choices'][0]['response_token_ids']!=ref['continuation_ids'] or reference_response['choices'][0].get('finish_reason')!='length' or reference_response.get('usage',{}).get('prompt_tokens')!=len(ref['prompt_ids']) or reference_response.get('usage',{}).get('completion_tokens')!=len(ref['continuation_ids']) or len(ref['continuation_ids'])!=reference_request.get('max_tokens'):
            raise ValueError('raw reference response does not match actual IDs')
        telemetry=[json.loads(x) for x in (raw/'rev16-metrics.jsonl').read_text().splitlines() if x.strip()]
        def cold(score):
            return cache_evidence(score['rid'],{'cached_tokens_details':score.get('cached_tokens_details')},telemetry,[])
        reference_cache=cold(ref); c1cache=cold(c1);c0cache=cold(c0)
        def target(audit,rid):
            rows=[r for r in audit['requests'] if r['rid']==rid and r['fixed_target']]
            return rows[0] if len(rows)==1 else None
        rt,gt=target(ra,rs['rid']),target(ga,gs['rid'])
        tier={'host':'host','ssd':'storage'}[load(gg/'workload-plan.json')['config']['coverage_tier']]
        tc=(gt or {}).get('cache',{});adopt=tc.get('adopted_tokens')
        zero={'device':0,'host':0,'storage':0};p=len(ref['prompt_ids'])
        boundary=compare(c0,c1,skip=1)
        def ssd_safety(path):
            events=[json.loads(line) for line in (path/'rev18-ssd.jsonl').read_text().splitlines() if line.strip()]
            measures=[x for x in events if x.get('event')=='rev18_ssd_measure']
            bad={'rev18_ssd_breach','rev18_ssd_measurement_error','rev18_ssd_cleaner_deleted'}
            return bool(measures and not any(x.get('event') in bad for x in events) and all(type(x.get('allocated_bytes')) is int and type(x.get('high_bytes')) is int and x['allocated_bytes']<x['high_bytes'] for x in measures))
        shared_fields=('host_total_mb','hbm_tokens','context_length','mamba_cache','max_running','raw_pool_mb','restore_mb')
        checks={'valid_execution':rp['mode']==ra['mode']=='NATIVE_RAW' and gp['mode']==ga['mode']=='GG' and ra['execution_validity']['status']==ga['execution_validity']['status']=='PASS',
                'same_pair_input_model_and_sources':rp['pair_id']==gp['pair_id']==ref['pair_id'] and rp['input_sha256']==gp['input_sha256']==ref['input_sha256'] and rp['source_payload_sha256']==gp['source_payload_sha256']==ref['source_payload_sha256'] and rp['prompt_spec_sha256']==gp['prompt_spec_sha256']==ref['prompt_spec_sha256'] and ref==gr and rm['image']==gm['image'] and rm['model']==gm['model'] and rm['bundle']==gm['bundle'] and rm['source_sha256']==gm['source_sha256'],
                'same_declared_shared_resources':all(k in rm['config'] and k in gm['config'] and rm['config'][k]==gm['config'][k] for k in shared_fields),
                'reference_and_both_cold_scores_zero_cache':all(x['adopted_tokens']==zero for x in (reference_cache,c1cache,c0cache)),
                'reference_continuation_at_least_128':len(ref['continuation_ids'])>=128,
                'target_success':bool(gt and gt['status']=='success' and rt and rt['status']=='success'),
                'cold_boundary_alignment_control':boundary['max_abs_nll_delta']<=ALIGNMENT_MAX_ABS_NLL_DELTA,
                'ssd_sampled_below_cleaner_and_no_deletions':ssd_safety(raw) and ssd_safety(gg),
                'gg_expected_tier_adopted':bool(adopt and adopt.get(tier,0)>0),
                'gg_restore_identity_verified':tc.get('restore_identity_verified') is True,
                'adopted_boundary_before_continuation':bool(adopt is not None and sum(adopt.values())<=p-1)}
        doc.update(checks=checks,expected_tier=tier,gg_cache=tc,raw_cache=(rt or {}).get('cache'),
                   reference_cache=reference_cache,cold_p_minus_1_cache=c1cache,cold_p_cache=c0cache,
                   cold_boundary_repeat_nll_delta=boundary,alignment_control_max_abs_nll_delta=ALIGNMENT_MAX_ABS_NLL_DELTA,raw_vs_cold=compare(rs,c1),gg_vs_cold=compare(gs,c1),
                   token_identity={'prompt_ids_sha256':ref['prompt_ids_sha256'],'continuation_ids_sha256':ref['continuation_ids_sha256'],'n':len(ref['continuation_ids'])})
        if all(checks.values()):doc['status']='MEASURED'
    except (OSError,ValueError,KeyError,TypeError) as exc:doc['error']=f'{type(exc).__name__}: {exc}'
    return doc

if __name__=='__main__':
    import argparse,sys
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('gg',type=Path)
    args=p.parse_args();result=audit(args.raw,args.gg)
    print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False));sys.exit(0 if result['status']=='MEASURED' else 2)
