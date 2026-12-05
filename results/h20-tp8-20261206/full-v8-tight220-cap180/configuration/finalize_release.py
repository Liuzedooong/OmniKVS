"""Honest CPU/publication barrier; no launch and no fabricated publication."""
import argparse
import json
import time
from experiment import HERE,INPUTS,validated_inputs,read,digest


def common_pass(r):
    if not r or r.get('passed') is not True or r.get('checks_total')!=len(r.get('checks',[])) or not r.get('checks') or not all(x.get('passed') is True for x in r['checks']):return False
    return all(r['materialized'][a]['budget']['ssd_cap_bytes']==180*2**30
        and r['materialized'][a]['budget']['host_charged_per_rank']<=10240*2**20
        and r['materialized'][a]['env']['OSDI_HOST_CAP_MIB']=='10240'
        and r['materialized'][a]['args'][r['materialized'][a]['args'].index('--hicache-size')+1]=='8'
        and [r['materialized'][a]['env'][k] for k in ['OSDI_SSD_CAP_GIB','OSDI_SSD_HIGH_GIB','OSDI_SSD_LOW_GIB']]==['180','140','96']
        and r['materialized'][a]['env']['OSDI_PREFETCH_TIMING']==('late' if a in {'raw','full'} else 'early')
        for a in ['raw','strong-gg','full','naive'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--require-ready',action='store_true');a=parser.parse_args()
    auth,_,profile=validated_inputs();manifest=read(HERE/'CANDIDATE_MANIFEST.json');manifest_sha=digest(HERE/'CANDIDATE_MANIFEST.json')
    for n,h in manifest['controller_files'].items():assert digest(HERE/n)==h,n
    for n,h in manifest['input_metadata_files'].items():assert digest(INPUTS/n)==h,n
    for n,h in manifest['CPU_receipts'].items():assert digest(HERE/n)==h,n
    source=read(HERE.parent/'SOURCE_V13_FULL_V8_MANIFEST.json')
    local=read(HERE/'CPU_CONTRACT.json');remote=read(HERE/'CPU_CONTRACT_224.json') if (HERE/'CPU_CONTRACT_224.json').exists() else {}
    local_full=local.get('passed') is True and digest(HERE/'CPU_CONTRACT.json')==source['CPU_contract_sha256']
    remote_full=bool(remote.get('passed') is True and remote.get('contract',{}).get('passed') is True
        and remote['source_archive_sha256']==source['archive_sha256']
        and remote['script_sha256']==digest(HERE/'check_cpu_contract.py')
        and remote['contract']['source_files']==local['source_files']
        and remote['contract']['check_count']==local['check_count']
        and remote['helper_script_sha256']==digest(HERE/'check_deterministic_budget.py')
        and remote['scheduling_helper_sha256']==digest(HERE/'check_scheduler_v8.py'))
    tight=read(HERE/'CPU_TIGHT_LOCAL.json');r_tight=read(HERE/'CPU_TIGHT_224.json') if (HERE/'CPU_TIGHT_224.json').exists() else {}
    gate=read(HERE/'CPU_CAP180_GATE.json');entry=read(HERE/'CPU_ENTRY_CONTRACT.json')
    gate_ok=gate['passed'] is True and gate['checks_total']==6 and gate['gate_module_sha256']==digest(HERE/'cap180_gate.py')
    local_ok=common_pass(tight) and gate_ok and entry['passed'] is True
    remote_ok=bool(r_tight.get('passed') is True and common_pass(r_tight.get('contract'))
        and all(r_tight['contract']['materialized'][arm]['runtime_worker_hashes']==tight['materialized'][arm]['runtime_worker_hashes']
                for arm in ['raw','strong-gg','full','naive']))
    pubpath=HERE/'CANDIDATE_PUBLISHED.json';pub=read(pubpath) if pubpath.exists() else None
    published=bool(pub and pub.get('published_before_GPU') is True
        and pub.get('candidate_manifest_sha256')==manifest_sha
        and pub.get('local_CPU_sha256')==digest(HERE/'CPU_TIGHT_LOCAL.json')
        and pub.get('CPU224_sha256')==digest(HERE/'CPU_TIGHT_224.json')
        and pub.get('focused_CPU224_sha256')==digest(HERE/'CPU_CONTRACT_224.json')
        and pub.get('source_archive_sha256')==source['archive_sha256']
        and pub.get('code_commit') and pub.get('evidence_commit'))
    result=dict(authorization=auth,profile=profile,experiment='full-v8-tight220-cap180',uniform_capacity=dict(cap=180,high=140,low=96),
        local_Full_CPU_pass=local_full,remote_Full_CPU_pass=remote_full,local_tight_CPU_pass=local_ok,remote_tight_CPU_pass=remote_ok,
        precise_gate_CPU_pass=gate_ok,source_and_CPU_published_before_GPU=published,wire_sha256=manifest['wire_sha256'],
        Full_source_sha256=source['archive_sha256'],candidate_manifest_sha256=manifest_sha,source_publication=pub,
        unchanged_function_reuse=manifest['unchanged_function_reuse'],epoch=time.time(),GPU_started=False)
    flags=['local_Full_CPU_pass','remote_Full_CPU_pass','local_tight_CPU_pass','remote_tight_CPU_pass','source_and_CPU_published_before_GPU']
    result['ready']=all(result[k] for k in flags);result['pending']=[k for k in flags if not result[k]]
    target=HERE/'CPU_RELEASE_READY.json';temp=target.with_suffix('.incoming');temp.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');temp.replace(target)
    print(json.dumps(dict(ready=result['ready'],pending=result['pending'],path=str(target))))
    return 0 if result['ready'] or not a.require_ready else 2


if __name__=='__main__':raise SystemExit(main())
