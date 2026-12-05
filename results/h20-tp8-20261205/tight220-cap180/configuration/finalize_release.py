"""Derive honest cap180 readiness from actual local/224 CPU/publication receipts."""
from hashlib import sha256
import argparse
import json
from pathlib import Path
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent


def read(p):return json.loads(Path(p).read_text())
def digest(p):return sha256(Path(p).read_bytes()).hexdigest()


def common_pass(record):
    from experiment import validated_inputs
    _,_,profile=validated_inputs()
    if not record or record.get('passed') is not True or record.get('checks_total')!=32:
        return False
    return all(
        record['materialized'][arm]['budget']['ssd_cap_bytes']==180*1024**3
        and record['materialized'][arm]['budget']['host_charged_per_rank']<=profile['host_cap_mib_per_rank']*1024**2
        and record['materialized'][arm]['env']['OSDI_HOST_CAP_MIB']==str(profile['host_cap_mib_per_rank'])
        and record['materialized'][arm]['args'][record['materialized'][arm]['args'].index('--hicache-size')+1]==str(profile['host_pool_arg_gb_per_rank'])
        and [record['materialized'][arm]['env'].get(k) for k in
             ['OSDI_SSD_CAP_GIB','OSDI_SSD_HIGH_GIB','OSDI_SSD_LOW_GIB']]==['180','140','96']
        for arm in ['raw','strong-gg','full','naive'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--require-ready',action='store_true');a=p.parse_args()
    from experiment import validated_inputs
    authorization,_,profile=validated_inputs()
    manifest=read(HERE/'CANDIDATE_MANIFEST.json');manifest_sha=digest(HERE/'CANDIDATE_MANIFEST.json')
    for name,expected in manifest['controller_files'].items():assert digest(HERE/name)==expected,name
    for name,expected in manifest['input_metadata_files'].items():
        assert digest(ROOT/'inputs-v10-tight220-cap180-20261205'/name)==expected,name
    source_manifest=read(ROOT/'SOURCE_V10_FULL_V5_MANIFEST.json')
    local_full_path=ROOT/'full-v5-upgrade/CPU_CONTRACT.json';remote_full_path=ROOT/'full-v5-tight220/CPU_CONTRACT_224.json'
    local_full=read(local_full_path);remote_full=read(remote_full_path)
    full_local=local_full.get('passed') is True and digest(local_full_path)==source_manifest['CPU_contract_sha256']
    full_remote=(remote_full.get('passed') is True and remote_full.get('contract',{}).get('passed') is True
        and remote_full['source_archive_sha256']==source_manifest['archive_sha256']
        and remote_full['script_sha256']==digest(ROOT/'full-v5-upgrade/check_cpu_contract.py'))
    local_path=HERE/'CPU_TIGHT_LOCAL.json';local=read(local_path)
    remote_path=HERE/'CPU_TIGHT_224.json';remote=read(remote_path) if remote_path.exists() else None
    gate_cpu=read(HERE/'CPU_CAP180_GATE.json')
    gate_ok=gate_cpu['passed'] is True and gate_cpu['checks_total']==6 and gate_cpu['gate_module_sha256']==digest(HERE/'cap180_gate.py')
    local_ok=common_pass(local) and gate_ok
    remote_ok=bool(remote and remote.get('passed') is True and common_pass(remote.get('contract')))
    if remote_ok:
        remote_ok=all(remote['contract']['materialized'][arm]['runtime_worker_hashes']==local['materialized'][arm]['runtime_worker_hashes']
                      for arm in ['raw','strong-gg','full','naive'])
    publication_path=HERE/'CANDIDATE_PUBLISHED.json'
    publication=read(publication_path) if publication_path.exists() else None
    published=bool(publication and publication.get('published_before_GPU') is True
        and publication.get('candidate_manifest_sha256')==manifest_sha
        and publication.get('local_CPU_sha256')==digest(local_path)
        and remote_path.exists() and publication.get('CPU224_sha256')==digest(remote_path)
        and publication.get('source_archive_sha256')==source_manifest['archive_sha256']
        and publication.get('code_commit') and publication.get('evidence_commit'))
    release=dict(authorization=authorization,profile=profile,precise_gate_CPU_pass=gate_ok,experiment='tight220-cap180',uniform_capacity=dict(cap=180,high=140,low=96),
        local_Full_CPU_pass=full_local,remote_Full_CPU_pass=full_remote,
        local_tight_CPU_pass=local_ok,remote_tight_CPU_pass=remote_ok,
        source_and_CPU_published_before_GPU=published,
        wire_sha256=manifest['wire_sha256'],Full_source_sha256=source_manifest['archive_sha256'],
        candidate_manifest_sha256=manifest_sha,
        reused_Full_CPU=dict(local=str(local_full_path),local_sha256=digest(local_full_path),
            remote=str(remote_full_path),remote_sha256=digest(remote_full_path),
            reason='Full source and algorithm unchanged; reuse original228 actual-function CPU contracts'),
        source_publication=publication,epoch=time.time(),GPU_started=False)
    flags=['local_Full_CPU_pass','remote_Full_CPU_pass','local_tight_CPU_pass','remote_tight_CPU_pass','source_and_CPU_published_before_GPU']
    release['ready']=all(release[k] for k in flags);release['pending']=[k for k in flags if not release[k]]
    target=HERE/'CPU_RELEASE_READY.json';tmp=target.with_suffix('.json.incoming')
    tmp.write_text(json.dumps(release,ensure_ascii=False,indent=2)+'\n');tmp.replace(target)
    print(json.dumps(dict(ready=release['ready'],pending=release['pending'],path=str(target))))
    return 0 if release['ready'] or not a.require_ready else 2


if __name__=='__main__':raise SystemExit(main())
