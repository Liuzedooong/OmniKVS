"""Freeze new dispatch metadata, reusing unchanged runtime CPU proof receipts."""
import json,time
from experiment import HERE,ROOT,INPUTS,BASELINE_SHA,validated_inputs,read,digest
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def main():
    auth,freeze,profile=validated_inputs()
    prior=ROOT/'full-v9-tight220-cap180'
    previous_manifest=read(prior/'CANDIDATE_MANIFEST.json')
    published=read(prior/'CANDIDATE_PUBLISHED.json')
    local=read(prior/'CPU_TIGHT_LOCAL.json');remote=read(prior/'CPU_TIGHT_224.json')
    assert local['passed'] and remote['passed'] and remote['contract']['passed']
    assert published['published_before_GPU'] is True
    assert published['candidate_manifest_sha256']==digest(prior/'CANDIDATE_MANIFEST.json')
    assert previous_manifest['source_archives']['baseline']==BASELINE_SHA
    assert digest(prior/'CPU_TIGHT_LOCAL.json')==previous_manifest['CPU_receipts']['CPU_TIGHT_LOCAL.json']==published['local_CPU_sha256']
    assert digest(prior/'CPU_TIGHT_224.json')==published['CPU224_sha256']
    for arm in ['naive','raw']:
        left=local['materialized'][arm];right=remote['contract']['materialized'][arm]
        assert left['runtime_worker_hashes']==right['runtime_worker_hashes']
        assert left['env']['OSDI_HOST_CAP_MIB']=='10240'
        assert [left['env'][k] for k in ['OSDI_SSD_CAP_GIB','OSDI_SSD_HIGH_GIB','OSDI_SSD_LOW_GIB']]==['180','140','96']
    reference=dict(local_CPU_proof=str(prior/'CPU_TIGHT_LOCAL.json'),local_sha256=digest(prior/'CPU_TIGHT_LOCAL.json'),
        actual_224_CPU_proof=str(prior/'CPU_TIGHT_224.json'),actual_224_sha256=digest(prior/'CPU_TIGHT_224.json'),
        original_checks=local['checks_total'],new_CPU_runs=0,baseline_runtime_unchanged=True,
        baseline_source_archive_sha256=BASELINE_SHA,
        publication_proof=str(prior/'CANDIDATE_PUBLISHED.json'),publication_sha256=digest(prior/'CANDIDATE_PUBLISHED.json'),
        publication_commit=published['evidence_commit'],candidate_manifest_sha256=published['candidate_manifest_sha256'],
        per_arm_worker_hashes={a:local['materialized'][a]['runtime_worker_hashes'] for a in ['naive','raw']})
    write(HERE/'REUSED_CPU_PROOFS.json',reference)
    controller={p.name:digest(p) for p in sorted(HERE.glob('*.py'))}
    locked={}
    for label,folder in [('full-v9',ROOT/'full-v9-tight220-cap180/arms/full-v9'),('strong-gg',ROOT/'full-v5-tight220-cap180/arms/strong-gg')]:
        locked[label]=dict(folder=str(folder),files={name:digest(folder/name) for name in
            ['analysis/GATE_RESULT.json','analysis/DELIVERY_RESULT.json','LIGHTWEIGHT_PUBLISHED.json','DATA_PUBLISHED.json']})
    manifest=dict(epoch=time.time(),controller_files=controller,authority=auth,locked=locked,
        baseline_runtime_source_modified=False,reused_CPU_proofs_sha256=digest(HERE/'REUSED_CPU_PROOFS.json'),
        workload_sha256=freeze['wire_sha256'],profile_sha256=freeze['profile_sha256'],capacity_sha256=freeze['capacity_sha256'])
    assert not (HERE/'CANDIDATE_MANIFEST.json').exists(),'Dispatch metadata already frozen; preserve the existing binding'
    write(HERE/'CANDIDATE_MANIFEST.json',manifest)
    release=dict(ready=True,authorization=auth,wire_sha256=freeze['wire_sha256'],uniform_capacity=dict(cap=180,high=140,low=96),
        profile=profile,reused_original_baseline_runtime_CPU_proofs=True,CPU_proofs=reference,
        baseline_source_archive_sha256=BASELINE_SHA,candidate_manifest_sha256=digest(HERE/'CANDIDATE_MANIFEST.json'),
        no_new_CPU_or_GPU_checks=True,analysis_commit=auth['analysis_source_commit'])
    write(HERE/'CPU_RELEASE_READY.json',release)
    print(json.dumps(dict(ready=True,candidate_manifest_sha256=release['candidate_manifest_sha256'],new_CPU_runs=0)))
if __name__=='__main__':main()
