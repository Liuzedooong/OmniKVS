"""Bind the new external controllers to unchanged source and real CPU evidence."""
from hashlib import sha256
import json
from pathlib import Path
import time

from experiment import HERE, INPUTS, validated_inputs, read, digest


def main():
    auth,freeze,profile=validated_inputs()
    source_manifests={}
    for role,version in [('baseline','V09_FULL_V4'),('full-v5','V10_FULL_V5')]:
        path=HERE.parent/('SOURCE_'+version+'_MANIFEST.json')
        manifest=read(path)
        source=HERE.parent/('source-h20-v09-full-v4' if role=='baseline' else 'source-h20-v10-full-v5')
        for name,expected in manifest['files'].items():assert digest(source/name)==expected,name
        source_manifests[role]=dict(path=str(path),sha256=digest(path),
            archive_sha256=manifest['archive_sha256'],files_verified=len(manifest['files']))
    files=sorted(p.name for p in HERE.glob('*.py'))+[
        'ANALYSIS_PATH2_DECISION.json','HOST_PROFILE_DECISION.json','ANALYSIS_HOSTFIX_DECISION.json',
        'HUMAN_AUTHORIZATION.json','REQUEST.json','SOURCE_REFERENCE_224.json','BOARD_PUBLICATION_DELEGATION.json']
    record=dict(schema='tight220_cap180_external_candidate_v1',experiment='tight220-cap180',epoch=time.time(),
        authorization=auth,wire_sha256=freeze['wire_sha256'],profile=profile,uniform_capacity_GiB=auth['uniform_capacity'],
        sequence=auth['sequence'],node='224',GPU_short=False,automatic_retries=False,root_sole_runtime_owner=True,
        source_archives={role:v['archive_sha256'] for role,v in source_manifests.items()},
        original_source_verification=source_manifests,
        controller_files={name:digest(HERE/name) for name in files},
        input_metadata_files={name:digest(INPUTS/name) for name in [
            'profile.json','capacity.json','FREEZE_RECEIPT.json','baseline-runtime-mounts.json']},
        local_CPU=dict(path=str(HERE/'CPU_TIGHT_LOCAL.json'),sha256=digest(HERE/'CPU_TIGHT_LOCAL.json')),
        CPU224=dict(path=str(HERE/'CPU_TIGHT_224.json'),sha256=digest(HERE/'CPU_TIGHT_224.json')),
        exact_gate_CPU=dict(path=str(HERE/'CPU_CAP180_GATE.json'),sha256=digest(HERE/'CPU_CAP180_GATE.json')),
        worker_sources_modified=False,source_CPU228_reused_without_rerun=True,published=False)
    target=HERE/'CANDIDATE_MANIFEST.json'
    assert not target.exists(),'Candidate already frozen'
    target.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(path=str(target),sha256=digest(target),controller_files=len(files),source_verified=source_manifests)))


if __name__=='__main__':main()
