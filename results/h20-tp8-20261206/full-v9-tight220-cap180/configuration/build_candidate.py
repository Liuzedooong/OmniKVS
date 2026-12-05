"""Freeze Full-v9 external controller files and actual CPU receipts, no GPU/Git."""
import json
import time
from experiment import HERE,INPUTS,validated_inputs,read,digest


def main():
    auth,freeze,profile=validated_inputs();sources={}
    for role,version,folder in [('baseline','V09_FULL_V4','source-h20-v09-full-v4'),
                                ('full-v9','V14_FULL_V9','source-h20-v14-full-v9')]:
        path=HERE.parent/('SOURCE_'+version+'_MANIFEST.json');m=read(path)
        for name,h in m['files'].items():assert digest(HERE.parent/folder/name)==h,name
        sources[role]=dict(path=str(path),sha256=digest(path),archive_sha256=m['archive_sha256'],files_verified=len(m['files']))
    receipts=['CPU_CONTRACT.json','CPU_TIGHT_LOCAL.json','CPU_CAP180_GATE.json','CPU_ENTRY_CONTRACT.json']
    for name in receipts:assert read(HERE/name)['passed'] is True,name
    names=sorted(p.name for p in HERE.glob('*.py'))+[
        'ANALYSIS_FULL_V9_DECISION.json','HUMAN_AUTHORIZATION.json','REQUEST.json','SOURCE_REFERENCE_224.json',
        'BOARD_PUBLICATION_DELEGATION.json','OBSERVABILITY_CONTRACT.json','UNCHANGED_FUNCTIONS.json']
    m=dict(schema='full_v9_external_candidate_v1',experiment='full-v9-tight220-cap180',epoch=time.time(),
        authorization=auth,wire_sha256=freeze['wire_sha256'],profile=profile,uniform_capacity_GiB=auth['uniform_capacity'],
        sequence=auth['sequence'],source_archives={k:v['archive_sha256'] for k,v in sources.items()},
        original_source_verification=sources,controller_files={n:digest(HERE/n) for n in names},
        root_entrypoint_files={n:digest(HERE.parent/n) for n in ['deploy_full_v14_source.py','publish_full_v9_release.py']},
        input_metadata_files={n:digest(INPUTS/n) for n in ['profile.json','capacity.json','FREEZE_RECEIPT.json','baseline-runtime-mounts.json']},
        CPU_receipts={n:digest(HERE/n) for n in receipts},
        required_remote_CPU_receipts=['CPU_CONTRACT_224.json','CPU_TIGHT_224.json'],
        remote_CPU_pending_at_candidate_freeze=True,baseline_sources_modified=False,
        Full_source_modified=True,source_CPU228_whole_package_reused=False,
        unchanged_function_reuse=dict(path=str(HERE/'UNCHANGED_FUNCTIONS.json'),sha256=digest(HERE/'UNCHANGED_FUNCTIONS.json')),
        node='224',GPU_short=False,automatic_retries=False,root_sole_runtime_owner=True,published=False)
    target=HERE/'CANDIDATE_MANIFEST.json'
    assert not target.exists(),'Candidate is already frozen'
    target.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(path=str(target),sha256=digest(target),controller_files=len(names))))


if __name__=='__main__':main()
