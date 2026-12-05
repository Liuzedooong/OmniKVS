"""Root-only metadata publication; runtime/source and existing CPU proofs reused."""
import json,shutil,sys,time
from pathlib import Path
from experiment import HERE,ROOT,read,digest,validated_inputs
from baseline_authorization import authorize
sys.path.insert(0,str(ROOT/'full-v5-tight220-cap76'))
import publish_phase_report as publisher


def main():
    auth,_,_=validated_inputs();manifest=read(HERE/'CANDIDATE_MANIFEST.json')
    ready=HERE/'arms/naive/bound-v01/READY.json';bound=read(ready);authorize('naive',bound)
    assert read(HERE/'CPU_RELEASE_READY.json')['candidate_manifest_sha256']==digest(HERE/'CANDIDATE_MANIFEST.json')==bound['candidate_manifest_sha256']
    assert manifest['authority']==auth and manifest['reused_CPU_proofs_sha256']==digest(HERE/'REUSED_CPU_PROOFS.json')
    for name,expected in manifest['controller_files'].items():assert digest(HERE/name)==expected,name
    for reference in manifest['locked'].values():
        for name,expected in reference['files'].items():assert digest(Path(reference['folder'])/name)==expected,name
    assert not list((HERE/'arms').glob('*/bound-*/REMOTE_PROCESS.json'))
    assert publisher.git('status','--porcelain').stdout.strip()==''
    publisher.git('pull','--rebase','origin','H20')
    dest=publisher.WT/'results/h20-tp8-20261206/final-baselines-tight220-cap180/configuration'
    names=[*manifest['controller_files'],'REQUEST.json','ANALYSIS_ROUND18.txt','BOARD_PUBLICATION_DELEGATION.json',
        'CANDIDATE_MANIFEST.json','REUSED_CPU_PROOFS.json','CPU_RELEASE_READY.json','DISPATCH_REPAIR_READY.json']
    paths=[HERE/n for n in names]+[p for p in ready.parent.iterdir() if p.is_file()]
    for source in paths:
        target=dest/source.relative_to(HERE);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    publisher.git('add',str(dest.relative_to(publisher.WT)))
    publisher.git('-c','core.whitespace=-blank-at-eof','diff','--cached','--check')
    publisher.git('commit','-m','Authorize original Naive then Raw under Round18; reuse locked Full-v9 Strong and published baseline CPU proofs')
    for attempt in range(4):
        p=publisher.git('-c','lfs.https://github.com/Liuzedooong/OmniKVS.git/info/lfs.locksverify=false','push','origin','HEAD:H20',check=False)
        if p.returncode==0:break
        assert attempt<3 and any(x in p.stderr for x in ['fetch first','non-fast-forward','rejected'])
        publisher.git('pull','--rebase','origin','H20')
    commit=publisher.git('rev-parse','HEAD').stdout.strip()
    result=dict(candidate_manifest_sha256=digest(HERE/'CANDIDATE_MANIFEST.json'),analysis_commit=auth['analysis_source_commit'],
        commit=commit,epoch=time.time(),published_before_GPU=True,Naive_READY_sha256=digest(ready),
        reused_CPU_proofs_sha256=digest(HERE/'REUSED_CPU_PROOFS.json'),baseline_runtime_source_modified=False,
        new_CPU_runs=0,repository_path=str(dest.relative_to(publisher.WT)))
    (HERE/'DISPATCH_PUBLISHED.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
