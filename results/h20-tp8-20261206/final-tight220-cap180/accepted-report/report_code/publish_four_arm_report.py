"""Publish a fully reviewed candidate/final report; never run GPU experiments."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
WT=ROOT/'github-progress-worktree'

def read(p):
    return json.loads(Path(p).read_text())

def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()

def git(*args,check=True):
    env=dict(os.environ,GIT_LFS_SKIP_SMUDGE='1',GIT_TERMINAL_PROMPT='0')
    p=subprocess.run(['git',*args],cwd=WT,env=env,text=True,capture_output=True)
    print(p.stdout[-1800:],p.stderr[-1800:],flush=True)
    if check:p.check_returncode()
    return p

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--stage',choices=['candidate','accepted'],required=True)
    a=p.parse_args();out=a.input.resolve()
    data=read(out/'DELIVERY_RESULT.json')
    review=read(out/'REPORT_ACCEPTANCE.json')
    local=read(out/'REPORT_LOCAL_READY.json')
    generated=read(out/'PDF_GENERATED.json')
    manifest=read(out/'ARTIFACT_MANIFEST.json')
    pdf=Path(generated['pdf'])
    assert data['all_four_present'] and set(data['method_results'])=={'raw','naive','strong-gg','full-v9'}
    assert data['final_report_authorization']['approved']
    assert generated['pages']==6 and review['root_visual_pages']==[1,2,3,4,5,6]
    assert review['document_accepted'] is True and review['scientific_review_complete'] is True
    assert digest(pdf)==review['PDF_sha256']==local['PDF_sha256']==generated['sha256']
    assert digest(out/'ARTIFACT_MANIFEST.json')==local['artifact_manifest_sha256']
    bundle=Path(local['bundle'])
    assert digest(bundle)==local['bundle_sha256']
    assert data['analysis_final_acceptance_received']==(a.stage=='accepted')
    assert review['overall_task_accepted']==(a.stage=='accepted')
    for item in read(out/'local_data_index.json')['measured']:
        assert item['whole_archive_verified'] and item['payload_verified']
        assert item['complete_archive_publication']['complete_original_receipts'] is True
    # Existing sequence publishers must have finished; this publisher never
    # changes their worktree while Naive/Raw publication is in progress.
    sequence=read(ROOT/'final-baselines-tight220-cap180-20261206/SEQUENCE_STATUS.json')
    assert sequence['phase']=='all_four_measurements_complete_pending_report'
    assert git('status','--porcelain').stdout.strip()==''
    git('pull','--rebase','origin','H20')
    dest=WT/'results/h20-tp8-20261206/final-tight220-cap180'/(
        'candidate-report' if a.stage=='candidate' else 'accepted-report')
    assert not dest.exists(), 'Preserve the already-published report version'
    names=list(manifest['files'])+['ARTIFACT_MANIFEST.json',bundle.name]
    for name in names:
        source=out/name
        assert source.resolve().is_relative_to(out)
        if name in manifest['files']:assert digest(source)==manifest['files'][name]['sha256']
        assert source.stat().st_size<100*1024**2,'Original large logs belong to their existing LFS publications'
        target=dest/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    (dest/'.gitattributes').write_text('*.csv binary\n*.pdf binary\n*.zip binary\n*.png binary\n')
    git('add',str(dest.relative_to(WT)));git('diff','--cached','--check')
    git('commit','-m','Publish reviewed tight220 CAP180 four-arm '+a.stage+' Chinese report and evidence')
    for attempt in range(4):
        pushed=git('-c','lfs.https://github.com/Liuzedooong/OmniKVS.git/info/lfs.locksverify=false',
            'push','origin','HEAD:H20',check=False)
        if pushed.returncode==0:break
        assert attempt<3 and any(x in pushed.stderr for x in ['fetch first','non-fast-forward','rejected'])
        git('pull','--rebase','origin','H20')
    commit=git('rev-parse','HEAD').stdout.strip()
    receipt=dict(commit=commit,epoch=time.time(),repository_path=str(dest.relative_to(WT)),
        PDF=str(pdf),PDF_sha256=review['PDF_sha256'],pages=6,root_visual_pages=review['root_visual_pages'],
        document_accepted=True,overall_task_accepted=a.stage=='accepted',all_four_present=True,
        originals_published=True,original_Full_gate_preserved=data['Full_performance_gate'],
        publication_stage=a.stage,board_written_by_root=False,GPU_runs_added=0)
    (HERE/('FOUR_ARM_'+a.stage.upper()+'_PUBLISHED.json')).write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(receipt,ensure_ascii=False))

if __name__=='__main__':main()
