"""Push one locally verified arm's small data first, before original LFS."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;WT=ROOT/'github-progress-worktree'
env=os.environ.copy();env['GIT_LFS_SKIP_SMUDGE']='1'


def read(p):return json.loads(Path(p).read_text())
def git(*args):
    p=subprocess.run(['git',*args],cwd=WT,env=env,capture_output=True,text=True)
    print(p.stdout[-1600:],p.stderr[-1200:],flush=True);p.check_returncode();return p.stdout


def digest(path):
    h=sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()


def lightweight_mechanism(out, result, dest):
    """Keep the full local judgement; publish deletion details by identity only."""
    source=out/'MECHANISM_VALIDATION.json';original_sha=digest(source)
    view=read(source);records=view.pop('SSD_deletion_records',None)
    assert isinstance(records,list),'Original local deletion records must remain complete'
    assert len(records)==view['SSD_deleted_files']
    assert sum(row['bytes'] for row in records)==view['SSD_deleted_bytes']==result['SSD_deleted_bytes']
    analysis=read(out/'full-analysis.json');receipt=Path(analysis['receipt']);lane=Path(analysis['run'])
    log=lane/'rev18-ssd.jsonl';relative=str(log.relative_to(receipt))
    entry=next(row for row in read(receipt/'manifest.json')['files'] if row['path']==relative)
    assert log.stat().st_size==entry['bytes'] and digest(log)==entry['sha256']
    archive=result['original_archive'];published_path=out.parent/'DATA_PUBLISHED.json'
    published=read(published_path) if published_path.exists() else None
    if published:assert published['archive_sha256']==archive['sha256'] and published['complete_original_receipts'] is True
    view['SSD_deletion_records_detail']=dict(
        omitted_from_lightweight=True,record_count=len(records),
        local_complete_json=dict(path=str(source),bytes=source.stat().st_size,sha256=original_sha,
                                 published_in_this_lightweight_commit=False),
        original_log=dict(**entry,location_inside_original_receipt_archive=True),
        original_archive=dict(path='archives/'+Path(archive['path']).name,bytes=archive['bytes'],
            sha256=archive['sha256'],payload_verified_locally=archive['payload_verified'],
            publication_status='published' if published else 'pending_LFS_upload',
            publication_commit=published['commit'] if published else None),
        bytes_basis='native _safe_unlink os.stat.st_size; not cumulative physical SSD writes')
    view['publication_view']=dict(kind='lightweight_exact_judgement_and_counts',
        original_local_sha256=original_sha,omitted_fields=['SSD_deletion_records'],
        all_other_original_fields_preserved=True,
        limits='Raw deletion details remain in the SHA-verified local original log/archive. Pending LFS is not an upload-complete claim.')
    target=dest/'MECHANISM_VALIDATION.json'
    target.write_text(json.dumps(view,ensure_ascii=False,indent=2)+'\n')
    assert digest(source)==original_sha,'Never replace the complete local mechanism file'
    return view['SSD_deletion_records_detail']


def cleaner_summary(out, result):
    original=read(out/'full-analysis.json');receipt=Path(original['receipt'])
    ready=result['actual_configuration']['ready'];pid0=ready['ranks']['0']['pid']
    lane=Path(original['run']);batches=0;files=0;logical_bytes=0
    for line in (lane/'rev18-ssd.jsonl').open():
        row=json.loads(line)
        if row.get('pid')==pid0 and row.get('event')=='rev18_ssd_cleaner_deleted':
            batches+=1;files+=len(row['files']);logical_bytes+=sum(v['bytes'] for v in row['files'])
    assert logical_bytes==result['SSD_deleted_bytes']
    extra=dict(ssd_peak_GiB=result['SSD_peak_bytes']/1024**3,
        ssd_cleaner_delete_batches=batches,ssd_cleaner_deleted_file_records=files,
        ssd_cleaner_deleted_logical_bytes=logical_bytes,cleaner_owner_pid=pid0,
        deleted_bytes_basis='native _safe_unlink os.stat.st_size; not cumulative physical writes',
        peak_bytes_basis='owned-cache du allocated blocks; not logical file sizes',
        source=str(lane/'rev18-ssd.jsonl'))
    (out/'SSD_CLEANER_SUMMARY.json').write_text(json.dumps(extra,ensure_ascii=False,indent=2)+'\n')
    path=out/'summary_metrics.csv'
    with path.open(newline='') as stream:rows=list(csv.DictReader(stream))
    backup=out/'summary_metrics_base.csv'
    if not backup.exists():shutil.copyfile(path,backup)
    for row in rows:row.update({k:extra[k] for k in ['ssd_peak_GiB','ssd_cleaner_delete_batches',
        'ssd_cleaner_deleted_file_records','ssd_cleaner_deleted_logical_bytes']})
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return extra


def main():
    p=argparse.ArgumentParser();p.add_argument('--ready',type=Path,required=True);a=p.parse_args()
    ready=read(a.ready);arm=ready['arm'];folder=a.ready.parent.parent;out=folder/'analysis'
    result=read(out/'DELIVERY_RESULT.json');gate=read(out/'GATE_RESULT.json')
    analysis_gate_path=out/'ANALYSIS_GATE_RESULT.json'
    if analysis_gate_path.exists():gate=read(analysis_gate_path)
    assert result['original_archive']['payload_verified'] and result['run']==ready['plan']['run']
    ssd=cleaner_summary(out,result)
    if (out/'full-v6-mechanisms.json').exists():
        mechanism=read(out/'full-v6-mechanisms.json')
        per_rank=mechanism.get('by_rank',mechanism.get('summary',{}).get('by_rank',{}))
        counts=[]
        for rank,record in per_rank.items():
            reservation=record.get('host_reservation') or {}
            counts.extend([
                dict(rank=rank,event='full_v5_boundary_insert',observed_logical_rows=record.get('boundary_event_count'),unit='per-rank observed logical event rows'),
                dict(rank=rank,event='full_v5_prefetch_reservation',observed_logical_rows=reservation.get('event_count'),unit='per-rank observed logical event rows')])
        with (out/'full_v5_mechanism_counters.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=['rank','event','observed_logical_rows','unit']);writer.writeheader();writer.writerows(counts)
    git('pull','--rebase','origin','H20')
    dest=WT/'results/h20-tp8-20261205/full-v6-tight220-cap180'/arm;dest.mkdir(parents=True,exist_ok=True)
    (dest/'.gitattributes').write_text('*.csv binary\narchives/*.tar.gz filter=lfs diff=lfs merge=lfs -text\n')
    names=['summary_metrics.csv','per_request_metrics.csv','branch_join_metrics.csv','DELIVERY_RESULT.json','GATE_RESULT.json','SSD_CLEANER_SUMMARY.json']
    for n in names:shutil.copyfile(out/n,dest/n)
    for n in ['ANALYSIS_GATE_RESULT.json','full-v6-mechanisms.json','full_v5_mechanism_counters.csv']:
        if (out/n).exists():shutil.copyfile(out/n,dest/n)
    mechanism_detail=lightweight_mechanism(out,result,dest)
    original_analysis=read(out/'full-analysis.json')
    receipt=Path(original_analysis['receipt'])
    # Capture from this arm, rather than inheriting any historical machine record.
    shutil.copyfile(receipt/'runs'/result['run']/'ACTUAL_HOST_CONTEXT.json',dest/'ACTUAL_HOST_CONTEXT.json')
    for n in ['READY.json','arm-job.json','node224-plan.json','RANK_EXIT_OBSERVATION.json','REMOTE_PROCESS.json']:
        shutil.copyfile(a.ready.parent/n,dest/n)
    for n in ['CPU_RELEASE_READY.json','REQUEST.json']:
        shutil.copyfile(HERE/n,dest/n)
    for n in ['FREEZE_RECEIPT.json','profile.json','capacity.json']:
        shutil.copyfile(ROOT/'inputs-v10-tight220-cap180-20261205'/n,dest/n)
    m=result['metrics']
    (dest/'README_中文.md').write_text(f'# tight220：{arm}\n\n'
        f"吞吐{m['output_tokens_per_makespan_s']:.6f} tok/s；总耗时{m['makespan_s']:.6f}s；"
        f"TTFT P50/P95 {m['ttft']['p50_s']:.6f}/{m['ttft']['p95_s']:.6f}s；"
        f"JCT P50/P95 {m['jct']['p50_s']:.6f}/{m['jct']['p95_s']:.6f}s。\n\n"
        f"retractions={result['retractions']}；SSD实测峰值{ssd['ssd_peak_GiB']:.6f} GiB；"
        f"cleaner删除{ssd['ssd_cleaner_delete_batches']}批/{ssd['ssd_cleaner_deleted_file_records']}条文件记录，"
        f"删除文件逻辑大小合计{ssd['ssd_cleaner_deleted_logical_bytes']} B（{result['SSD_deleted_GB']:.6f} GB）。"
        '删除字节是原生os.stat.st_size之和，不是累计实际写入量；峰值是专属缓存目录du已分配块。'
        f"本阶段现行继续条件：{gate['pass_for_next_arm']}；原始QC见GATE_RESULT.json，存在ANALYSIS_GATE_RESULT.json时以分析侧附加条件控制后续。\n\n"
        '完整原档已在本地逐块/整包及payload验SHA，原始SSE、时钟、DAG、物理排空与8rank退出独立核验。'
        '本次只发轻量结果与本臂实采机器情况；完整本地MECHANISM_VALIDATION保持不变，删除明细的本地SHA、原日志SHA和大档LFS状态见SSD_deletion_records_detail。'
        f"当前原包状态：{mechanism_detail['original_archive']['publication_status']}。"
        'Strong-GG复用已封存cap180高压基线，新Full-v6按真实gate后续Naive、同cap180 Raw；均为完整220条正式负载，不追加相同基线测量。'
        '全部同一f39d9cce输入、180/140/96GiB SSD、GPU/Host预算；不混入旧0.55指标。\n')
    # Only this light publication's immediate files; later LFS/analysis trees
    # have their own receipts and must not enter this manifest on a retry.
    files={p.name:dict(bytes=p.stat().st_size,sha256=digest(p))
           for p in dest.iterdir() if p.is_file() and p.name!='LIGHTWEIGHT_MANIFEST.json'}
    assert all(v['bytes']<100*1024**2 for v in files.values()),'A light artifact still exceeds GitHub blob limit'
    (dest/'LIGHTWEIGHT_MANIFEST.json').write_text(json.dumps(files,indent=2)+'\n')
    git('add',str(dest.relative_to(WT)));git('diff','--cached','--check')
    if subprocess.run(['git','diff','--cached','--quiet'],cwd=WT).returncode:
        git('commit','-m','Publish verified tight220-cap180 '+arm+' lightweight metrics and actual gate')
    for attempt in range(3):
        git('pull','--rebase','origin','H20')
        pushed=subprocess.run(['git','-c','lfs.https://github.com/Liuzedooong/OmniKVS.git/info/lfs.locksverify=false',
            'push','origin','HEAD:H20'],cwd=WT,env=env,capture_output=True,text=True)
        print(pushed.stdout[-900:],pushed.stderr[-900:],flush=True)
        if pushed.returncode==0:break
        if not any(t in pushed.stderr for t in ['fetch first','cannot lock ref','non-fast-forward']):pushed.check_returncode()
    else:raise RuntimeError('Concurrent ref updates persist; keep measured result and local commit')
    h=git('rev-parse','HEAD').strip()
    (folder/'LIGHTWEIGHT_PUBLISHED.json').write_text(json.dumps(dict(commit=h,epoch=time.time(),arm=arm,
        archive_sha256=result['original_archive']['sha256'],gate=gate,
        analysis_gate_sha256=digest(analysis_gate_path) if analysis_gate_path.exists() else None,
        lightweight_manifest_sha256=digest(dest/'LIGHTWEIGHT_MANIFEST.json'),
        published_mechanism_sha256=digest(dest/'MECHANISM_VALIDATION.json'),
        local_complete_mechanism_sha256=mechanism_detail['local_complete_json']['sha256'],
        original_archive_publication_status=mechanism_detail['original_archive']['publication_status'],
        cleaner_summary=ssd),indent=2)+'\n');print(h)


if __name__=='__main__':main()
