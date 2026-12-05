"""Publish verified originals separately, only after that arm's small results."""
import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WT = ROOT / 'github-progress-worktree'
ENV = dict(os.environ, GIT_LFS_SKIP_SMUDGE='1')


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def git(*args):
    p = subprocess.run(['git', *args], cwd=WT, env=ENV,
                       capture_output=True, text=True)
    print(p.stdout[-1600:], p.stderr[-1600:], flush=True)
    p.check_returncode()
    return p.stdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ready', type=Path, required=True)
    a = parser.parse_args()
    ready = read(a.ready)
    folder = a.ready.parent.parent
    analysis = folder / 'analysis'
    light = read(folder / 'LIGHTWEIGHT_PUBLISHED.json')
    result = read(analysis / 'DELIVERY_RESULT.json')
    verified = result['original_archive']
    assert result['run'] == ready['plan']['run']
    assert verified['payload_verified'] is True
    archive = ROOT / 'downloads' / Path(verified['path']).name
    assert archive.stat().st_size == verified['bytes']
    assert digest(archive) == verified['sha256']
    publication = folder / 'DATA_PUBLISHED.json'
    if publication.exists():
        previous = read(publication)
        assert previous['archive_sha256'] == verified['sha256']
        print('Original archive already published:', previous['commit'])
        return
    git('pull', '--rebase', 'origin', 'H20')
    dest = WT / 'results/h20-tp8-20261206/final-baselines-tight220-cap180' / ready['arm']
    assert (dest / 'LIGHTWEIGHT_MANIFEST.json').exists()
    (dest / 'archives').mkdir(exist_ok=True)
    (dest / '.gitattributes').write_text('*.csv binary\narchives/*.tar.gz filter=lfs diff=lfs merge=lfs -text\nanalysis/*.gz filter=lfs diff=lfs merge=lfs -text\n')
    shutil.copyfile(archive, dest / 'archives' / archive.name)
    (dest / 'ARCHIVE.sha256').write_text(
        verified['sha256'] + '  archives/' + archive.name + '\n')
    (dest / 'original-data-verified.json').write_text(
        json.dumps(verified, indent=2) + '\n')
    details = dest / 'analysis'
    details.mkdir(exist_ok=True)
    for name in ['full-analysis.json', 'MECHANISM_VALIDATION.json', 'mechanism-and-log-counters.json',
                 'logical-four-component-ACK.json', 'full-v9-mechanisms.json']:
        source = analysis / name
        if source.exists():
            with source.open('rb') as src, (details / (name + '.gz')).open('wb') as raw:
                with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as dst:
                    shutil.copyfileobj(src, dst)
    detail_manifest = {}
    for path in details.glob('*.gz'):
        original = analysis / path.name[:-3]
        detail_manifest[path.name] = dict(bytes=path.stat().st_size, sha256=digest(path),
            decoded_bytes=original.stat().st_size, decoded_sha256=digest(original))
    (dest / 'ANALYSIS_DETAIL_MANIFEST.json').write_text(json.dumps(detail_manifest, indent=2) + '\n')
    code = dest / 'execution-source'
    code.mkdir(exist_ok=True)
    for name in ['prepare_arm.py', 'run_arm.py', 'versioned224.py', 'qc_arm.py',
                 'formal_arm224.py', 'dev_harness.py', 'tight_harness.py',
                 'tight_capacity.py', 'analyze_local_lane.py', 'counter_report.py',
                 'logical_ack_report.py', 'summarize_output_clocks.py',
                 'full_v5_mechanism_report.py']:
        source = HERE / name
        if source.exists():
            shutil.copyfile(source, code / name)
    git('add', str(dest.relative_to(WT)))
    git('-c', 'core.whitespace=-blank-at-eof', 'diff', '--cached', '--check')
    if subprocess.run(['git','diff','--cached','--quiet'],cwd=WT).returncode:
        git('commit', '-m', 'Archive verified tight220-cap180 ' + ready['arm'] + ' original logs and local analysis')
    git('lfs', 'push', 'origin', 'HEAD')
    for attempt in range(3):
        git('pull', '--rebase', 'origin', 'H20')
        pushed=subprocess.run(['git','-c','lfs.https://github.com/Liuzedooong/OmniKVS.git/info/lfs.locksverify=false',
            'push','origin','HEAD:H20'],cwd=WT,env=ENV,capture_output=True,text=True)
        print(pushed.stdout[-900:],pushed.stderr[-900:],flush=True)
        if pushed.returncode==0:break
        if not any(t in pushed.stderr for t in ['fetch first','cannot lock ref','non-fast-forward']):pushed.check_returncode()
    else:raise RuntimeError('Concurrent remote updates persist; keep local commit and verified originals')
    commit = git('rev-parse', 'HEAD').strip()
    publication.write_text(json.dumps(dict(
        commit=commit, epoch=time.time(), arm=ready['arm'], run=result['run'],
        archive_sha256=verified['sha256'], archive_bytes=verified['bytes'],
        lightweight_commit=light['commit'], complete_original_receipts=True), indent=2) + '\n')


if __name__ == '__main__':
    main()
