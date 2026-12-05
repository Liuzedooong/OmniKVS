"""Publish frozen Full-v8 source and actual local/224 CPU contracts before GPU."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parent
TASK = ROOT / 'full-v8-tight220-cap180'
sys.path.insert(0, str(ROOT / 'full-v5-tight220-cap76'))
import publish_phase_report as publisher


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def main():
    m = read(TASK / 'CANDIDATE_MANIFEST.json')
    sources = read(ROOT / 'SOURCE_V13_FULL_V7_MANIFEST.json')
    for name, expected in m['controller_files'].items():
        assert digest(TASK / name) == expected, name
    for name, expected in m['root_entrypoint_files'].items():
        assert digest(ROOT/name)==expected,name
    for name, expected in m['CPU_receipts'].items():
        assert digest(TASK / name) == expected and read(TASK / name)['passed'], name
    local = read(TASK / 'CPU_CONTRACT.json')
    remote = read(TASK / 'CPU_CONTRACT_224.json')
    assert local['passed'] and local['check_count'] == len(local['checks'])
    assert remote['passed'] and remote['contract']['passed'] and remote['contract']['check_count'] == local['check_count']
    assert remote['source_archive_sha256'] == sources['archive_sha256']
    assert remote['script_sha256'] == digest(TASK / 'check_cpu_contract.py')
    assert remote['helper_script_sha256'] == digest(TASK / 'check_deterministic_budget.py')
    assert remote['scheduling_helper_sha256'] == digest(TASK / 'check_scheduler_v8.py')
    assert remote['contract']['source_files'] == local['source_files']
    assert remote['contract']['deterministic_budget']['previous_policy_sha256'] == local['deterministic_budget']['previous_policy_sha256']
    tight = read(TASK / 'CPU_TIGHT_LOCAL.json')
    remote_tight = read(TASK / 'CPU_TIGHT_224.json')
    assert remote_tight['passed'] and remote_tight['contract']['passed']
    for arm in ['raw','strong-gg','full','naive']:
        assert remote_tight['contract']['materialized'][arm]['runtime_worker_hashes'] == tight['materialized'][arm]['runtime_worker_hashes']
    deployed = read(TASK / 'SOURCE_V13_DEPLOYED_224.json')
    assert deployed['archive_sha256'] == sources['archive_sha256']
    assert deployed['source'] == read(TASK / 'SOURCE_REFERENCE_224.json')['source']
    assert tight['passed'] and tight['checks_total'] == len(tight['checks'])
    assert remote_tight['contract']['checks_total'] == tight['checks_total']
    assert read(TASK / 'CPU_CAP180_GATE.json')['checks_total'] == 6
    assert read(TASK / 'CPU_ENTRY_CONTRACT.json')['passed']
    archive = ROOT / sources['archive']
    assert digest(archive) == sources['archive_sha256']
    assert not list((TASK / 'arms').glob('*/bound-*/REMOTE_PROCESS.json'))
    assert publisher.git('status', '--porcelain').stdout.strip() == ''
    publisher.git('pull', '--rebase', 'origin', 'H20')
    dest = publisher.WT / 'results/h20-tp8-20261206/full-v8-tight220-cap180/configuration'
    listed = read(TASK / 'PUBLISHING_LIST.json')
    for source in [*listed['candidate_code_files'], *listed['candidate_evidence_files'],
                   *listed['actual_remote_receipts_when_created'],
                   str(TASK / 'CANDIDATE_MANIFEST.json'), str(TASK / 'SOURCE_V13_DEPLOYED_224.json')]:
        source = Path(source)
        name = source.relative_to(TASK)
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    for source in listed.get('root_entrypoint_files', []):
        source = Path(source)
        target = dest / 'entrypoints' / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    inputs = ROOT / 'inputs-v10-tight220-cap180-20261205'
    for name, expected in m['input_metadata_files'].items():
        assert digest(inputs / name) == expected
        target = dest / 'input_metadata' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(inputs / name, target)
    source_dest = dest / 'source'
    source_dest.mkdir(exist_ok=True)
    shutil.copyfile(archive, source_dest / archive.name)
    shutil.copyfile(ROOT / 'SOURCE_V13_FULL_V7_MANIFEST.json', source_dest / 'SOURCE_V13_FULL_V7_MANIFEST.json')
    (source_dest / '.gitattributes').write_text('*.tar.gz filter=lfs diff=lfs merge=lfs -text\n')
    for name, expected in sources['source_changes'].items():
        source = Path(sources['source_directory']) / name
        assert digest(source) == expected
        target = source_dest / 'changed-files' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    baseline = ROOT / 'full-v5-tight220-cap180/arms/strong-gg'
    for name in ['analysis/GATE_RESULT.json', 'analysis/DELIVERY_RESULT.json',
                 'LIGHTWEIGHT_PUBLISHED.json', 'DATA_PUBLISHED.json']:
        target = dest / 'locked_Strong_reference' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(baseline / name, target)
    publisher.git('add', str(dest.relative_to(publisher.WT)))
    publisher.git('-c', 'core.whitespace=-blank-at-eof', 'diff', '--cached', '--check', '--', '.', ':(exclude)**/*.patch')
    publisher.git('commit', '-m', 'Release Full-v8 bounded prefetch and deterministic shadow scheduling with actual CPU contracts; single Full then analysis')
    for attempt in range(4):
        r = publisher.git('-c', 'lfs.https://github.com/Liuzedooong/OmniKVS.git/info/lfs.locksverify=false',
                          'push', 'origin', 'HEAD:H20', check=False)
        if r.returncode == 0:
            break
        assert attempt < 3 and any(s in r.stderr for s in ['fetch first', 'non-fast-forward', 'rejected'])
        publisher.git('pull', '--rebase', 'origin', 'H20')
    commit = publisher.git('rev-parse', 'HEAD').stdout.strip()
    receipt = dict(published_before_GPU=True, candidate_manifest_sha256=digest(TASK / 'CANDIDATE_MANIFEST.json'),
        local_CPU_sha256=digest(TASK / 'CPU_TIGHT_LOCAL.json'), CPU224_sha256=digest(TASK / 'CPU_TIGHT_224.json'),
        focused_CPU224_sha256=digest(TASK / 'CPU_CONTRACT_224.json'),
        source_archive_sha256=sources['archive_sha256'], code_commit=commit, evidence_commit=commit,
        epoch=time.time(), focused_CPU_checks=local['check_count'], common_CPU_checks=tight['checks_total'], gate_CPU_checks=6, entry_CPU_checks=read(TASK/'CPU_ENTRY_CONTRACT.json')['checks_total'],
        baseline_GPU_reruns=0, optional_ReadyHold_enabled=False, repository_path=str(dest.relative_to(publisher.WT)))
    (TASK / 'CANDIDATE_PUBLISHED.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
