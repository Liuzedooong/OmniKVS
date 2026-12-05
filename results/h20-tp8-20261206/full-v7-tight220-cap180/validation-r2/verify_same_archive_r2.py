"""Independent CPU-only QC of the original Full-v7 archive; never a run owner.

Only the copied observability identity and the copied source-binding validator
are corrected. The frozen QC and exact performance gate execute unchanged into
this separate validation-r2/analysis directory.
"""
from copy import deepcopy
from hashlib import sha256
import importlib.util
import csv
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
TASK = HERE.parent
ROOT = TASK.parent
POLICY = 'env/sglang/lib/python3.12/site-packages/sglang/srt/managers/schedule_policy.py'


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    finalize_existing = sys.argv[1:] == ['--finalize-existing']
    assert not sys.argv[1:] or finalize_existing, 'Unknown arguments'
    assert finalize_existing or not (HERE/'analysis/DELIVERY_RESULT.json').exists(), 'r2 already exists; preserve it'
    if finalize_existing:
        assert (HERE/'analysis/DELIVERY_RESULT.json').is_file()
    immutable = read(HERE/'IMMUTABLE_R1_INPUTS.json')
    for path, expected in immutable.items():
        assert digest(path) == expected, path
    original_ready = TASK/'arms/full-v7/bound-v01/READY.json'
    ready = read(original_ready)
    manifest = read(ready['source_manifest'])
    published = read(TASK/'CANDIDATE_PUBLISHED.json')
    assert published['published_before_GPU'] is True
    assert ready['source_archive_sha256'] == manifest['archive_sha256'] == published['source_archive_sha256']
    evidence = read(TASK/'source-binding-diagnostic/EVIDENCE.json')
    receipt = ROOT/'receipts'/(ready['plan']['run']+'--'+ready['plan']['steps'][0]['archive_snapshot'])
    lane = receipt/'runs'/ready['plan']['run']/ready['lane']
    mounts, patches = read(lane/'mounts.json'), read(lane/'backend-patches.json')
    body = TASK/'source-binding-diagnostic/REMOTE_MOUNTED_schedule_policy.py'
    assert digest(body) == mounts['effective'][POLICY] == evidence['policy']['replayed_mounted_sha256']
    corrected = read(HERE/'OBSERVABILITY_CONTRACT_R2.json')
    original_contract = read(TASK/'OBSERVABILITY_CONTRACT.json')
    assert {k for k in corrected if corrected[k] != original_contract[k]} == {'source_archive_sha256'}
    assert corrected['source_archive_sha256'] == manifest['archive_sha256']

    if not finalize_existing:
        # The actual revised source-binding function must reject each fault, not
        # simply whitelist the new mounted hash or skip the contract identity.
        reporter = module('full_v5_mechanism_report', HERE/'full_v5_mechanism_report_r2.py')
        source = Path(ready['source_local_directory'])
        checks = []
        valid = reporter.source_binding(source, manifest, corrected, mounts, patches)
        assert valid['pass_'] is True
        checks.append(dict(name='exact frozen source + recorded transform + mounted bytes', passed=True))
        bad = reporter.source_binding(source, manifest, original_contract, mounts, patches)
        assert not bad['pass_'] and 'source_archive_contract_mismatch' in bad['problems']
        checks.append(dict(name='old v11 identity is rejected', passed=True, problems=bad['problems']))
        arbitrary = deepcopy(patches)
        transform = next(p for p in arbitrary['patches'] if p['path'] == POLICY)
        transform['after_sha256'] = '0'*64
        bad = reporter.source_binding(source, manifest, corrected, mounts, arbitrary)
        assert not bad['pass_'] and 'schedule_policy_transform_receipt_mismatch' in bad['problems']
        checks.append(dict(name='arbitrary recorded after-hash is rejected', passed=True, problems=bad['problems']))
        forged_mounts = deepcopy(mounts)
        forged_mounts['effective'][POLICY] = '0'*64
        bad = reporter.source_binding(source, manifest, corrected, forged_mounts, arbitrary)
        assert not bad['pass_'] and 'mounted_policy_hash:'+POLICY in bad['problems']
        checks.append(dict(name='matching arbitrary receipt and mounted hashes still fail exact replay', passed=True, problems=bad['problems']))
        write(HERE/'CPU_VALIDATOR_R2.json', dict(passed=True, checks=checks, check_count=len(checks),
            GPU_runs=0, scope='Only the two actual source-binding defects; no original CPU suite repeated',
            reporter_sha256=digest(HERE/'full_v5_mechanism_report_r2.py'), actual_function='source_binding'))

        sys.path.insert(0, str(TASK))
        qc = module('full_v7_original_qc_for_r2', TASK/'qc_arm.py')
        original_argv = sys.argv
        try:
            sys.argv = [str(TASK/'qc_arm.py'), '--ready', str(HERE/'qc-input/READY_FOR_QC_ONLY.json')]
            qc_returncode = qc.main()
        finally:
            sys.argv = original_argv
    else:
        prior_cpu = read(HERE/'CPU_VALIDATOR_R2.json')
        assert prior_cpu['passed'] and prior_cpu['reporter_sha256'] == digest(HERE/'full_v5_mechanism_report_r2.py')
        qc_returncode = 0 if read(HERE/'analysis/GATE_RESULT.json')['pass_for_next_arm'] else 2
    old = read(TASK/'arms/full-v7/analysis/DELIVERY_RESULT.json')
    new = read(HERE/'analysis/DELIVERY_RESULT.json')
    old_gate, new_gate = old['gate'], new['gate']
    old_mechanisms = read(TASK/'arms/full-v7/analysis/full-v7-mechanisms.json')
    new_mechanisms = read(HERE/'analysis/full-v7-mechanisms.json')
    assert new_mechanisms['source_binding']['pass_'] and new_mechanisms['validation_pass']
    fields = sorted(set(old)-{'gate', 'epoch'})
    assert all(old[k] == new[k] for k in fields), 'An original measurement field changed'
    changed_conditions = {k:dict(r1=old_gate['conditions'][k], r2=new_gate['conditions'][k])
                          for k in old_gate['conditions'] if old_gate['conditions'][k] != new_gate['conditions'][k]}
    assert changed_conditions == {'Full_v5_source_backed_mechanisms': dict(r1=False, r2=True)}
    assert old_gate['pass_for_next_arm'] is False and new_gate['pass_for_next_arm'] is False
    assert qc_returncode == 2
    csv_comparison = {}
    for name in ['summary_metrics.csv','per_request_metrics.csv','branch_join_metrics.csv']:
        left_path, right_path = TASK/'arms/full-v7/analysis'/name, HERE/'analysis'/name
        with left_path.open(newline='') as f:
            reader = csv.DictReader(f); left = list(reader); left_fields = reader.fieldnames
        with right_path.open(newline='') as f:
            reader = csv.DictReader(f); right = list(reader); right_fields = reader.fieldnames
        assert len(left) == len(right) and set(right_fields) <= set(left_fields), name
        assert all({k:row[k] for k in right_fields} == other for row,other in zip(left,right)), name
        extra = sorted(set(left_fields) - set(right_fields))
        if name != 'summary_metrics.csv':
            assert not extra and digest(left_path) == digest(right_path), name
        else:
            assert set(extra) == {'ssd_peak_GiB','ssd_cleaner_delete_batches',
                'ssd_cleaner_deleted_file_records','ssd_cleaner_deleted_logical_bytes'}
        csv_comparison[name] = dict(common_fields_exactly_equal=True, rows=len(left),
            byte_identical=digest(left_path)==digest(right_path), r1_supplemental_fields=extra,
            r1_supplemental_values=[{k:row[k] for k in extra} for row in left] if extra else [],
            r1_sha256=digest(left_path), r2_sha256=digest(right_path))
    for path, expected in immutable.items():
        assert digest(path) == expected, 'Original changed during r2: '+path
    result = dict(schema='full_v7_validation_r2_comparison_v1', epoch=time.time(),
        original_archive_sha256=new['original_archive']['sha256'], original_source_archive_sha256=manifest['archive_sha256'],
        original_37_controller_files_unchanged=True, original_first_QC_and_gate_unchanged=True,
        r1_source_binding=False, r2_source_binding=True, r1_mechanisms_pass=False, r2_mechanisms_pass=True,
        r1_gate_pass=False, r2_gate_pass=False, only_changed_gate_conditions=changed_conditions,
        remaining_failed_conditions=[k for k,v in new_gate['conditions'].items() if not v],
        unchanged_measurement_fields=fields, measurement_CSV_fields_equal=True, CSV_comparison=csv_comparison,
        elapsed_ns=new['elapsed_ns'], throughput_tok_s=new['metrics']['output_tokens_per_makespan_s'],
        retractions=new['retractions'], SSD_deleted_bytes=new['SSD_deleted_bytes'],
        QC_returncode=qc_returncode, additional_GPU_runs=0, new_sequence_processes=0,
        original_result_new_GPU_runs_field='The retained value 1 describes the original measurement; r2 launches zero GPU runs.',
        scripts={str(p.name):digest(p) for p in [Path(__file__), HERE/'full_v5_mechanism_report_r2.py', HERE/'OBSERVABILITY_CONTRACT_R2.json']},
        original_qc_script_sha256=digest(TASK/'qc_arm.py'), original_gate_script_sha256=digest(TASK/'cap180_gate.py'),
        limitations=['Corrected source binding does not satisfy the unchanged performance gate.',
                    'Zero retractions does not itself establish source identity or a causal latency saving.',
                    'The earlier 198.95-second retraction gap is not directly counted as performance benefit.'])
    write(HERE/'R1_VS_R2.json', result)
    print(json.dumps(dict(r2_source_binding=True, r2_gate=False, changed_conditions=changed_conditions,
        failed_conditions=result['remaining_failed_conditions'], additional_GPU_runs=0)))


if __name__ == '__main__':
    main()
