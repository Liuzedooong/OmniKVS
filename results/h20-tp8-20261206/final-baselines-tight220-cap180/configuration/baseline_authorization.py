"""Independent Round18 permission; never modifies a historical result or gate."""
from experiment import HERE,ROOT,WIRE,CAPACITY,ORDER,BASELINE_SHA,read,digest,validated_inputs
EXPERIMENT='final-baselines-tight220-cap180'
FULL=ROOT/'full-v9-tight220-cap180/arms/full-v9'
STRONG=ROOT/'full-v5-tight220-cap180/arms/strong-gg'
def authorize(arm,ready=None):
    assert arm in ORDER
    auth,freeze,profile=validated_inputs();full=read(FULL/'analysis/DELIVERY_RESULT.json');gate=read(FULL/'analysis/GATE_RESULT.json')
    assert full['gate']==gate and full['original_archive']['payload_verified'] is True
    assert full['wire_sha256']==WIRE and full['profile']==profile
    assert {k for k,v in gate['conditions'].items() if v is not True}=={'SSD_deleted_at_most2GiB','SSD_deletion_reduction_at_least90percent'}
    assert read(FULL/'DATA_PUBLISHED.json')['archive_sha256']==full['original_archive']['sha256']
    strong=read(STRONG/'analysis/DELIVERY_RESULT.json')
    assert strong['gate']['pass_for_next_arm'] is True and strong['profile']==profile
    release=read(HERE/'CPU_RELEASE_READY.json')
    assert release['ready'] and release['authorization']==auth
    assert release['baseline_source_archive_sha256']==BASELINE_SHA and release['reused_original_baseline_runtime_CPU_proofs']
    prior=None
    if arm=='raw':
        folder=HERE/'arms/naive';result=read(folder/'analysis/DELIVERY_RESULT.json');prior=read(folder/'analysis/GATE_RESULT.json')
        assert result['arm']=='naive' and result['run']=='h20-20261206-final-baselines-tight220-cap180-naive-v01'
        assert result['gate']==prior
        assert prior['pass_for_next_arm'] and prior['next_arm']=='raw' and prior['experiment']==EXPERIMENT
        assert result['profile']==profile and result['wire_sha256']==WIRE and result['original_archive']['payload_verified']
        for name in ['LIGHTWEIGHT_PUBLISHED.json','DATA_PUBLISHED.json']:
            assert read(folder/name)['archive_sha256']==result['original_archive']['sha256']
        assert read(folder/'LIGHTWEIGHT_PUBLISHED.json')['gate']==prior
        assert read(folder/'DATA_PUBLISHED.json')['complete_original_receipts'] is True
    binding=dict(analysis_authority=auth,arm=arm,order=ORDER,Full_original_gate_sha256=digest(FULL/'analysis/GATE_RESULT.json'),
        Full_original_gate_pass=False,Full_original_gate_unchanged=True,Full_result_sha256=digest(FULL/'analysis/DELIVERY_RESULT.json'),
        Strong_result_sha256=digest(STRONG/'analysis/DELIVERY_RESULT.json'),
        prior_Naive_gate_sha256=digest(HERE/'arms/naive/analysis/GATE_RESULT.json') if prior else None,
        baseline_source_archive_sha256=BASELINE_SHA,admission='Round18 dispatch permission; not a rewritten Full performance gate')
    if ready is not None:
        assert ready['dispatch_authorization']==binding and ready['arm']==arm and ready['experiment']==EXPERIMENT
        assert ready['workload_sha256']==WIRE and ready['source_archive_sha256']==BASELINE_SHA
        assert ready['source_receipt']=='SOURCE_H20_20261205_V09_FULL_V4.json'
        assert ready['uniform_capacity']==CAPACITY and ready['formal_requests']==220
        assert ready['compiler_cache']['compiler_candidate_reuse'] is False and ready['compiler_cache']['seed'] is None
        assert ready['plan']['node']=='224' and ready['plan']['run']=='h20-20261206-final-baselines-tight220-cap180-'+arm+'-v01'
    return binding
