"""Round15 continuation: one Full-v7, then conditional Naive/Raw; locked Strong."""
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
INPUTS=HERE.parent/'inputs-v10-tight220-cap180-20261205'
WIRE='f39d9ccec0ac1ad47dd8b6eb06d3af0255d0a5db206820f08fdf3f594ba856bd'
CAPACITY=dict(cap=180,high=140,low=96)
ORDER=['full-v7','naive','raw']
EXPERIMENT='full-v7-tight220-cap180'


def read(p):return json.loads(Path(p).read_text())
def digest(p):return sha256(Path(p).read_bytes()).hexdigest()


def locked_strong():
    decision=read(HERE/'ANALYSIS_FULL_V7_DECISION.json')
    ref=decision['baseline_Strong_reused'];folder=Path(ref['folder'])
    for name,expected in ref['files'].items():assert digest(folder/name)==expected,name
    result=read(folder/'analysis/DELIVERY_RESULT.json')
    gate=read(folder/'analysis/GATE_RESULT.json')
    assert gate==result['gate'] and gate['pass_for_next_arm'] is True
    assert gate['experiment']=='tight220-cap180' and result['arm']=='strong-gg'
    assert result['elapsed_ns']==ref['elapsed_ns']==863818672753
    assert result['SSD_deleted_bytes']==144620650496
    assert result['wire_sha256']==WIRE and result['original_archive']['payload_verified'] is True
    assert result['original_archive']['sha256']==ref['original_archive_sha256']
    return result


def authority():
    path=HERE/'ANALYSIS_FULL_V7_DECISION.json';decision=read(path)
    assert decision['root_read_complete_and_accepted'] is True
    assert decision['source_commit']=='9f0dbfdfeb0b3ae8c4805fd92630090352d74aec'
    assert decision['single_new_Full_v7_GPU_run'] is True
    assert decision['wire_sha256']==WIRE
    assert decision['uniform_capacity_GiB']==CAPACITY
    assert decision['host_cap_mib_per_rank']==10240 and decision['host_pool_arg_gb_per_rank']==8
    strong=locked_strong()
    return dict(route_decision=str(path),route_sha256=digest(path),route_source_commit=decision['source_commit'],
        locked_Strong_reference=decision['baseline_Strong_reused'],host_cap_mib_per_rank=10240,
        host_pool_arg_gb_per_rank=8,wire_sha256=WIRE,uniform_capacity=CAPACITY,sequence=ORDER,
        original_Strong_gate_unchanged=strong['gate']['pass_for_next_arm'])


def validated_inputs():
    auth=authority();freeze=read(INPUTS/'FREEZE_RECEIPT.json');profile=read(INPUTS/'profile.json')
    assert freeze['wire_sha256']==WIRE
    assert profile['host_cap_mib_per_rank']==10240 and profile['host_pool_arg_gb_per_rank']==8
    assert profile['ssd_gib']==180 and profile['native_slots']==393216 and profile['recurrent_slots']==197
    assert freeze['profile_sha256']==digest(INPUTS/'profile.json')
    assert freeze['capacity_sha256']==digest(INPUTS/'capacity.json')
    assert profile==locked_strong()['profile']
    return auth,freeze,profile
