"""Round18 dispatch; original input and baseline runtime remain unchanged."""
from hashlib import sha256
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
INPUTS=ROOT/'inputs-v10-tight220-cap180-20261205'
WIRE='f39d9ccec0ac1ad47dd8b6eb06d3af0255d0a5db206820f08fdf3f594ba856bd'
CAPACITY=dict(cap=180,high=140,low=96)
ORDER=['naive','raw']
BASELINE_SHA='7e2c8b41c19b305c87629ef4b237e1726360a1d13ac39fd6e9bb34052982f75b'
def read(p):return json.loads(Path(p).read_text())
def digest(p):return sha256(Path(p).read_bytes()).hexdigest()
def authority():
    r=read(HERE/'REQUEST.json')
    assert r['analysis_commit']=='3dcf66fe3e65a38c4c60b54b5738955c474d5c30'
    assert r['root_read_complete_and_accepted'] and r['scope']==ORDER and r['node']=='224'
    return dict(analysis_source_commit=r['analysis_commit'],request_sha256=digest(HERE/'REQUEST.json'),
        sequence=ORDER,wire_sha256=WIRE,uniform_capacity=CAPACITY,
        original_input_freeze_sha256=digest(INPUTS/'FREEZE_RECEIPT.json'),baseline_source_archive_sha256=BASELINE_SHA)
def validated_inputs():
    auth=authority();f=read(INPUTS/'FREEZE_RECEIPT.json');p=read(INPUTS/'profile.json')
    assert f['wire_sha256']==digest(f['workload'])==WIRE
    assert f['profile_sha256']==digest(INPUTS/'profile.json') and f['capacity_sha256']==digest(INPUTS/'capacity.json')
    assert tuple(p[k] for k in ['host_cap_mib_per_rank','host_pool_arg_gb_per_rank','ssd_gib','native_slots','recurrent_slots'])==(10240,8,180,393216,197)
    assert read(ROOT/'SOURCE_V09_FULL_V4_MANIFEST.json')['archive_sha256']==BASELINE_SHA
    return auth,f,p
