"""Read the latest explicit Path2 and Host-budget decisions."""
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parent / 'inputs-v10-tight220-cap180-20261205'
WIRE = 'f39d9ccec0ac1ad47dd8b6eb06d3af0255d0a5db206820f08fdf3f594ba856bd'
CAPACITY = dict(cap=180, high=140, low=96)
ORDER = ['strong-gg', 'full-v5', 'naive', 'raw']


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def authority():
    route_path = HERE / 'ANALYSIS_PATH2_DECISION.json'
    host_path = HERE / 'HOST_PROFILE_DECISION.json'
    route, host = read(route_path), read(host_path)
    assert route['root_read_complete_and_accepted'] is True
    assert re.fullmatch('[0-9a-f]{40}', route['source_commit'])
    assert host['approved'] is True and re.fullmatch('[0-9a-f]{40}', host['source_commit'])
    for key in ('host_cap_mib_per_rank', 'host_pool_arg_gb_per_rank'):
        assert type(host[key]) is int and host[key] > 0
    return dict(route_decision=str(route_path), route_sha256=digest(route_path),
        route_source_commit=route['source_commit'], Host_decision=str(host_path),
        Host_decision_sha256=digest(host_path), Host_source_commit=host['source_commit'],
        host_cap_mib_per_rank=host['host_cap_mib_per_rank'],
        host_pool_arg_gb_per_rank=host['host_pool_arg_gb_per_rank'],
        wire_sha256=WIRE, uniform_capacity=CAPACITY, sequence=ORDER)


def validated_inputs():
    auth = authority()
    freeze = read(INPUTS / 'FREEZE_RECEIPT.json')
    profile = read(INPUTS / 'profile.json')
    assert freeze['wire_sha256'] == WIRE and freeze['authorization'] == auth
    assert profile['host_cap_mib_per_rank'] == auth['host_cap_mib_per_rank']
    assert profile['host_pool_arg_gb_per_rank'] == auth['host_pool_arg_gb_per_rank']
    assert profile['ssd_gib'] == 180 and profile['native_slots'] == 393216 and profile['recurrent_slots'] == 197
    assert freeze['profile_sha256'] == digest(INPUTS / 'profile.json')
    assert freeze['capacity_sha256'] == digest(INPUTS / 'capacity.json')
    return auth, freeze, profile
