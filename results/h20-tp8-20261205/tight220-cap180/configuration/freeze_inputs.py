"""Freeze only the explicitly selected common profile; reuse the identical wire."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time

from experiment import HERE, INPUTS, authority, read, digest


def write_immutable(path, value):
    raw = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n').encode()
    if path.exists():
        assert path.read_bytes() == raw, 'Existing frozen input differs: ' + str(path)
    else:
        path.write_bytes(raw)


def main():
    auth = authority()
    parent = HERE.parent / 'inputs-v10-tight220-cap76-20261205'
    prior = read(parent / 'FREEZE_RECEIPT.json')
    profile = read(parent / 'profile.json')
    profile.update(host_cap_mib_per_rank=auth['host_cap_mib_per_rank'],
        host_pool_arg_gb_per_rank=auth['host_pool_arg_gb_per_rank'], ssd_gib=180)
    capacity = dict(schema='tight220_uniform_capacity_v2', apply_to_arms=['raw','strong-gg','full','naive'],
        host_total_mib_per_rank=profile['host_cap_mib_per_rank'],
        host_pool_arg_gb_per_rank=profile['host_pool_arg_gb_per_rank'],
        native_slots_per_rank=393216, mamba_slots_per_rank=197,
        ssd_cap_gib=180, ssd_high_gib=140, ssd_low_gib=96,
        ssd_backend_high_percent=100*140/180, ssd_backend_low_percent=100*96/180,
        source_policy='Common external profile only; original three baselines and Full-v5 source unchanged')
    INPUTS.mkdir(exist_ok=True)
    write_immutable(INPUTS / 'profile.json', profile)
    write_immutable(INPUTS / 'capacity.json', capacity)
    wire = Path(prior['workload'])
    assert digest(wire) == auth['wire_sha256'] and wire.stat().st_size == prior['wire_bytes']
    link = INPUTS / wire.name
    if link.exists() or link.is_symlink():
        assert link.resolve() == wire.resolve()
    else:
        link.symlink_to(wire)
    mounts = INPUTS / 'baseline-runtime-mounts.json'
    if mounts.exists():
        assert mounts.read_bytes() == (parent / mounts.name).read_bytes()
    else:
        shutil.copyfile(parent / mounts.name, mounts)
    freeze = dict(prior)
    freeze.update(schema='tight220_cap180_freeze_receipt_v1', authorization=auth,
        profile=str(INPUTS / 'profile.json'), profile_sha256=digest(INPUTS / 'profile.json'),
        uniform_capacity=str(INPUTS / 'capacity.json'), capacity_sha256=digest(INPUTS / 'capacity.json'),
        prior_freeze_receipt=str(parent / 'FREEZE_RECEIPT.json'), prior_freeze_sha256=digest(parent / 'FREEZE_RECEIPT.json'),
        local_wire_reference=str(link), wire_bytes_reused_without_copy=True,
        uniform_capacity_changed_only='Latest explicit common Host profile and 180/140/96GiB SSD; all old inputs/results immutable')
    write_immutable(INPUTS / 'FREEZE_RECEIPT.json', freeze)
    request = dict(schema='cap180_authorized_execution_v1', approved=True, authorization=auth,
        sequence=auth['sequence'], wire_sha256=auth['wire_sha256'], uniform_capacity_GiB=auth['uniform_capacity'],
        profile=profile, GPU_short=False, automatic_retry=False, root_only_runtime_owner=True)
    write_immutable(HERE / 'REQUEST.json', request)
    write_immutable(HERE / 'HUMAN_AUTHORIZATION.json', request)
    print(json.dumps(dict(inputs=str(INPUTS), wire_sha256=auth['wire_sha256'], profile=profile)))


if __name__ == '__main__':
    main()
