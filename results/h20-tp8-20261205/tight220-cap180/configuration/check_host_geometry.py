"""Evaluate unchanged source Geometry.budget; never materialize or launch an arm."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
import time


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def load_geometry(source, name):
    sys.path.insert(0, str(source))
    spec = importlib.util.spec_from_file_location(name, source / 'osdi_tp8_geometry.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def evaluate(module, profile, arm):
    g = module.profile_geometry()
    frames = g.raw_frames() if arm == 'raw' else g.frames()
    kv = frames['k'] + frames['v']
    state = frames['temporal'] + frames['conv']
    flag = profile['host_pool_arg_gb_per_rank'] * 10**9
    kv_bytes = flag * module.HOST_KV_PERCENT[arm] // 100
    pages = kv_bytes // kv + 1
    state_slots = (flag - kv_bytes) // state + 1
    charged = (pages * kv + state_slots * state +
        (64 + (module.RAW_POOL_MIB + module.RESTORE_POOL_MIB if module.WORKSPACE_MIB[arm] else 0)) * module.MIB)
    row = dict(arm=arm, host_cap_mib_per_rank=profile['host_cap_mib_per_rank'],
        host_pool_arg_gb_per_rank=profile['host_pool_arg_gb_per_rank'],
        host_pool_flag_decimal_bytes=flag, KV_percent=module.HOST_KV_PERCENT[arm],
        KV_page_bytes=kv, state_slot_bytes=state,
        Host_KV_pages=pages, Host_token_slots=pages * module.PAGE,
        required_native_token_slots=profile['native_slots'],
        Host_Mamba_slots=state_slots, required_more_than_max_running_requests=profile['max_running_requests'],
        KV_geometry_pass=pages * module.PAGE > profile['native_slots'],
        state_geometry_pass=state_slots > profile['max_running_requests'],
        charged_bytes_per_rank=charged, charged_GiB_per_rank=charged / module.GIB,
        minimum_integer_host_cap_MiB=(charged + module.MIB - 1) // module.MIB)
    try:
        budget = g.budget(profile, arm=arm)
        assert budget['host_charged_per_rank'] == charged
        assert budget['host_kv_pages_per_rank'] == pages and budget['host_states_per_rank'] == state_slots
        row.update(original_contract_pass=True, original_budget=budget, error=None)
    except ValueError as error:
        row.update(original_contract_pass=False, error=str(error))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-source', type=Path, required=True)
    p.add_argument('--full-source', type=Path, required=True)
    p.add_argument('--profile', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    baseline, full = a.baseline_source.resolve(), a.full_source.resolve()
    shared = ['osdi_tp8_geometry.py', 'h20_rolling_policy.py', 'config/qwen35-122b.json']
    source_hashes = {name: dict(baseline=digest(baseline / name), full=digest(full / name)) for name in shared}
    assert all(v['baseline'] == v['full'] for v in source_hashes.values())
    modules = dict(baseline=load_geometry(baseline, 'baseline_geometry'),
                   full=load_geometry(full, 'full_geometry'))
    profile = read(a.profile)
    assert profile['native_slots'] == 393216 and profile['recurrent_slots'] == 197
    assert profile['host_cap_mib_per_rank'] == 6144 and profile['host_pool_arg_gb_per_rank'] == 4
    assert profile['ssd_gib'] == 180
    arms = ['raw', 'strong-gg', 'full', 'naive']
    def all_arms(value):
        return {arm: evaluate(modules['full' if arm == 'full' else 'baseline'], value, arm) for arm in arms}
    requested = all_arms(profile)
    # These are budget calculations for possible advisor corrections, not
    # alternate configured experiments or dispatch authorizations.
    alternatives = []
    for cap_gib in (8, 9, 10):
        for pool_arg in (7, 8):
            rows = all_arms(dict(profile, host_cap_mib_per_rank=cap_gib * 1024,
                                 host_pool_arg_gb_per_rank=pool_arg))
            alternatives.append(dict(host_cap_GiB_per_rank=cap_gib, host_pool_arg_gb_per_rank=pool_arg,
                all_four_original_contracts_pass=all(r['original_contract_pass'] for r in rows.values()),
                minimum_uniform_host_cap_MiB=max(r['minimum_integer_host_cap_MiB'] for r in rows.values()),
                arms=rows, selected_or_authorized=False))
    raw_integer_sweep = {str(flag): evaluate(modules['baseline'],
        dict(profile, host_pool_arg_gb_per_rank=flag), 'raw') for flag in range(1, 9)}
    assert all(not r['original_contract_pass'] for r in raw_integer_sweep.values())
    assert all(r['charged_bytes_per_rank'] > 6144 * 1024**2 for r in raw_integer_sweep.values()
               if r['KV_geometry_pass'] and r['state_geometry_pass'])
    # Pool >=9 grows monotically beyond the already-over-cap 7/8 budgets.
    result = dict(schema='cap180_original_Host_geometry_CPU_v1', epoch=time.time(),
        requested_configuration_pass=all(r['original_contract_pass'] for r in requested.values()),
        ready_for_GPU=False, original_contracts_unmodified=True,
        GPU_runs=0, remote_calls=0, models_loaded=0, source_hashes=source_hashes,
        baseline_source=str(baseline), full_source=str(full), requested_profile=profile,
        requested_profile_sha256=digest(a.profile), requested_arms=requested,
        Raw_integer_pool_args_at_requested6GiB=raw_integer_sweep,
        alternative_uniform_budget_calculations=alternatives,
        source_evidence=dict(profile_positive_integers='osdi_tp8_geometry.py:139',
            argument_decimal_GB='osdi_tp8_geometry.py:151',
            KV_and_state_allocation='osdi_tp8_geometry.py:152',
            native_and_state_guard='osdi_tp8_geometry.py:157',
            total_Host_cap_guard='osdi_tp8_geometry.py:158'),
        limits=['Host pool argument uses decimal 10^9 bytes, not 2^30 GiB.',
            'Raw KV+Mamba frames are uncompressed; other arms use their original compressed frame sizes.',
            'Budgets are CPU source calculations, not GPU allocations or performance measurements.',
            'No alternative profile selected; analysis side must revise the common requested budget.'])
    assert not any(name == 'torch' or name.startswith('torch.') for name in sys.modules)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(requested_configuration_pass=result['requested_configuration_pass'],
        requested_arms={k:v['original_contract_pass'] for k,v in requested.items()},
        alternatives=[{k:v for k,v in row.items() if k != 'arms'} for row in alternatives],
        output=str(a.output)), ensure_ascii=False))
    return 0 if result['requested_configuration_pass'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
