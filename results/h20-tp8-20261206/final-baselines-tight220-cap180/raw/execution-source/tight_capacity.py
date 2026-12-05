"""The same explicit physical SSD inputs for all four unchanged arm launchers."""
from functools import wraps
from hashlib import sha256
import json
from pathlib import Path

GIB = 1024**3
CAP, HIGH, LOW = 180, 140, 96


def apply(args, env, profile):
    assert profile['ssd_gib']==CAP and profile['host_cap_mib_per_rank']>0 and profile['host_pool_arg_gb_per_rank']>0
    assert profile['native_slots']==393216 and profile['recurrent_slots']==197
    assert 0 < LOW < HIGH < CAP
    args=list(args);env=dict(env)
    env.update(OSDI_SSD_CAP_GIB=str(CAP),OSDI_SSD_HIGH_GIB=str(HIGH),OSDI_SSD_LOW_GIB=str(LOW))
    index=args.index('--hicache-storage-backend-extra-config')+1
    storage=json.loads(args[index])
    # The underlying cleaner takes percentages; the Rev18 observer/owned-dir
    # cleaner uses the matching absolute GiB environment values.
    storage.update(l3_cleaner_high_watermark=100*HIGH/CAP,l3_cleaner_low_watermark=100*LOW/CAP)
    args[index]=json.dumps(storage)
    return args,env


def install(runner):
    original=runner.materialize
    if getattr(original,'_tight220_capacity',False):raise RuntimeError('capacity adapter installed twice')
    @wraps(original)
    def materialize(destination,arm,profile,budget,cpus,port,independent=False,*,replay=False):
        assert arm in {'raw','naive','strong-gg','full'}
        args,env=original(destination,arm,profile,budget,cpus,port,independent,replay=replay)
        before_args=list(args);before_env=dict(env)
        args,env=apply(args,env,profile)
        assert {k for k in before_env.keys()|env.keys() if before_env.get(k)!=env.get(k)} <= {
            'OSDI_SSD_CAP_GIB','OSDI_SSD_HIGH_GIB','OSDI_SSD_LOW_GIB'}
        index=args.index('--hicache-storage-backend-extra-config')+1
        assert all(a==b for i,(a,b) in enumerate(zip(before_args,args)) if i!=index)
        before_storage=json.loads(before_args[index]);after_storage=json.loads(args[index])
        assert {k for k in before_storage.keys()|after_storage.keys() if before_storage.get(k)!=after_storage.get(k)} <= {
            'l3_cleaner_high_watermark','l3_cleaner_low_watermark'}
        receipt=dict(schema='tight220_uniform_external_capacity_v1',arm=arm,
            capacity_bytes=CAP*GIB,high_bytes=HIGH*GIB,low_bytes=LOW*GIB,
            host_cap_mib_per_rank=profile['host_cap_mib_per_rank'],host_pool_arg_gb_per_rank=profile['host_pool_arg_gb_per_rank'],
            backend_high_percent=100*HIGH/CAP,backend_low_percent=100*LOW/CAP,
            launcher=str(Path(__file__).resolve()),launcher_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
            baseline_worker_source_modified=False,other_command_and_policy_parameters_unchanged=True)
        target=Path(destination)/'TIGHT220_CAPACITY.json'
        assert not target.exists();target.write_text(json.dumps(receipt,indent=2)+'\n')
        command=Path(destination)/'command.json'
        pending=command.with_suffix('.json.incoming')
        pending.write_text(json.dumps(dict(args=args,env=env),sort_keys=True,indent=2)+'\n')
        pending.replace(command)
        return args,env
    materialize._tight220_capacity=True
    runner.materialize=materialize

