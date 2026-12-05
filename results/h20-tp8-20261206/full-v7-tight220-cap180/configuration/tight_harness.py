"""Original service lifecycle with common explicit180/140/96GiB launch inputs."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import signal
import sys

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('frozen_h20_dev_harness',HERE/'dev_harness.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
original_load=base.load_runner;original_mark=base.mark_use


def load_runner(source):
    runner=original_load(source)
    from tight_capacity import install
    install(runner)
    return runner


def mark_use(args,lane):
    original_mark(args,lane)
    path=args.out/lane/'EXTERNAL_HARNESS_USE.json';row=json.loads(path.read_text())
    row.update(tight220_external_capacity_launcher=str(Path(__file__).resolve()),
               tight220_external_capacity_launcher_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
               tight220_capacity_adapter_sha256=sha256((HERE/'tight_capacity.py').read_bytes()).hexdigest(),
               authorized_common_SSD_GiB=dict(cap=180,high=140,low=96))
    path.write_text(json.dumps(row,indent=2)+'\n')


base.load_runner=load_runner
base.mark_use=mark_use
if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt('owned stage terminated')))
    raise SystemExit(base.main())
