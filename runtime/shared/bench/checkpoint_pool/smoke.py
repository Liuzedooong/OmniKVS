"""Post-sitecustomize CPU smoke using the actual per-run module mounts.

Run only with the production-derived environment; caller supplies writable
scratch trace/cache locations and disables GPU access. No model is loaded.
"""
import hashlib,json,os,runpy,sys
from pathlib import Path
import torch
if torch.cuda.is_initialized():raise RuntimeError('CPU smoke unexpectedly initialized CUDA')
runpy.run_path('/work/bench/restore_repair/smoke.py',run_name='__main__')
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.mem_cache.pool_host.group import HostPoolGroup
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
trace=Path(os.environ['REV15_TRACE']);rows=[json.loads(x) for x in trace.read_text().splitlines()]
rows=[x for x in rows if x.get('event')=='osdi_pool_observer_verified' and x.get('pid')==os.getpid()]
manifest_json=os.environ.get('OSDI_POOL_OBSERVER_MANIFEST')
if manifest_json:
    expected=json.loads(manifest_json)
    if len(rows)!=1 or rows[0].get('observer')!=expected:raise RuntimeError('scheduler observer verification absent')
    import pool_observe
    if not getattr(UnifiedRadixCache,'_host_pool_observer_installed',False):raise RuntimeError('cache observer not installed')
    if not hasattr(HostPoolGroup.alloc,'__wrapped__') or not hasattr(MambaPoolHost.alloc,'__wrapped__'):
        raise RuntimeError('pool allocator observer missing')
    if os.path.realpath(pool_observe.__file__)!=os.path.realpath(expected['helper_target']):raise RuntimeError('helper path differs')
    if hashlib.sha256(Path(pool_observe.__file__).read_bytes()).hexdigest()!=expected['helper_sha256']:raise RuntimeError('helper SHA differs')
else:
    if rows or 'pool_observe' in sys.modules or getattr(UnifiedRadixCache,'_host_pool_observer_installed',False):raise RuntimeError('observer enabled in off smoke')
print(json.dumps({'status':'PASS','mode':os.environ['REV15_MODE'],'pool_observer':'on' if manifest_json else 'off',
                  'observer_event_count':len(rows),'cuda_initialized':torch.cuda.is_initialized()},sort_keys=True))
