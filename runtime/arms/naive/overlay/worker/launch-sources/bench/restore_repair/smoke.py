"""CPU-only post-sitecustomize verification; no model, GPU or service.

The launcher must set all normal observer env vars, actual REV15_MODE,
OSDI_RESTORE_POLICY and expected module SHA/path before Python starts, because
sitecustomize installs the backend and checks the effective module at startup.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import torch

if torch.cuda.is_initialized():raise RuntimeError('smoke must not initialize CUDA')
mode=os.environ['REV15_MODE'];policy=os.environ['OSDI_RESTORE_POLICY']
expected=os.environ['OSDI_RESTORE_EXPECTED_SHA']
from rev15_native import verify_private_binding
from rev15_config import Configuration
verify_private_binding(Configuration.from_env())
trace=Path(os.environ['REV15_TRACE'])
rows=[json.loads(line) for line in trace.read_text().splitlines()]
event='osdi_restore_module_not_applicable' if mode=='NATIVE_RAW' else 'osdi_restore_module_verified'
matches=[r for r in rows if r.get('event')==event and r.get('pid')==os.getpid()]
if len(matches)!=1 or matches[0].get('policy')!=policy:
    raise RuntimeError('missing effective restore startup evidence')
if mode=='NATIVE_RAW':
    if 'rev15_restore' in sys.modules or matches[0].get('expected_sha256')!=expected:
        raise RuntimeError('raw restore import check failed')
else:
    module=sys.modules.get('rev15_restore')
    if module is None or hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()!=expected:
        raise RuntimeError('loaded restore module SHA mismatch')
    if matches[0].get('sha256')!=expected:raise RuntimeError('restore trace SHA mismatch')
from sglang.srt.mem_cache.rust_tree_core.extension import bindings
binding=Path(bindings.__file__).resolve()
print(json.dumps({'status':'PASS','mode':mode,'policy':policy,'effective_sha256':expected,
                  'restore_event':event,'raw_restore_imported':'rev15_restore' in sys.modules,
                  'native_path':str(binding),'native_sha256':hashlib.sha256(binding.read_bytes()).hexdigest(),
                  'cuda_initialized':torch.cuda.is_initialized()},sort_keys=True))
