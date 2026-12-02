"""CPU-only import and observer-install smoke inside the selected SGLang image.

Set PYTHONPATH to bench/checkpoint and bench/observability. Disable CUDA and
mount either the guard or strong source onto the ordinary native source path.
No model is loaded and no GPU work is started.
"""
import hashlib
import inspect
import json
import os
import tempfile
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.pop('REV15_MODE', None)
with tempfile.TemporaryDirectory(prefix='checkpoint-smoke-') as td:
    os.environ['REV17_TRACE'] = str(Path(td)/'observe.jsonl')
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore
    import checkpoint_select
    import checkpoint_observe
    native = Path(inspect.getsourcefile(UnifiedRadixCache))
    old = RustUnifiedTreeCore.insert_host
    checkpoint_observe.install()
    if RustUnifiedTreeCore.insert_host is old:
        raise RuntimeError('observer failed to wrap RustUnifiedTreeCore.insert_host')
    event = json.loads(Path(os.environ['REV17_TRACE']).read_text().strip())
    if event['event'] != 'checkpoint_observe_installed':
        raise RuntimeError('observer install event missing')
    print(json.dumps({'status':'PASS','cuda_visible_devices':os.environ['CUDA_VISIBLE_DEVICES'],
        'native_path':str(native),'native_sha256':hashlib.sha256(native.read_bytes()).hexdigest(),
        'selector_path':inspect.getsourcefile(checkpoint_select),
        'observer_path':inspect.getsourcefile(checkpoint_observe),
        'insert_host_wrapped':True,'observer_event':event['event']},sort_keys=True))
