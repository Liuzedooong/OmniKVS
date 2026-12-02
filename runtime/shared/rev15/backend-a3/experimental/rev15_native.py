"""Load only the experiment's private production Rust ABI, without package edits."""
import hashlib
import importlib.util
from pathlib import Path
import sys

MODULE = 'sglang.srt.mem_cache.rust_tree_core.mem_cache'
_EXPECTED = None


def load_private_binding(config, emit):
    global _EXPECTED
    path = Path(__file__).resolve().parent / 'build/librev15_mem_cache.so'
    if not path.is_file():
        if config.compressed:
            raise RuntimeError('Rev15 private native ABI must be built before compressed startup')
        emit('rev15_native_binding_absent', mode=config.mode,
             reason='native development smoke only; formal runner requires private ABI')
        return None
    if MODULE in sys.modules:
        raise RuntimeError('native tree extension loaded before private Rev15 installation')
    # libtorch must be resident before the production PyO3 extension is loaded.
    import torch
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    spec = importlib.util.spec_from_file_location(MODULE, path)
    if spec is None or spec.loader is None:
        raise RuntimeError('cannot construct private native extension loader')
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE] = module
    try:
        spec.loader.exec_module(module)
        for method in ('rev15_conflict_node', 'rev15_pending_host_frames'):
            if not callable(getattr(module.RustUnifiedTreeCoreBinding, method, None)):
                raise RuntimeError('private native extension lacks production ABI: ' + method)
    except BaseException:
        sys.modules.pop(MODULE, None)
        raise
    _EXPECTED = (module, path, digest)
    emit('rev15_native_binding_loaded', mode=config.mode, path=str(path), sha256=digest,
         torch_version=torch.__version__, production_abi=True)
    return module


def verify_private_binding(config):
    if _EXPECTED is None:
        if config.compressed:
            raise RuntimeError('compressed runtime lacks verified private native binding')
        return
    module, path, digest = _EXPECTED
    from sglang.srt.mem_cache.rust_tree_core.extension import bindings
    if bindings is not module or sys.modules.get(MODULE) is not module:
        raise RuntimeError('runtime selected a different native tree extension')
    if Path(bindings.__file__).resolve() != path or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise RuntimeError('loaded private native path or file changed during initialization')
