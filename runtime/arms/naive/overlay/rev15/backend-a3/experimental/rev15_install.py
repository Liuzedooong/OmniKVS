"""Single opt-in installation point; native arms never import codec modules."""
import os
import hashlib
from pathlib import Path
import sys

if os.getenv("OSDI_TP_STORAGE_SIZE") in ("2", "8"):
    module_dir = Path(os.environ["OSDI_TP_STORAGE_MODULE_DIR"])
    module = module_dir / "tp2_storage.py"
    if not module_dir.is_absolute() or hashlib.sha256(module.read_bytes()).hexdigest() != os.environ["OSDI_TP_STORAGE_MODULE_SHA256"]:
        raise RuntimeError("unreadable or unsealed TP2 storage helper")
    sys.path.insert(0, str(module_dir))
from rev15_config import Configuration, bind_compute_thread

_INSTALLED = False


def install_off_gate(cls, emit):
    original = cls._execute_and_commit_kv_backup
    if getattr(cls, '_rev15_off_gate', False):
        raise RuntimeError('Rev15 OFF gate already installed')

    def reject(tree, action, write_back=False):
        if (tree.tp_world_size != 1 or tree.pp_size != 1 or tree.linker is not None
                or tree.buffer_pipeline is not None
                or tree.cache_controller.write_policy != 'write_through'):
            raise RuntimeError('OFF gate requires TP1/PP1 native write-through cache')
        emit('rev15_backup_off_declined', requested_nodes=list(action.node_ids),
             write_back=bool(write_back), mode='OFF')
        return 0

    cls._execute_and_commit_kv_backup = reject
    cls._rev15_off_gate = True
    return original


def _verify_runtime_install(config, emit):
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import HybridCacheController
    original = HybridCacheController.__init__

    def init(controller, *args, **kwargs):
        original(controller, *args, **kwargs)
        from rev15_native import verify_private_binding
        verify_private_binding(config)
        entries = controller.mem_pool_host.entry_map
        names = {str(getattr(k, 'value', k)): type(v.host_pool).__module__ + '.'
                 + type(v.host_pool).__name__ for k, v in entries.items()}
        has_codec = [hasattr(v.host_pool, 'codec') for v in entries.values()]
        engine = controller.l2_transfer_engine
        if config.compressed:
            if not names or not all(has_codec) or not hasattr(engine, 'rev9_backup'):
                raise RuntimeError('compressed runtime did not install all expected pools')
        elif os.getenv('OSDI_PLAIN_NATIVE_HICHQ4') == '1':
            expected = {
                'kv': 'rev4_host_int4_paths.OptimizedMHAHost',
                'mamba': 'rev4_host_int4_paths.OptimizedMambaHost',
            }
            if names != expected or not all(has_codec) or any(
                    hasattr(engine, attr) for attr in ('rev9_backup', 'rev9_restore')):
                raise RuntimeError('native HICHQ4 pool or native transfer ownership differs')
        elif any(has_codec) or hasattr(engine, 'rev9_backup'):
            raise RuntimeError('native runtime unexpectedly contains compressed pools or pipeline')
        from rev15_budget import verify_controller
        verify_controller(controller, config, emit)
        emit('rev15_runtime_verified', mode=config.mode, pool_classes=names,
             native_pool=not config.compressed, compressed_pool=config.compressed,
             backup_off=config.mode == 'OFF')

    HybridCacheController.__init__ = init


def install():
    global _INSTALLED
    if _INSTALLED:
        raise RuntimeError('Rev15 cannot be installed twice')
    config = Configuration.from_env()
    effective = bind_compute_thread(config)
    from rev15_observability import install as observe, trace
    from rev15_native import load_private_binding
    load_private_binding(config, trace)
    if config.compressed:
        if os.environ.get('REV9_CODEC') != config.mode or os.environ.get('REV4_HOST_VARIANT') != config.mode:
            raise ValueError('all codec mode variables must agree with REV15_MODE')
        os.environ['REV9_BACKUP_MB'] = str(config.raw_pool_bytes // 1024**2)
        import rev9_async_host as v9
        from rev15_pipeline import prepare as prepare_pipeline, install_admission
        from rev15_restore import prepare as prepare_restore
        from rev15_lifecycle import install_native
        prepare_pipeline(v9, config)
        prepare_restore(v9, config)
        v9.install()
        install_admission()
        install_native()
    elif config.mode == 'OFF':
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        install_off_gate(UnifiedRadixCache, trace)
    _verify_runtime_install(config, trace)
    observe()
    if os.getenv("OSDI_TP_STORAGE_SIZE") in ("2", "8"):
        from tp2_storage import install as install_tp_storage
        install_tp_storage(config, trace)
    _INSTALLED = True
    trace('rev15_mode_installed', mode=config.mode, native_pool=not config.compressed,
          compressed_pool=config.compressed, backup_off=config.mode == 'OFF',
          foreground_effective_cpus=effective, codec_requested_cpus=config.codec_cpus,
          raw_pool_budget_bytes=config.raw_pool_bytes if config.compressed else 0,
          restore_budget_bytes=config.restore_bytes if config.compressed else 0,
          host_total_cap_bytes=config.host_total_cap_bytes,
          cpu_workers=config.cpu_workers if config.compressed else 0,
          cpu_total_threads=config.cpu_total_threads)

