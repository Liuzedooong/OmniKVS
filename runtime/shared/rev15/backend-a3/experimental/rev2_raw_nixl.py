"""Native raw NIXL plus request instrumentation and native bounded L3 cleaning."""
import dataclasses
from e1_context_nixl import E1ContextNixl, install
from rev2_endpoint_guard import install as install_endpoint_guard
from sglang.srt.mem_cache.storage.nixl.hicache_nixl import HiCacheNixl


class Rev2RawNixl(E1ContextNixl):
    def __init__(self, config, factory_kwargs=None):
        extra = dict(config.extra_config or {})
        for field in ('backend_name', 'module_path', 'class_name', 'interface_v1'):
            extra.pop(field, None)
        allowed = {'use_direct_io', 'l3_cleaner_enabled',
                   'l3_cleaner_high_watermark', 'l3_cleaner_low_watermark'}
        if set(extra) - allowed or extra.get('use_direct_io') is not True:
            raise ValueError(f'unexpected rev2 raw configuration: {extra}')
        install()
        install_endpoint_guard()
        HiCacheNixl.__init__(self, dataclasses.replace(config, extra_config=extra))
        self._rank = config.tp_rank
        if self._l3_cleaner is not None:
            self._l3_cleaner.interval_sec = 5.0
