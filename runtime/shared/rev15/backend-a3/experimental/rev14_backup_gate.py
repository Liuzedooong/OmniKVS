"""Static TP1 write-through backup admission gate for controlled Rev14 runs.

The OFF decision happens before the wrapped Rev9/native backup chain; no ACK
is invented. Other paths can submit backups, so the runner audits all traces.
"""
import os


def parse_flag(value):
    if value not in ('0', '1'):
        raise ValueError('REV14_BACKUP_OFF must be exactly 0 or 1')
    return value == '1'


def install_on(cls, trace, off):
    if type(off) is not bool:
        raise ValueError('backup gate flag must be bool')
    if getattr(cls, '_rev14_backup_gate_installed', False):
        raise RuntimeError('Rev14 backup gate already installed')
    original = cls._execute_and_commit_kv_backup
    count = 0
    scope_seen = False

    def wrapped(tree, action, write_back=False):
        nonlocal count, scope_seen
        if (getattr(tree, 'tp_world_size', None) != 1 or
                getattr(tree, 'pp_size', None) != 1 or
                not hasattr(tree, 'linker') or tree.linker is not None or
                not hasattr(tree, 'buffer_pipeline') or tree.buffer_pipeline is not None or
                getattr(getattr(tree, 'cache_controller', None), 'write_policy', None) != 'write_through'):
            raise RuntimeError('Rev14 gate requires TP1/PP1 write_through without linker or buffer pipeline')
        if not scope_seen:
            trace(event='rev14_backup_gate_scope_verified', off=off, tp=1, pp=1,
                  write_policy='write_through', linker=False, buffer_pipeline=False)
            scope_seen = True
        if off:
            count += 1
            trace(event='rev14_backup_declined', off=True, decline_count=count,
                  write_back=bool(write_back), chain_nodes=len(action.node_ids))
            return 0
        return original(tree, action, write_back=write_back)

    cls._execute_and_commit_kv_backup = wrapped
    cls._rev14_backup_gate_installed = True
    trace(event='rev14_backup_gate_installed', off=off, flag=int(off))


def install():
    off = parse_flag(os.environ.get('REV14_BACKUP_OFF'))
    from rev3_host_compressed_pool import trace
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    install_on(UnifiedRadixCache, trace, off)
