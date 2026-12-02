"""Stage the mixed-format consumer in a private experiment overlay."""
from pathlib import Path
import sys


def patch_attention(source):
    old = 'def _packed_row(obj, work, layer_id, kwargs, query, table, seq):'
    if source.count(old) != 1:
        raise ValueError("unexpected workspace consumer")
    return source.replace(old, '''from mirror_attention import packed_row as _packed_row


def _workspace_only_row(obj, work, layer_id, kwargs, query, table, seq):''')


if __name__ == "__main__":
    src, dst = map(Path, sys.argv[1:])
    body = patch_attention(src.read_text())
    compile(body, str(dst), "exec")
    dst.write_text(body)
