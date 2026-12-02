"""Patch the dense paged FA call in this isolated copy of SGLang."""
from pathlib import Path
import sys

def patch(source):
    anchor = "            else:\n                result = flash_attn_with_kvcache(\n                    q=q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim),\n                    k_cache=key_cache,\n                    v_cache=value_cache,"
    start = source.index("    def forward_extend(")
    end = source.index("    def forward_decode(", start)
    section = source[start:end]
    if section.count(anchor) != 1:
        raise RuntimeError("dense paged FA3 extend call changed")
    replacement = anchor.replace("                result = flash_attn_with_kvcache(\n","                from resident_fa3 import attend\n                result = attend(\n                    forward_batch, layer,\n")
    result = source[:start] + section.replace(anchor, replacement) + source[end:]
    compile(result, 'resident-flashattention_backend.py', 'exec')
    return result

if __name__ == '__main__':
    src, dst = map(Path,sys.argv[1:])
    if dst.resolve() == src.resolve():
        raise ValueError("target must be an isolated copy")
    dst.write_text(patch(src.read_text()))
