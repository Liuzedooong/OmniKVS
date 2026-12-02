"""Generate read-only overlays against the authoritative installed SGLang source."""
from pathlib import Path
import sys


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"source signature changed: {old}")
    return text.replace(old, new)


def convert(kind, source):
    if kind == "scheduler":
        anchor = "        flush_trace_batch(batch.reqs)\n        snapshot = self.publish_load_snapshot"
        return replace(source, anchor,
                       "        from resident import after_batch\n"
                       "        after_batch(self, batch)\n" + anchor)
    if kind == "base_prefix_cache":
        anchor = "        allocator = self.token_to_kv_pool_allocator\n        row = self.req_to_token_pool.req_to_token[kv.req_pool_idx]"
        source = replace(source, anchor,
                         "        from resident import clip_ranges\n"
                         "        ranges = clip_ranges(kv, ranges)\n" + anchor)
        anchor = "    def evictable_size(self):\n"
        spot = "        KV went into the tree first. Drop per-request state kept outside the tree.\"\"\"\n\n"
        source = replace(source, spot, spot.rstrip() + "\n"
                         "        from resident import released\n"
                         "        released(req)\n\n")
        return source
    if kind == "triton_backend":
        anchor = "        self.decode_attention_fwd(\n            q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),"
        return replace(source, anchor,
                       "        from resident import decode as resident_decode\n"
                       "        if resident_decode(self, layer, forward_batch, q, o, kv_indptr, kv_indices,\n"
                       "                           attn_logits, k_descale, v_descale, logits_soft_cap, sinks,\n"
                       "                           score_mod, aux_tensors):\n"
                       "            return o\n" + anchor)
    raise KeyError(kind)


def build(kind, src, dst):
    text = convert(kind, src.read_text())
    compile(text, str(dst), "exec")
    dst.write_text(text)


if __name__ == "__main__":
    build(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
