"""Model, per-shard layout and cache accounting for the pinned SGLang worker."""
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from math import prod
from pathlib import Path
import json

MIB = 1024**2
GIB = 1024 * MIB
PAGE = 256
HOST_KV_PERCENT = {"raw": 80, "naive": 86, "strong-gg": 86, "full": 86}
WORKSPACE_MIB = {"raw": 0, "naive": 0, "strong-gg": 512, "full": 512}
RESTORE_CREDIT_MIB = 896
RESTORE_WAVE_MIB = 128
PROFILE_FIELDS = {
    "native_slots", "recurrent_slots", "context", "max_running_requests",
    "host_pool_arg_gb_per_rank", "host_cap_mib_per_rank", "ssd_gib",
    "hbm_headroom_mib_per_rank", "cpu_threads_per_rank", "shm_gib",
}
ALIGN = 4096
GROUP = 256
MODEL_REVISION = "dc4d348443bc740c68e2d77492492c11606384d5"
MODEL_CONFIG_SHA = "af07d0423658865afb52bd0d6fd3c2cc45d988425b76193467fd19129655cecd"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def round_up(size, alignment):
    return (size + alignment - 1) // alignment * alignment


def frame_bytes(elements):
    require(elements > 0 and elements % GROUP == 0, "unaligned HICHQ4 frame")
    return round_up(ALIGN + elements // 2 + elements // GROUP * 4, ALIGN)


@dataclass(frozen=True)
class Geometry:
    tp: int
    q_global: int
    kv_global: int
    width: int
    dense_ids: tuple
    gdn_ids: tuple
    gdn_key_heads: int
    gdn_value_heads: int
    gdn_key_dim: int
    gdn_value_dim: int
    conv_kernel: int
    context: int
    vocab: int

    @classmethod
    def from_bytes(cls, data, tp, *, pinned=False):
        if pinned:
            require(sha256(data).hexdigest() == MODEL_CONFIG_SHA, "unexpected 122B config revision")
        config = json.loads(data)
        c = config.get("text_config", config)
        layers = c["layer_types"]
        dense = tuple(i for i, kind in enumerate(layers) if kind == "full_attention")
        gdn = tuple(i for i, kind in enumerate(layers) if kind == "linear_attention")
        require(len(layers) == c["num_hidden_layers"] == len(dense) + len(gdn),
                "invalid hybrid layer mapping")
        q, kv = c["num_attention_heads"], c["num_key_value_heads"]
        k, v = c["linear_num_key_heads"], c["linear_num_value_heads"]
        require(tp > 0 and min(q, kv, k, v) > 0 and not (q % tp or k % tp or v % tp)
                and max(kv, tp) % min(kv, tp) == 0, "unsupported SGLang head sharding")
        geometry = cls(tp, q, kv, c["head_dim"], dense, gdn, k // tp, v // tp,
                       c["linear_key_head_dim"], c["linear_value_head_dim"],
                       c["linear_conv_kernel_dim"], c["max_position_embeddings"], c["vocab_size"])
        require(geometry.q_heads % geometry.kv_heads == 0
                and geometry.gdn_value_heads % geometry.gdn_key_heads == 0,
                "local query/value heads must respect grouped head layout")
        require(c.get("dtype", c.get("torch_dtype")) == "bfloat16"
                and c["mamba_ssm_dtype"] == "float32", "unexpected cache precision")
        if pinned:
            require((tp, len(dense), len(gdn), q, kv, geometry.width) == (8, 12, 36, 32, 2, 256)
                    and config["architectures"] == ["Qwen3_5MoeForConditionalGeneration"],
                    "unsupported 122B architecture")
        return geometry

    @property
    def q_heads(self):
        return self.q_global // self.tp

    @property
    def kv_heads(self):
        return max(1, self.kv_global // self.tp)

    @property
    def kv_replicas(self):
        return max(1, self.tp // self.kv_global)

    @property
    def conv_groups(self):
        key = self.gdn_key_heads * self.gdn_key_dim
        return key, key, self.gdn_value_heads * self.gdn_value_dim

    @property
    def conv(self):
        return sum(self.conv_groups), self.conv_kernel - 1

    @property
    def temporal(self):
        return self.gdn_value_heads, self.gdn_value_dim, self.gdn_key_dim

    def head_ids(self, rank):
        require(0 <= rank < self.tp, "invalid TP rank")
        return {"q": list(range(rank * self.q_heads, (rank + 1) * self.q_heads)),
                "kv": list(range(rank * self.kv_heads // self.kv_replicas,
                                 rank * self.kv_heads // self.kv_replicas + self.kv_heads))}

    def raw_frames(self):
        dense = len(self.dense_ids) * PAGE * self.kv_heads * self.width * 2
        return {"k": dense, "v": dense,
                "temporal": len(self.gdn_ids) * prod(self.temporal) * 4,
                "conv": len(self.gdn_ids) * prod(self.conv) * 2}

    def frames(self):
        raw = self.raw_frames()
        return {key: frame_bytes(size // (4 if key == "temporal" else 2))
                if key != "conv" else size for key, size in raw.items()}

    def receipt(self):
        return dict(q_heads=self.q_heads, kv_heads=self.kv_heads, width=self.width,
                    kv_replicas=self.kv_replicas, dense_ids=self.dense_ids, gdn_ids=self.gdn_ids,
                    gdn_key_heads=self.gdn_key_heads, gdn_value_heads=self.gdn_value_heads,
                    temporal_shape=self.temporal, conv_shape=self.conv, conv_groups=self.conv_groups,
                    ranks={rank: self.head_ids(rank) for rank in range(self.tp)},
                    raw_bytes=self.raw_frames(), compressed_bytes=self.frames())

    def budget(self, profile, *, arm="full"):
        require(set(profile) == PROFILE_FIELDS and all(type(n) is int and n > 0 for n in profile.values()),
                "profile must use the positive integer fields in config/h20.json")
        raw, stored = self.raw_frames(), self.frames()
        slots, states = profile["native_slots"], profile["recurrent_slots"]
        require(slots > PAGE and slots % PAGE == 0 and states > profile["max_running_requests"],
                "invalid native pool geometry")
        require(0 < profile["context"] <= self.context,
                "invalid prefill/context geometry")
        require(profile["context"] + PAGE <= slots, "pool must hold a full context")
        backing = raw if arm == "raw" else stored
        kv_frame = backing["k"] + backing["v"]
        state_frame = backing["temporal"] + backing["conv"]
        host_flag = profile["host_pool_arg_gb_per_rank"] * 10**9
        kv_host = host_flag * HOST_KV_PERCENT[arm] // 100
        kv_pages = kv_host // kv_frame + 1
        state_slots = (host_flag - kv_host) // state_frame + 1
        host_bytes = (kv_pages * kv_frame + state_slots * state_frame
                      + (64 + (1024 + 704 if WORKSPACE_MIB[arm] else 0)) * MIB)
        require(kv_pages * PAGE > slots and state_slots > profile["max_running_requests"], "Host pool too small for native cache")
        require(host_bytes <= profile["host_cap_mib_per_rank"] * MIB, "Host charged backing exceeds cap")
        graph = 128 if arm == "full" else 0
        slab = WORKSPACE_MIB[arm] - graph
        # Payload budget is used for SSD-pressure planning. It counts replicas
        # because each rank owns an independent file namespace.
        return dict(host_charged_per_rank=host_bytes, host_charged_global=host_bytes * self.tp,
                    host_kv_pages_per_rank=kv_pages, host_states_per_rank=state_slots,
                    ssd_cap_bytes=profile["ssd_gib"] * GIB,
                    all_rank_page_bytes=kv_frame * self.tp,
                    all_rank_checkpoint_bytes=state_frame * self.tp,
                    native_kv_per_rank=(slots + PAGE) * (raw["k"] + raw["v"]) // PAGE,
                    native_state_per_rank=(states + 1) * (raw["temporal"] + raw["conv"]),
                    slab_mib=slab, private_graph_mib=graph,
                    restore_credit_mib=RESTORE_CREDIT_MIB if slab else 0,
                    restore_wave_mib=RESTORE_WAVE_MIB if slab else 0)


CONFIG = Path(__file__).resolve().parent / "config"


@cache
def profile_geometry():
    return Geometry.from_bytes((CONFIG / "qwen35-122b.json").read_bytes(), 8, pinned=True)


def verify_pool(g, dense_ids, gdn_ids, k, v, temporal, conv, *, slots, states):
    """Validate the actual contiguous cache views before the server becomes ready."""
    require(tuple(dense_ids) == g.dense_ids and tuple(gdn_ids) == g.gdn_ids, "cache layer map mismatch")
    require(len(k) == len(v) == len(g.dense_ids) and len(conv) == 1, "cache plane count mismatch")
    records = {}
    for names, tensors, shape, dtype in [
        ("k", k, (slots + PAGE, g.kv_heads, g.width), "torch.bfloat16"),
        ("v", v, (slots + PAGE, g.kv_heads, g.width), "torch.bfloat16"),
        ("temporal", [temporal], (len(g.gdn_ids), states + 1, *g.temporal), "torch.float32"),
        ("conv", conv, (len(g.gdn_ids), states + 1, *g.conv), "torch.bfloat16"),
    ]:
        stride = tuple(prod(shape[i + 1:]) for i in range(len(shape)))
        records[names] = []
        for tensor in tensors:
            require(tuple(tensor.shape) == shape and tuple(tensor.stride()) == stride
                    and str(tensor.dtype) == dtype,
                    f"{names}: expected {shape} {stride} {dtype}, got "
                    f"{tuple(tensor.shape)} {tuple(tensor.stride())} {tensor.dtype}")
            records[names].append(dict(shape=shape, stride=stride, dtype=dtype,
                                       bytes=tensor.numel() * tensor.element_size()))
    return records
