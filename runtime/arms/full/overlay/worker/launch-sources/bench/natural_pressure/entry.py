"""Frozen HQ service manifest for the natural-pressure profiles."""
import hashlib
import json
from pathlib import Path

FORMAT = "HICHQ4-v1"
MANIFEST = "bench/natural_pressure/manifest.json"
FILES = {
    "hq_service.py": "bench/natural_pressure/hq_service.py",
    "service_trace.py": "bench/natural_pressure/service_trace.py",
    "libservice_hq.so": "bench/natural_pressure/libservice_hq.so",
    "cpu_source": "bench/interference_micro/heavy_cpu_hq.cpp",
}
ASSEMBLER_SHA = "cd47de4732e37074f607b15eacf5316a37d0b4aeb015a3de07e3c7b5b2b0f2d6"
PACKAGE_ROOT = "env/sglang/lib/python3.12/site-packages"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(root):
    root = Path(root)
    spec = json.loads((root / MANIFEST).read_text())
    hashes = {name: digest(root / path) for name, path in FILES.items()}
    if spec.get("format") != FORMAT or spec.get("sha256") != hashes:
        raise ValueError("natural-pressure HQ manifest differs from codec source or binary")
    return spec


def dependency_sources(root):
    path = root / PACKAGE_ROOT
    humming = path / "humming"
    return [path / name for name in (
        "humming_kernels-0.1.12.dist-info/METADATA",
        "sglang/srt/mem_cache/allocation.py",
        "sglang/srt/mem_cache/common.py",
        "sglang/srt/managers/tp_worker.py",
    )] + sorted(p for p in humming.rglob("*") if p.is_file() and p.suffix in (".py", ".h", ".cuh"))


def verify_imports(spec, modules):
    target = Path(spec["target"])
    for name, module in modules.items():
        path = Path(module.__file__)
        if path != target / name or digest(path) != spec["sha256"][name]:
            raise RuntimeError(f"unexpected effective natural-pressure module {name}")
    library = target / "libservice_hq.so"
    if digest(library) != spec["sha256"][library.name]:
        raise RuntimeError("unexpected effective natural-pressure CPU codec")
    return library

def install_host_split(percent, emit):
    """Use an explicit partition with the same cache geometry and native pools."""
    from functools import wraps
    from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler as assembler
    from sglang.srt.mem_cache.memory_pool import MambaPool

    if not 0 < percent < 100 or digest(Path(assembler.__file__)) != ASSEMBLER_SHA:
        raise RuntimeError("static Host split requires the frozen hybrid assembler and a valid percentage")
    original = assembler._split_hicache_size

    @wraps(original)
    def split(hicache_size, kv_pools):
        if len(kv_pools) != 2 or not isinstance(kv_pools[1], MambaPool):
            return original(hicache_size, kv_pools)
        emit("osdi_host_split_applied", kv_percent=percent, host_gb=hicache_size,
             assembler_sha256=ASSEMBLER_SHA)
        return hicache_size * percent / 100, hicache_size * (100 - percent) / 100

    assembler._split_hicache_size = split
