"""Pre-weight checks executed in the selected Linux worker container."""
import argparse
import importlib.metadata as metadata
import json
import mmap
import os
from pathlib import Path
import platform
import sys

from assemble import BACKENDS, ENGINE, RUN, digest, write_json
from osdi_tp8_geometry import require


def cli_parser(argv, *, resolve=False, construct=False):
    from sglang.srt.server_args import ServerArgs, prepare_server_args

    if construct or resolve:
        if resolve:
            from sglang.srt.plugins import load_plugins
            load_plugins()
        parsed = prepare_server_args(argv)
        if resolve:
            from sglang.srt.arg_groups.overrides import resolving_view
            parsed.resolve_once()
            parsed.check_server_args()
            parsed = resolving_view(parsed)
    else:
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        parsed = parser.parse_args(argv)
    keys = (*BACKENDS, "tp_size", "ep_size", "pp_size", "dp_size", "enable_dp_attention", "attn_cp_size",
            "max_total_tokens", "max_mamba_cache_size", "hicache_storage_backend")
    result = {key: getattr(parsed, key) for key in keys}
    require(tuple(result[k] for k in ("tp_size", "ep_size", "pp_size", "dp_size", "attn_cp_size")) == (8, 1, 1, 1, 1)
            and not result["enable_dp_attention"], "actual CLI topology drift")
    require(all(result[key] == "triton" for key in BACKENDS), "actual CLI backend drift")
    require(result["hicache_storage_backend"] == "dynamic", "actual CLI storage backend drift")
    return result


def direct_io(directory):
    path = directory / ".direct-io-probe"
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_DIRECT, 0o600)
    try:
        with mmap.mmap(-1, 4096) as source, mmap.mmap(-1, 4096) as target:
            source[:] = b"x" * 4096
            require(os.pwrite(fd, source, 0) == 4096, "short O_DIRECT write")
            os.fsync(fd)
            require(os.preadv(fd, [target], 0) == 4096 and target[:] == source[:], "O_DIRECT readback mismatch")
    finally:
        os.close(fd)
        path.unlink()


def check():
    import ctypes
    import torch
    import torch.distributed as dist
    from nixl._api import nixl_agent, nixl_agent_config
    import sglang

    require(platform.machine() == "x86_64" and sys.version_info[:2] == (3, 12), "worker requires Linux x86_64 CPython 3.12")
    require(Path(sglang.__file__).is_relative_to(ENGINE), "wrong SGLang package")
    pin_file = Path(__file__).resolve().parent / "config/requirements-linux-x86_64.lock"
    pins = dict(line.split("==", 1) for line in pin_file.read_text().splitlines() if line)
    important = ("torch", "triton", "sglang-kernel", "transformers", "humming-kernels", "nixl", "nixl-cu13")
    versions = {name: metadata.version(name) for name in (*important, "sglang")}
    pins = {name.lower().replace("_", "-"): version for name, version in pins.items()}
    require(all(versions[name] == pins[name] for name in important) and versions["sglang"] == "0.5.21",
            f"core worker dependency version drift: {versions}")
    require(torch.cuda.device_count() == 8 and dist.is_nccl_available() and dist.is_gloo_available(),
            "container does not expose eight CUDA devices and both distributed backends")
    direct_io(Path("/ssd"))
    agent = nixl_agent("osdi-tp8-preflight", nixl_agent_config(backends=[]))
    require("POSIX" in agent.plugin_list, "NIXL POSIX plugin is absent")
    agent.create_backend("POSIX", {})
    flags = set(next(line.split(":", 1)[1] for line in Path("/proc/cpuinfo").read_text().splitlines()
                     if line.startswith("flags")).split())
    require({"avx512f", "avx512bw"} <= flags, "frozen CPU HICHQ4 codec requires AVX-512 F/BW")
    work = Path("/work")
    host = json.loads(Path(f"{RUN}/host-preflight.json").read_text())
    model = host["model"]
    require(all((Path("/model") / name).stat().st_size == row["bytes"]
                for name, row in model["files"].items()), "wrong model files in container")
    require(digest(Path("/model/model.safetensors.index.json")) == model["index_sha256"],
            "wrong model index mounted in container")
    m = json.loads(Path(f"{RUN}/mounts.json").read_text())
    for rel, sha in m["effective"].items():
        require(digest(work / rel) == sha, f"container mounted the wrong file {rel}")
    for lib in work.glob("rev15/backend-a3/experimental/build/*.so"):
        if lib.name != "librev15_mem_cache.so":
            ctypes.CDLL(str(lib))
    spec = json.loads(Path(f"{RUN}/command.json").read_text())
    result = cli_parser(spec["args"], resolve=True)
    write_json(Path(f"{RUN}/container-preflight.json"), dict(
        versions=versions, resolved_cli=result, torch_cuda=torch.version.cuda, nccl=torch.cuda.nccl.version(),
        direct_io=True, verified_mounts=len(m["effective"])))


def overlay():
    """Import the frozen install hooks with the same environment as serving."""
    import sitecustomize
    import rev15_install
    import tp2_storage
    from sglang.srt.managers import scheduler

    run = Path(RUN)
    manifest = json.loads((run / "mounts.json").read_text())
    policy = {}
    modules = (sitecustomize, rev15_install, tp2_storage, scheduler)
    if manifest["arm"] == "full":
        import ceiling_guard
        import missing_decode_graph
        import multi_worker
        require(ceiling_guard.owner_limit() == 1 and ceiling_guard.GRAPH_ROWS == 8,
                "Full v3 requires one rolling owner and the eight-row mixed graph")
        require(hasattr(missing_decode_graph, "select_tp8") and hasattr(multi_worker, "_osdi_prime_native_decode_splits"),
                "Full v3 loaded an incompatible decode or ordinary-row path")
        require((ceiling_guard.WAIT_PRICES is not None) == bool(os.getenv("OSDI_H20_WAIT_PRICES")),
                "Full price selection disagrees with the mounted H20 table")
        policy = dict(rolling_owners=ceiling_guard.owner_limit(), mixed_graph_rows=ceiling_guard.GRAPH_ROWS,
                      wait_prices_loaded=ceiling_guard.WAIT_PRICES is not None)
        modules += (ceiling_guard, missing_decode_graph, multi_worker)
    paths = {m.__name__: Path(m.__file__).relative_to("/work").as_posix() for m in modules}
    if manifest["arm"] == "full":
        require(paths["missing_decode_graph"] ==
                "analysis/osdi-restore-execution-20261124/decode-graph/missing_decode_graph.py"
                and all(paths[name] == f"worker/launch-sources/{name}.py" for name in ("multi_worker", "ceiling_guard")),
                "Full v3 imported an inactive launch-source copy")
    require(rev15_install._INSTALLED and tp2_storage.active() and tp2_storage.SIZE == 8,
            "TP8 cache installation did not complete")
    require(all(digest(Path("/work") / path) == manifest["effective"][path] for path in paths.values()),
            "startup imported a different worker source")
    spec = json.loads((run / "command.json").read_text())
    result = cli_parser(spec["args"], resolve=True)
    write_json(run / "overlay-preflight.json", {"arm": manifest["arm"], "resolved_cli": result,
                                               "imported": paths, "full_policy": policy})


def nccl():
    from datetime import timedelta
    import torch
    import torch.distributed as dist

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    expected = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[rank]
    observed = str(torch.cuda.get_device_properties(rank).uuid)
    require(observed.lower().removeprefix("gpu-") == expected.lower().removeprefix("gpu-"),
            f"CUDA device order differs at rank {rank}: {observed} vs {expected}")
    dist.init_process_group("nccl", timeout=timedelta(seconds=90), device_id=torch.device("cuda", rank))
    try:
        require(dist.get_world_size() == 8 and dist.get_rank() == rank, "NCCL probe rank mismatch")
        sample = torch.tensor([rank + 1], device="cuda", dtype=torch.int64)
        dist.all_reduce(sample)
        require(sample.item() == 36, "NCCL all-reduce mismatch")
        available, total = torch.cuda.mem_get_info(rank)
        write_json(Path(f"{RUN}/nccl-rank-{rank}.json"),
                   dict(rank=rank, value=sample.item(), free_bytes=available, total_bytes=total,
                        device_uuid=observed,
                        compute_capability=torch.cuda.get_device_capability(rank)))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    {"check": check, "overlay": overlay, "nccl": nccl}[sys.argv[1]]()
