"""Apply pristine reference 9b21748, then separately receipted H20 runtime tuning."""
from pathlib import Path
import hashlib
import json
import shutil
import sys

HERE = Path(__file__).resolve().parent
REF = HERE / "backend-study/fa3-flashinfer"
sys.path.insert(0, str(REF))
import patch_worker as reference
import h20_tuning

update_server_args = reference.update_server_args


def patch_materialized(work, arm, destination):
    site = work / "env/sglang/lib/python3.12/site-packages/sglang/srt"
    launch = work / "worker/launch-sources"
    edits = []
    if arm == "full":
        edits += [
            (site / "layers/attention/triton_backend.py", reference.patch_full_triton_backend),
            (site / "model_executor/runner/decode_cuda_graph_runner.py", reference.patch_full_decode_runner),
            (launch / "resident/triton_backend.py", reference.patch_full_triton_backend),
            (launch / "decode-graph/decode_cuda_graph_runner.py", reference.patch_full_decode_runner),
            (launch / "multi_worker.py", reference.patch_full_multi_worker),
            (launch / "rolling_private.py", reference.patch_full_rolling_private),
            (launch / "ceiling_guard.py", reference.patch_full_ceiling_guard),
            (launch / "rolling_capacity_cost.py", reference.patch_full_rolling_capacity_cost),
            (site / "managers/scheduler.py", reference.patch_full_scheduler),
            (launch / "ceiling_guard.py", h20_tuning.patch_ceiling_guard),
        ]
    else:
        edits += [
            (site / "layers/attention/triton_backend.py", reference.patch_stock_triton_backend),
            (site / "model_executor/runner/decode_cuda_graph_runner.py", reference.patch_stock_decode_runner),
        ]
    edits += [
        (site / "model_executor/runner/prefill_cuda_graph_runner.py", reference.patch_prefill_runner),
        (site / "layers/attention/linear/gdn_backend.py", reference.patch_gdn_backend),
        (site / "layers/attention/linear/kernels/gdn_flashinfer.py", reference.patch_gdn_flashinfer),
    ]
    if arm in {"full", "strong-gg"}:
        edits.append((launch / "bench/observability/sitecustomize.py", h20_tuning.patch_observer_entrypoint))
    if arm == "full":
        import full_v2_patches as v2
        edits += [
            (launch / "ceiling_guard.py", v2.patch_ceiling),
            (site / "managers/scheduler.py", v2.patch_scheduler),
            (site / "managers/schedule_policy.py", v2.patch_schedule_policy),
            (work / "rev15/backend-a3/experimental/rev9_async_host.py", v2.patch_rev9_restore),
            (launch / "tp2-storage/rev9_async_host.py", v2.patch_rev9_restore),
            (work / "rev15/backend-a3/experimental/rev15_restore.py", v2.patch_rev15_restore),
            (launch / "tp2-storage/rev15_restore.py", v2.patch_rev15_restore),
            (work / "rev15/backend-a3/experimental/rev3_host_compressed_pool.py", v2.patch_host_trace),
            (work / "rev15/backend-a3/experimental/rev15_observability.py", v2.patch_observability_trace),
            (launch / "tp2-storage/rev15_observability.py", v2.patch_observability_trace),
        ]
    if arm == "full":
        import full_v8_patches as v8
        edits += [(site / "managers/scheduler.py", v8.patch_scheduler),
                  (launch / "ceiling_guard.py", v8.patch_ceiling)]
    hashes = []
    for path, patcher in edits:
        old = path.read_text()
        new = patcher(old)
        compile(new, str(path), "exec")
        path.write_text(new)
        hashes.append(dict(path=str(path.relative_to(work)), patcher=patcher.__module__ + "." + patcher.__name__,
                           before_sha256=hashlib.sha256(old.encode()).hexdigest(),
                           after_sha256=hashlib.sha256(new.encode()).hexdigest()))
    target = work / "worker/backend-study"
    target.mkdir(exist_ok=False)
    for name in ("backend_study_fa3.py", "backend_study_gdn_decode.py", "backend_study_gdn_prefill.py"):
        shutil.copyfile(REF / name, target / name)
    for name in ("h20_rolling_policy.py", "h20_timing.py"):
        shutil.copyfile(HERE / name, target / name)
    if arm == "full":
        path = target / "h20_rolling_policy.py"
        old = path.read_text()
        new = v2.patch_price_receipt(old)
        compile(new, str(path), "exec")
        path.write_text(new)
        hashes.append(dict(path=str(path.relative_to(work)), patcher="full_v2_patches.patch_price_receipt",
                           before_sha256=hashlib.sha256(old.encode()).hexdigest(),
                           after_sha256=hashlib.sha256(new.encode()).hexdigest()))
    record = dict(reference="9b217487fc04cf9a29483b43e504471738a21c23", arm=arm,
                  patches=hashes, helpers={f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                                          for f in target.iterdir()},
                  scope="offline candidate; GPU mechanisms and performance unmeasured")
    (destination / "backend-patches.json").write_text(json.dumps(record, indent=2) + "\n")
