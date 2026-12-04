"""CPU-only whole-frame CRC batching and lifetime contract; no Torch/GPU."""
import ast
import hashlib
import json
from concurrent.futures import Future
from pathlib import Path
import sys
import types

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "source-h20-v05"
REL = "overlay/rev15/backend-a3/experimental/rev15_restore.py"
CLASS_LIMIT = 352321536
GPU_CREDIT = 939524096
LOGICAL_BYTES = 387792896
VERIFY_BYTES = 387461120
checks = []


def check(name, condition):
    assert condition, name
    checks.append(name)


class NotReady(RuntimeError):
    pass


class UnknownFrame(RuntimeError):
    pass


stub = types.ModuleType("rev15_lifecycle")
stub.NotReady = NotReady
stub.UnknownFrame = UnknownFrame
sys.modules[stub.__name__] = stub


def load(path, name):
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
    return module


class Tensor:
    def __init__(self, ptr, size, payload):
        self.ptr, self.size, self.payload = ptr, size, payload
        self.crc = hashlib.sha256(payload).digest()

    def numel(self):
        return self.size

    def element_size(self):
        return 1

    def data_ptr(self):
        return self.ptr


class Lease:
    def __init__(self, tensor, workers, key):
        self.source, self.value, self.workers = "sealed", tensor, workers
        self.ticket_id, self.key = 7, key
        self.released, self.started = 0, 0
        self._released = False

    def begin_dma(self):
        assert self.workers.active == 0 and not self.released
        self.started += 1

    def release_without_dma(self):
        assert self.workers.active == 0 and not self.started
        self.released += 1
        assert self.released == 1
        self._released = True

    def release_after(self, event):
        assert event.query() and self.started == 1
        self.released += 1
        assert self.released == 1
        self._released = True


class Registry:
    def __init__(self, requests, workers):
        self.leases = {r.key: Lease(r.sealed, workers, r.key) for r in requests}

    def acquire_many(self, keys):
        return [self.leases[key] for key in keys]


class Guard:
    def __init__(self):
        self.releases = 0

    def release(self):
        self.releases += 1
        assert self.releases == 1


class QueueFull(RuntimeError):
    pass


class Deferred(Future):
    def __init__(self, owner, function, args):
        super().__init__()
        self.owner, self.function, self.args = owner, function, args

    def result(self, timeout=None):
        if not self.done():
            assert self.set_running_or_notify_cancel()
            try:
                self.set_result(self.function(self.owner.bundle, *self.args))
            except BaseException as exc:
                self.set_exception(exc)
            finally:
                self.owner.active = 0
        return super().result(timeout)


class Workers:
    def __init__(self, requests, queue_failure=None):
        self.max_bytes = 402653184
        self.backup_reserved_bytes = 50331648
        self.worker_count, self.max_jobs, self.backup_reserved_jobs = 2, 16, 1
        self.jobs, self.active, self.peak, self.checked = [], 0, 0, []
        self.queue_failure = queue_failure
        self.by_ptr = {r.sealed.data_ptr(): r for r in requests}
        self.bundle = types.SimpleNamespace(check_many=self.check_many)

    def check_many(self, pool, items):
        for ptr, raw_bytes, code in items:
            request = self.by_ptr[ptr]
            assert (pool, raw_bytes, code) == (request.pool, request.raw_bytes, request.code)
            if hashlib.sha256(request.sealed.payload).digest() != request.sealed.crc:
                raise ValueError("CRC mismatch")
            self.checked.append(request.key)

    def submit(self, kind, cost, function, *args):
        assert kind == "restore" and cost <= CLASS_LIMIT
        assert self.active == 0, "previous wave must complete before next submission"
        if self.queue_failure == len(self.jobs):
            raise QueueFull("real class reservation unavailable")
        self.active = cost
        self.peak = max(self.peak, cost)
        frames = tuple(args[0])
        assert sum(r.sealed.numel() for r in frames) == cost
        future = Deferred(self, function, args)
        self.jobs.append({"bytes": cost, "keys": [r.key for r in frames],
                          "ptr_size": [(r.sealed.data_ptr(), r.sealed.numel()) for r in frames],
                          "future": future})
        return future


def requests(module, geometry=None):
    # Recorded Host geometry:120320 tokens/256 per page, two KV frames/page,
    # 409600 bytes per encoded frame, one2437120-byte Mamba frame and331776
    # exact conv bytes. Frame order below is modeled; membership/byte total
    # derive from the actual receipts. No387MB allocation is made here.
    geometry = geometry or ([(409600, 1572864, 1, "kv")] * 940
                            + [(2437120, 18874368, 2, "mamba"), (331776, 331776, 0, "mamba")])
    output, ptr = [], 1048576
    for index, (size, raw, code, pool) in enumerate(geometry):
        tensor = Tensor(ptr, size, ("frame-%04d" % index).encode())
        output.append(module.FrameRequest(index, pool, pool, tensor, raw, code))
        ptr += size
    return output


def setup(module, *, mode="GG", geometry=None, corrupt=None, queue_failure=None):
    reqs = requests(module, geometry)
    if corrupt is not None:
        reqs[corrupt].sealed.payload = b"corrupt"
    workers = Workers(reqs, queue_failure)
    registry, guard, events = Registry(reqs, workers), Guard(), []
    resolver = module.RestoreResolver(registry, workers, lambda key: False, mode,
        emit=lambda **record: events.append(record), context={"rid": "receipt-compatible-r61"})
    return reqs, workers, registry, guard, events, resolver


def expect_failure(module, exc_type, *, bounded=False, **settings):
    reqs, workers, registry, guard, events, resolver = setup(module, **settings)
    try:
        resolver.prepare(reqs, guard, bounded=bounded)
    except exc_type as exc:
        check("failure retains caller guard", guard.releases == 0)
        check("failure never begins DMA", not any(x.started for x in registry.leases.values()))
        check("failure unwinds leases only after readers stop", workers.active == 0 and all(x.released == 1 for x in registry.leases.values()))
        return workers, events, exc
    raise AssertionError("expected preparation failure")


results = {}
for arm in ("full", "strong-gg"):
    old_path = SOURCE / "runtime/arms" / arm / REL
    new_path = HERE / "candidate/runtime/arms" / arm / REL
    old = load(old_path, "restore_before_" + arm.replace("-", "_"))
    new = load(new_path, "restore_candidate_" + arm.replace("-", "_"))
    start = len(checks)
    check(arm + " actual failure fits GPU but exceeds CPU quota", VERIFY_BYTES > CLASS_LIMIT and LOGICAL_BYTES < GPU_CREDIT)
    before, _, exc = expect_failure(old, old.PermanentRestoreOversize)
    check(arm + " reproduces exact original job/class bytes", exc.job_bytes == VERIFY_BYTES and exc.class_limit_bytes == CLASS_LIMIT and not before.jobs)

    reqs, workers, registry, guard, events, resolver = setup(new)
    check(arm + " recorded whole source and verification sizes", sum(x.sealed.numel() for x in reqs) == LOGICAL_BYTES and new._verification_cost([x for x in reqs if x.code], "GG") == VERIFY_BYTES)
    original_bytes = [(r.key, r.sealed.data_ptr(), r.sealed.numel(), r.sealed.payload) for r in reqs]
    plan = resolver.prepare(reqs, guard, bounded=False)
    encoded_keys = [x.key for x in reqs if x.code]
    check(arm + " every whole encoded frame checked exactly once in order", workers.checked == encoded_keys)
    check(arm + " waves cover exact offsets/lengths without slicing frames", [x for job in workers.jobs for x in job["ptr_size"]] == [(r.sealed.data_ptr(), r.sealed.numel()) for r in reqs if r.code])
    check(arm + " unchanged per-class quota and conserved charge", sum(x["bytes"] for x in workers.jobs) == VERIFY_BYTES and workers.peak <= CLASS_LIMIT and len(workers.jobs) == 2)
    check(arm + " all verification complete before plan ready", plan.ready() and all(x["future"].done() for x in workers.jobs) and workers.active == 0)
    check(arm + " all source objects and output bytes preserved", [(x.request.key, x.value.data_ptr(), x.value.numel(), x.value.payload) for x in plan.sources] == original_bytes)
    check(arm + " no publication or lease release during verification", not plan.started and guard.releases == 0 and not any(x.released for x in registry.leases.values()))
    plan.begin_dma()
    pending_event = types.SimpleNamespace(query=lambda: False, synchronize=lambda: None)
    try:
        plan.complete_dma(pending_event)
    except NotReady:
        pass
    else:
        raise AssertionError("incomplete DMA was published")
    check(arm + " incomplete H2D retains all sources and guard", not plan.done and guard.releases == 0 and not any(x.released for x in registry.leases.values()))
    finished_event = types.SimpleNamespace(query=lambda: True, synchronize=lambda: None)
    plan.complete_dma(finished_event)
    check(arm + " complete H2D alone releases original leases", plan.done and guard.releases == 1 and all(x.released == 1 for x in registry.leases.values()))

    bad_workers, bad_events, _ = expect_failure(new, ValueError, corrupt=940)
    check(arm + " second-wave CRC failure never returns a plan", len(bad_workers.jobs) == 2 and len(bad_events) == 1)
    blocked, _, _ = expect_failure(new, QueueFull, queue_failure=1)
    check(arm + " second-wave backpressure retains original failure semantics", len(blocked.jobs) == 1 and blocked.jobs[0]["future"].done())
    giant, _, _ = expect_failure(new, new.PermanentRestoreOversize,
        geometry=[(CLASS_LIMIT + 1, CLASS_LIMIT + 1, 1, "kv")])
    check(arm + " individual frame above quota still fails", not giant.jobs)
    # CG/CC allocation and CPU decoding policies are not generalized by this patch.
    cg, _, _ = expect_failure(new, new.PermanentRestoreOversize, mode="CG")
    check(arm + " non-GG oversize remains rejected", not cg.jobs)

    small_req, small_workers, _, small_guard, _, small = setup(new,
        geometry=[(409600, 1572864, 1, "kv")])
    small_plan = small.prepare(small_req, small_guard, bounded=False)
    check(arm + " below-quota job remains asynchronous", len(small_workers.jobs) == 1 and not small_plan.ready())
    try:
        small_plan.begin_dma()
    except NotReady:
        pass
    else:
        raise AssertionError("unverified small plan began DMA")
    small_plan.verification.result()
    small_plan.cancel_before_dma()
    check(arm + " verified cancellation remains legal", small_plan.done and small_guard.releases == 1)

    # Existing GPU-oversize CPU-wave behavior is byte-for-byte unchanged.
    old_req, old_workers, _, old_guard, _, old_resolver = setup(old)
    old_plan = old_resolver.prepare(old_req, old_guard, bounded=True)
    check(arm + " reuses existing bounded-wave implementation exactly", [(j["bytes"], j["keys"]) for j in old_workers.jobs] == [(j["bytes"], j["keys"]) for j in workers.jobs] and old_plan.ready())
    normalized = new_path.read_text().replace("if nbytes>class_limit and self.mode=='GG':", "if nbytes>class_limit and bounded and self.mode=='GG':")
    check(arm + " only executable difference is independent CPU quota predicate", ast.dump(ast.parse(normalized)) == ast.dump(ast.parse(old_path.read_text())))
    results[arm] = {"passed": True, "checks": checks[start:],
        "candidate_sha256": hashlib.sha256(new_path.read_bytes()).hexdigest(),
        "base_sha256": hashlib.sha256(old_path.read_bytes()).hexdigest(),
        "modeled_frame_count": len(reqs), "encoded_frames": len(encoded_keys),
        "encoded_job_bytes": VERIFY_BYTES, "whole_source_bytes": LOGICAL_BYTES,
        "cpu_class_limit_bytes": CLASS_LIMIT, "gpu_credit_bytes": GPU_CREDIT,
        "batches": [{k: v for k, v in job.items() if k != "future"} for job in workers.jobs]}

check("Full and Strong candidates identical", results["full"]["candidate_sha256"] == results["strong-gg"]["candidate_sha256"])
receipt = {"passed": True, "per_arm": results,
           "scope": "Actual RestoreResolver/RestorePlan/_check_sealed/wave source, fake tensors/CRC-checking bundle/deferred worker futures. No Torch/GPU/remote execution. Confirms complete-frame accounting, check ordering and failure lifetime; does not substitute for production CRC kernel or H20 performance/correctness confirmation.",
           "geometry_source": "v05 host_pool_setup:284 KV frame409600, page256; :307 Mamba2437120; r61 host hit120320 ->470 pages*2KV; actual verification387461120 + exact conv331776 = logical387792896. Modeled order is all KV then Mamba/conv; no claim of observed native frame addresses/order."}
(HERE / "CPU_RESTORE_QUOTA_CONTRACT.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps({"passed": True, "arms": {k: {"checks": len(v["checks"]), "sha256": v["candidate_sha256"], "wave_bytes": [w["bytes"] for w in v["batches"]]} for k,v in results.items()}}, indent=2))
