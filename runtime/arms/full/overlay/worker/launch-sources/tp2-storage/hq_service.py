"""H256 INT4 on the existing aligned HiCache frame and restore budgets."""
from __future__ import annotations

from collections import Counter
import ctypes
import hashlib
import importlib.metadata
from pathlib import Path
import time

import torch
import triton
import triton.language as tl

from rev3_int4_cpu import ALIGN, layout

FORMAT = "HICHQ4-v1"
MAGIC = b"HICHQ4\0\0"
GROUP = 256
_ENCODERS = {}


def load_cpu(path):
    library = ctypes.CDLL(str(path))
    for name in ("micro_hq_encode", "service_hq_encode_bf16"):
        fn = getattr(library, name)
        fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_size_t, ctypes.c_int]
        fn.restype = ctypes.c_int
    return library


def cpu_body(library, threads, raw, frame, shape):
    encode = (library.service_hq_encode_bf16 if shape.dtype_code == 1
              else library.micro_hq_encode)
    packed = frame + ALIGN
    code = encode(raw, packed, packed + shape.count // 2, shape.count, threads)
    if code:
        raise RuntimeError(f"AVX-512 H256 INT4 encode failed ({code})")


class HummingEncoder:
    """Prepare the upstream kernel on the main thread, launch on the capture stream."""

    def __init__(self, dtype):
        import cuda.bindings.driver as driver
        from humming import dtypes
        from humming.kernel.hadamard_quant import HadamardQuantInputKernel

        self.driver = driver
        self.dtype = dtype
        self.runtime = HadamardQuantInputKernel(
            source_torch_dtype=dtype, target_dtype=dtypes.DataType.from_str("int4"),
            block_size=GROUP, group_size=GROUP, scale_dtype="float32")
        self.runtime.check_context()
        rc, context = driver.cuCtxGetCurrent()
        if rc or not int(context):
            raise RuntimeError("HQ preparation requires a current CUDA context")
        self.context = int(context)
        self.cubin_sha256 = hashlib.sha256(Path(self.runtime.kernel_filename).read_bytes()).hexdigest()

    def encode(self, src, dst):
        b, n = src.shape
        shape = layout(n * src.element_size(), 1 if src.dtype == torch.bfloat16 else 2)
        if (src.dtype != self.dtype or not src.is_cuda or not dst.is_cuda or
                src.device != dst.device or dst.dtype != torch.uint8 or
                not src.is_contiguous() or not dst.is_contiguous() or
                dst.shape != (b, shape.encoded_bytes)):
            raise ValueError("invalid HQ GPU encode geometry")
        rc, context = self.driver.cuCtxGetCurrent()
        if rc or int(context) != self.context:
            raise RuntimeError("HQ encode CUDA context differs from preparation")
        stream = torch.cuda.current_stream(src.device)
        config = self.driver.CUlaunchConfig()
        tiles = n // GROUP
        config.gridDimX = triton.cdiv(tiles, self.runtime.tiles_per_block)
        config.gridDimY = config.gridDimZ = 1
        config.blockDimX = self.runtime.threads_per_block
        config.blockDimY = config.blockDimZ = 1
        config.hStream = stream.cuda_stream
        for index in range(b):
            packed = dst.data_ptr() + index * shape.encoded_bytes + ALIGN
            args = (src.data_ptr() + index * shape.raw_bytes, packed,
                    packed + n // 2, 1.0, tiles, tiles, 1, 0)
            rc = self.driver.cuLaunchKernelEx(
                config, self.runtime.kernel, (args, self.runtime.arg_types), 0)[0]
            if rc:
                raise RuntimeError(f"Humming HQ launch failed ({rc})")


@triton.jit(do_not_specialize=["first"])
def _inverse(FRAME, OUTPUT, STRIDE: tl.constexpr, FULL: tl.constexpr,
             first, SIZE: tl.constexpr, ROWS: tl.constexpr):
    obj = tl.program_id(1)
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 256)
    frame = FRAME + obj * STRIDE + 4096
    first_group = first // 256 + row
    symbols = tl.load(frame + first_group[:, None] * 128 + col[None, :] // 2,
                      row[:, None] < SIZE // 256, other=0).to(tl.int32)
    nibble = (symbols >> (4 * (col[None, :] & 1))) & 15
    x = tl.where(nibble < 8, nibble, nibble - 16)
    # All 8 butterfly stages are exact on the small signed integer coefficients.
    for depth in tl.static_range(8):
        pair = x.reshape(ROWS, 128 >> depth, 2, 1 << depth).permute(0, 1, 3, 2)
        even, odd = tl.split(pair)
        x = tl.join(even + odd, even - odd).permute(0, 1, 3, 2).reshape(ROWS, 256)
    scales = (frame + FULL // 2).to(tl.pointer_type(tl.float32))
    scale = tl.load(scales + first_group, row < SIZE // 256, other=0) * 0.0625
    tl.store(OUTPUT + obj * SIZE + row[:, None] * 256 + col[None, :],
             x.to(tl.float32) * scale[:, None], row[:, None] < SIZE // 256)


def decode_range(source, target, full_elements, first, count):
    frames = target.shape[0]
    if (target.dtype not in (torch.bfloat16, torch.float32) or
            not source.is_cuda or target.device != source.device or
            source.dtype != torch.uint8 or not source.is_contiguous() or
            not target.is_contiguous() or first < 0 or count <= 0 or
            first % GROUP or count % GROUP or first + count > full_elements or
            target.shape != (frames, count)):
        raise ValueError("invalid HQ inverse geometry")
    shape = layout(full_elements * target.element_size(), 1 if target.dtype == torch.bfloat16 else 2)
    if source.shape != (frames, shape.encoded_bytes):
        raise ValueError("invalid HQ inverse frame length")
    rows = 4
    _inverse[(triton.cdiv(count // GROUP, rows), frames)](
        source, target, shape.encoded_bytes, full_elements, first, count, rows, num_warps=4)


def install(v9, library_path):
    """Switch all frame writers/verifiers/readers in this dedicated GG/CG process."""
    import rev3_int4_cpu as cpu4

    if v9.MODE not in ("CG", "GG") or cpu4.MAGIC != b"HICINT4\0":
        raise RuntimeError("HQ service requires a fresh static GG/CG runtime")
    if importlib.metadata.version("humming-kernels") != "0.1.12":
        raise RuntimeError("HQ service requires the validated Humming 0.1.12 runtime")
    library = load_cpu(library_path)
    cpu4.MAGIC = MAGIC

    def payload(self, items, encode):
        if not encode:
            raise RuntimeError("natural-pressure HQ uses the shared GPU inverse")
        from rev15_observability import trace

        started = time.perf_counter()
        for raw, frame, nbytes, dtype in items:
            start_ns = time.monotonic_ns()
            cpu_body(library, self.threads, raw, frame, layout(nbytes, dtype))
            end_ns = time.monotonic_ns()
            trace("hq_cpu_interval", operation="encode", raw_bytes=nbytes, dtype_code=dtype,
                  host_frame_ptr=frame, start_ns=start_ns, end_ns=end_ns)
        return {"kernel_s": time.perf_counter() - started, "header_s": 0.0, "crc_s": 0.0}

    def gpu_encode(source, target):
        _ENCODERS[(source.device.index, source.dtype)].encode(source, target)

    def grouped_payload(source, packed, scales):
        encoder = _ENCODERS[(source.device.index, source.dtype)]
        batch, elements = source.shape
        if (encoder.runtime.m_major or not source.is_contiguous() or not packed.is_contiguous()
                or not scales.is_contiguous() or packed.dtype != torch.uint8 or scales.dtype != torch.uint8
                or packed.device != source.device or scales.device != source.device
                or elements % GROUP or packed.shape != (batch, elements // 2)
                or scales.shape != (batch, elements // GROUP * 4)):
            raise ValueError("invalid grouped HQ payload")
        rc, context = encoder.driver.cuCtxGetCurrent()
        if rc or int(context) != encoder.context:
            raise RuntimeError("grouped HQ launch requires the prepared CUDA context")
        tiles = batch * elements // GROUP
        config = encoder.driver.CUlaunchConfig()
        config.gridDimX = triton.cdiv(tiles, encoder.runtime.tiles_per_block)
        config.gridDimY = config.gridDimZ = 1
        config.blockDimX = encoder.runtime.threads_per_block
        config.blockDimY = config.blockDimZ = 1
        config.hStream = torch.cuda.current_stream(source.device).cuda_stream
        args = (source.data_ptr(), packed.data_ptr(), scales.data_ptr(), 1.0, tiles, tiles, 1, 0)
        rc = encoder.driver.cuLaunchKernelEx(
            config, encoder.runtime.kernel, (args, encoder.runtime.arg_types), 0)[0]
        if rc:
            raise RuntimeError(f"grouped Humming HQ launch failed ({rc})")

    gpu_encode.grouped_payload = grouped_payload

    def gpu_decode(source, target, **kwargs):
        return decode_range(source, target, target.shape[1], 0, target.shape[1])

    base_init = v9.Backup.__init__

    def backup_init(self, device):
        base_init(self, device)
        self.hq_format = FORMAT
        if self.gpu_slab is None:
            # Match the GG scratch allocation while preserving raw D2H in CG.
            self.gpu_slab = torch.empty(self.gpu_temp.capacity, dtype=torch.uint8, device=self.device)
        # A bare cuda device can inherit another thread's current device.
        # The existing slab owns the physical shard selected by this rank.
        self.device = self.gpu_slab.device
        if self.device.type != "cuda" or type(self.device.index) is not int:
            raise RuntimeError("HQ TP2 startup requires an indexed CUDA scratch owner")
        from natural_pressure import service_trace

        with torch.cuda.device(self.device):
            service_trace.prepare(self.device)
            kernels = {}
            if self.config.mode == "GG":
                for dtype in (torch.bfloat16, torch.float32):
                    encoder = HummingEncoder(dtype)
                    _ENCODERS[(self.device.index, dtype)] = encoder
                    kernels[str(dtype)] = encoder.cubin_sha256
        if kernels:
            def warm_capture_thread():
                with torch.cuda.device(self.device):
                    stream = torch.cuda.Stream(device=self.device)
                    with torch.cuda.stream(stream):
                        target = self.gpu_slab[8192:16384].view(1, -1)
                        for dtype in (torch.bfloat16, torch.float32):
                            raw = self.gpu_slab[:4096].view(dtype).view(1, -1)
                            raw.zero_()
                            gpu_encode(raw, target)
                        from round4_capture_batch import verify_payload
                        verify_payload(self, gpu_encode)
                    stream.synchronize()
            self.capture_executor.submit(warm_capture_thread).result(timeout=10)
        self.v9.trace(event="osdi_hq_service_verified", format=FORMAT,
                      encode_device="gpu" if self.config.mode == "GG" else "cpu",
                      component_formats={"k": FORMAT, "v": FORMAT, "temporal": FORMAT, "conv": "raw_exact"},
                      restore="gpu_inverse", no_encode_h2d=True, humming_cubins=kernels,
                      cpu_library_sha256=hashlib.sha256(Path(library_path).read_bytes()).hexdigest(),
                      cpu_threads=self.config.cpu_total_threads // self.config.cpu_workers,
                      gpu_scratch_bytes=self.gpu_slab.numel())

    from rev15_restore import RestorePlan

    prior_begin_dma = RestorePlan.begin_dma

    def begin_dma(plan):
        prior_begin_dma(plan)
        components = Counter()
        kv_labels = {}
        for source in plan.sources:
            request = source.request
            pool = request.pool
            if request.code == 1:
                if id(pool) not in kv_labels:
                    kv_labels[id(pool)] = {pool.k_buffer.data_ptr(): "k", pool.v_buffer.data_ptr(): "v"}
                # Host pool properties return a new tensor view on each read.
                # Use backing addresses so equivalent views keep their label.
                name = kv_labels[id(pool)].get(request.metadata["rows"].host.data_ptr(), "unknown_kv")
            elif request.code == 2:
                name = "temporal"
            else:
                name = "conv"
            rep = source.representation
            if rep == "int4":
                rep = FORMAT
            components[(name, rep)] += 1
        v9.trace(event="hq_restore_component_identity", **plan.context,
                 components=[dict(component=name, frame_format=rep, frames=frames)
                             for (name, rep), frames in sorted(components.items())])

    RestorePlan.begin_dma = begin_dma
    cpu4.BatchCodec4._payload = payload
    v9.base.gpu4.encode_batch = gpu_encode
    v9.base.gpu4.decode_batch = gpu_decode
    v9.decode_range_batch = decode_range
    v9.Backup.__init__ = backup_init
