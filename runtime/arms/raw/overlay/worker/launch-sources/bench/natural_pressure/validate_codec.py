"""H200 format, range decode and CRC gate before the first HQ service replay."""
import argparse
import ctypes
import json
from pathlib import Path

import torch

from natural_pressure.hq_service import HummingEncoder, MAGIC, cpu_body, decode_range, load_cpu
import rev3_int4_cpu as frames


def reference(count):
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < count:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return h


def unpack(body, n):
    packed = body[:n // 2].to(torch.int64)
    q = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(-1, 256)
    return torch.where(q >= 8, q - 16, q), body[n // 2:].view(torch.float32)


def qualify(library_path):
    torch.manual_seed(789)
    h = reference(256)
    rows = []
    cpu = load_cpu(library_path)
    frames.MAGIC = MAGIC
    codec = frames.BatchCodec4(threads=6)
    for code, dtype in [(1, torch.bfloat16), (2, torch.float32)]:
        encoder = HummingEncoder(dtype)
        # Nontrivial shape, narrow range and negative/zero/sparse groups.
        n = 256 * 529
        raw = (torch.randn(n) * 0.4).to(dtype).reshape(1, n)
        raw[0, :256] = 0
        raw[0, 256:512] = 0
        raw[0, 264] = -0.9
        shape = frames.layout(n * raw.element_size(), code)
        cp = torch.zeros((1, shape.encoded_bytes), dtype=torch.uint8)
        gp = torch.zeros_like(cp, device="cuda")
        cpu_body(cpu, codec.threads, raw.data_ptr(), cp.data_ptr(), shape)
        encoder.encode(raw.cuda(), gp)
        transformed = raw.reshape(-1, 256).double() @ h
        scale_raw = torch.maximum(transformed.amax(1) / 7, -transformed.amin(1) / 8).clamp_min(1e-30)
        q_ref = (transformed / scale_raw[:, None]).round().clamp(-8, 7).to(torch.int64)
        bodies = []
        for arm, frame in [("CG", cp), ("GG", gp.cpu())]:
            q, scale = unpack(frame[0, frames.ALIGN:frames.ALIGN + shape.payload_bytes], n)
            torch.testing.assert_close(scale.double(), scale_raw / 16, atol=1e-32, rtol=5e-6)
            # Different FP32 butterfly orders/reciprocals can change ties by one code.
            diff = (q - q_ref).abs()
            assert diff.max() <= 1 and (diff != 0).sum().item() < n * .001
            item = [(frame.data_ptr(), shape.raw_bytes, code)]
            codec.seal_many(item)
            assert ctypes.string_at(frame.data_ptr(), len(MAGIC)) == MAGIC
            codec.check_many(item)
            device_frame = frame.cuda()
            for first, count in [(0, n), (256 * 17, 256 * 109)]:
                decoded = torch.empty((1, count), dtype=dtype, device="cuda")
                decode_range(device_frame, decoded, n, first, count)
                expected = ((q.double() @ h) * (scale.double()[:, None] / 16)).reshape(1, -1)
                torch.testing.assert_close(decoded.cpu(), expected[:, first:first + count].to(dtype),
                                           atol=0, rtol=0)
            frame[0, frames.ALIGN + 15] ^= 1
            try:
                codec.check_many(item)
            except ValueError as error:
                assert "CRC" in str(error)
            else:
                raise RuntimeError("damaged HQ body passed CRC")
            bodies.append({"arm": arm, "symbols_differing_from_float64_reference": int((diff != 0).sum())})
        rows.append({"dtype": str(dtype), "elements": n, "frame_bytes": shape.encoded_bytes,
                     "gpu_cubin_sha256": encoder.cubin_sha256, "arms": bodies})
    return {"status": "PASS", "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    print(json.dumps(qualify(args.library), indent=2))
