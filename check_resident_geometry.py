#!/usr/bin/env python3
"""Check the real resident module before starting a model worker.

Normal mode imports the actual GPU dependency modules but launches no kernels.
--cpu-import-stubs is a developer-only mode for hosts without torch/Triton:
only GPU imports are stubbed; resident.py, profile_geometry and the frame
layout implementation are loaded in full from the supplied source paths.
"""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

sys.dont_write_bytecode = True


def load_module(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def gpu_import_stubs(enabled):
    names = ("torch", "triton", "kernels", "kv_direct", "natural_pressure",
             "natural_pressure.hq_service")
    saved = {name: sys.modules.get(name) for name in names}
    try:
        if enabled:
            for name in names:
                sys.modules[name] = ModuleType(name)
            sys.modules["natural_pressure"].hq_service = sys.modules["natural_pressure.hq_service"]
        yield
    finally:
        if enabled:
            for name, previous in saved.items():
                if previous is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = previous


def check(resident, geometry):
    """Check actual loaded values and a real layer-map consumer, not assignments."""
    expected = dict(L=len(geometry.dense_ids), H=geometry.kv_heads,
                    QH=geometry.q_heads, D=geometry.width, P=256,
                    GROUP=geometry.q_heads // geometry.kv_heads)
    actual = {name: getattr(resident, name) for name in expected}
    problems = []
    if actual != expected:
        problems.append(dict(check="resident_geometry", expected=expected, actual=actual))
    frame = resident.LAYOUT
    want_frame = dict(raw_bytes=geometry.raw_frames()["k"], dtype_code=1,
                      count=geometry.raw_frames()["k"] // 2,
                      encoded_bytes=geometry.frames()["k"])
    got_frame = {name: getattr(frame, name) for name in want_frame}
    if got_frame != want_frame:
        problems.append(dict(check="resident_layout", expected=want_frame, actual=got_frame))
    if resident.RAW_PAGE_BYTES != geometry.raw_frames()["k"] + geometry.raw_frames()["v"]:
        problems.append(dict(check="native_page_pair_bytes", actual=resident.RAW_PAGE_BYTES))

    mapping = {layer: i for i, layer in enumerate(geometry.dense_ids)}
    # Reverse insertion order while keeping buffer offsets intact. The function
    # must follow the actual buffer index, not accidental dictionary ordering.
    try:
        got = resident.get_layers(SimpleNamespace(
            full_attention_layer_id_mapping=dict(reversed(list(mapping.items())))))
        if tuple(got) != geometry.dense_ids:
            problems.append(dict(check="live_layer_order", actual=got))
    except Exception as error:
        problems.append(dict(check="live_layer_order", error=repr(error)))

    wrong_maps = {
        "missing_layer": dict(list(mapping.items())[:-1]),
        "wrong_layer_id_same_count": {layer + 1: offset for layer, offset in mapping.items()},
        "permuted_buffer_order": {layer: len(mapping) - 1 - offset for layer, offset in mapping.items()},
        "duplicate_buffer_offset": {layer: 0 for layer in mapping},
        "noncontiguous_buffer_offsets": {layer: offset + 1 for layer, offset in mapping.items()},
    }
    rejected = []
    for name, wrong in wrong_maps.items():
        try:
            resident.get_layers(SimpleNamespace(full_attention_layer_id_mapping=wrong))
        except (AssertionError, ValueError, RuntimeError):
            rejected.append(name)
        else:
            problems.append(dict(check="invalid_map_accepted", case=name))

    # This is independent of the frame-size formula: every dense layer owns one
    # contiguous page in each K/V frame, with no overlap or uncovered elements.
    span = resident.P * resident.H * resident.D
    intervals = [(i * span, (i + 1) * span) for i in range(resident.L)]
    if (not intervals or intervals[-1][1] != want_frame["count"]
            or frame.count != want_frame["count"]
            or span != 256 * geometry.kv_heads * geometry.width):
        problems.append(dict(check="dense_frame_offsets", span=span, intervals=intervals,
                             expected_count=want_frame["count"]))
    return dict(pass_=not problems, geometry=actual, expected=expected,
                frame=got_frame, native_page_pair_bytes=resident.RAW_PAGE_BYTES,
                invalid_maps_rejected=rejected, problems=problems)


def configure_paths(package, work=None):
    """Use the frozen environment's actual import precedence."""
    environment = json.loads((package / "runtime/arms/full/environment.json").read_text())
    paths = [str(package)]
    overlay, shared = package / "runtime/arms/full/overlay", package / "runtime/shared"
    for value in environment["PYTHONPATH"].split(":"):
        if value.startswith("/work/"):
            rel = value[6:]
            candidates = [work / rel] if work else [overlay / rel, shared / rel]
            paths.extend(str(path) for path in candidates if path.is_dir())
    sys.path[:0] = paths
    os.environ.setdefault("RESIDENT_RUN", "/run/osdi")
    return environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--resident", type=Path, required=True)
    parser.add_argument("--work", type=Path,
                        help="materialized worker root; use this in live preflight")
    parser.add_argument("--cpu-import-stubs", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    package, source = args.package.resolve(), args.resident.resolve()
    configure_paths(package, args.work.resolve() if args.work else None)
    # Always load the real pinned model configuration and real codec format.
    geometry_module = load_module("osdi_tp8_geometry", package / "osdi_tp8_geometry.py")
    geometry = geometry_module.profile_geometry()
    framing = __import__("rev3_int4_cpu")
    with gpu_import_stubs(args.cpu_import_stubs):
        resident = load_module("resident_geometry_under_check", source)
        report = check(resident, geometry)
    report.update(resident=str(source), resident_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  framing=str(Path(framing.__file__).resolve()),
                  framing_sha256=hashlib.sha256(Path(framing.__file__).read_bytes()).hexdigest(),
                  geometry_source=str(package / "osdi_tp8_geometry.py"),
                  model_config_sha256=hashlib.sha256((package / "config/qwen35-122b.json").read_bytes()).hexdigest(),
                  mode="cpu_import_stubs" if args.cpu_import_stubs else "real_module_import",
                  gpu_kernels_executed=False)
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.json:
        args.json.write_text(text)
    print(text, end="")
    return 0 if report["pass_"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
