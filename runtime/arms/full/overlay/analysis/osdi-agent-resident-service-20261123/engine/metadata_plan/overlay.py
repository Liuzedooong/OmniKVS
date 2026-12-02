"""Mount the common packed metadata implementation in new run directories only."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from patch_engine import replace
from run_host_arm import ROOT, base, get_sha


def resident_source(source):
    start = "    if not ACTIVE:\n        return False\n    owners = owner_indices(forward_batch)\n"
    patch = """    if not ACTIVE:
        return False
    if any(obj.get("host", False) for obj in ACTIVE.values()):
        from metadata_plan.packed_metadata import decode as packed_decode
        return packed_decode(backend, layer, forward_batch, q, out, indptr, indices,
                             logits, k_descale, v_descale, logit_cap, sinks, score_mod, aux_tensors)
    owners = owner_indices(forward_batch)
"""
    return replace(source,start,patch)


def extend_source(source):
    start = """    if not resident.ACTIVE:
        return flash_attn_with_kvcache(**kwargs)
"""
    patch = start + """    if any(obj.get("host", False) for obj in resident.ACTIVE.values()):
        from metadata_plan.packed_metadata import extend as packed_extend
        return packed_extend(forward_batch, layer, **kwargs)
"""
    return replace(source,start,patch)


def binding_source(source):
    start = '        checkpoint["owner"] = slot\n'
    patch = """        from metadata_plan.packed_metadata import certify_binding
        certify_binding(batch, req, checkpoint, slot)
""" + start
    return replace(source,start,patch)


def timing_resident(source):
    return source + '''

# Qualification instrumentation only. The running production source never mounts this.
_metadata_original_decode = decode
def decode(backend, layer, forward_batch, *args, **options):
    from metadata_plan.timing import packed_layer
    with packed_layer(layer, forward_batch):
        return _metadata_original_decode(backend, layer, forward_batch, *args, **options)
'''


def timing_release(source):
    start = '    descriptor["release"]()\n    descriptor["frames"] = None\n'
    patch = """    from metadata_plan.timing import finish
    finish(descriptor["id"])
""" + start
    return replace(source,start,patch)


def attach(arm, out, *, optimize, timing=False):
    assert (out/"resident-profile.json").is_file() and not (out/"container-id").exists()
    profile_path = out/"resident-profile.json"
    profile = json.loads(profile_path.read_bytes())
    server = out/"server.sh"
    shell = server.read_text()
    transformations = []
    if optimize:
        transformations += [("resident",resident_source),("host_execution",binding_source),
                            ("resident_fa3",extend_source)]
    if timing:
        transformations += [("resident",timing_resident),("host_execution",timing_release)]
    for name, transform in transformations:
        path = Path(arm.mappings[name][1].rsplit(":",2)[0])
        previous = get_sha(path)
        result = transform(path.read_text())
        compile(result,str(path),"exec")
        path.write_text(result)
        current = get_sha(path)
        profile["source_sha256"][name]["overlay_sha256"] = current
        shell = shell.replace(previous,current)

    names = (["packed_metadata"] if optimize else []) + (["timing"] if timing else [])
    for name in names:
        upstream = HERE/(name+".py")
        path = out/"launch-sources"/"resident"/upstream.name
        data = upstream.read_bytes()
        compile(data,str(path),"exec")
        path.write_bytes(data)
        target = "/work/" + str(upstream.relative_to(ROOT))
        arm.mappings[name] = (None,f"{path}:{target}:ro")
        profile["source_sha256"][name] = {"target":target,"overlay_sha256":get_sha(path)}
    server.write_text(shell)
    profile["packed_metadata_variant"] = "forward-plan" if optimize else "frozen-original"
    profile["packed_metadata_timing"] = timing
    base.write(profile_path,profile)
