"""Retain the version of an acknowledged GG frame while its native Host slot lives."""

from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import shlex
from threading import RLock


PIPELINE_SHA = "a934cb0b1ff107fe06b4c402d33f85f6eda0e762c2caa23f8e1316b82f8a4115"
DEBITED_SHA = "8005c40a75e2ec356826d27ffe451700a8259a7a99b1f586e3ce5880158ecea7"
from osdi_tp8_geometry import profile_geometry
_g = profile_geometry()
PAGE, LAYERS = 256, len(_g.dense_ids)
SLOT_FIELD = "_osdi_native_sealed_slot"


@dataclass(eq=False)
class NativeSlot:
    number: int
    live: bool = True
    frames: dict = field(default_factory=dict)


@dataclass(eq=False, frozen=True)
class Backing:
    slot: NativeSlot
    identity: tuple
    capture: int
    generation: int
    component: str
    nbytes: int


@dataclass(eq=False, frozen=True)
class AcknowledgedRead:
    registry: object
    backing: Backing

    def live(self):
        item = self.backing
        return (item.slot.live and item.slot.frames.get(item.identity) is item
                and self.registry._generation.get(item.identity) == item.generation)


class NativePool:
    def __init__(self, pool):
        self.pool = pool
        self.slots = {}
        self.lock = RLock()
        free, allocate, clear = pool.free, pool.alloc, pool.clear

        def release(indices):
            with self.lock:
                self.invalidate(indices)
                return free(indices)

        def alloc(*args, **kwargs):
            with self.lock:
                indices = allocate(*args, **kwargs)
                if indices is not None:
                    self.invalidate(indices)
                return indices

        def reset(*args, **kwargs):
            with self.lock:
                self.invalidate()
                return clear(*args, **kwargs)

        pool.free, pool.alloc, pool.clear = release, alloc, reset

    def invalidate(self, indices=None):
        if not self.slots:
            return
        if indices is None or getattr(getattr(indices, "device", None), "type", None) != "cpu":
            numbers = tuple(self.slots)
        else:
            numbers = {index // PAGE for index in indices.tolist()}
        for number in numbers:
            slot = self.slots.pop(number, None)
            if slot is not None:
                slot.live = False
                slot.frames.clear()


def capture_slot(registry, pool, page_size, number):
    """Bind the exact native allocation already selected by the normal backup path."""
    if (page_size != PAGE or getattr(pool, "logical_page_size", None) != PAGE
            or type(number) is not int or not 0 <= number < pool.logical_size // PAGE):
        return None
    with registry._lock:
        pools = getattr(registry, "_osdi_native_sealed_pools", None)
        if pools is None:
            pools = registry._osdi_native_sealed_pools = {}
        binding = pools.get(id(pool))
        if binding is None:
            binding = pools[id(pool)] = NativePool(pool)
        with binding.lock:
            return binding.slots.setdefault(number, NativeSlot(number))


def retire_capture(registry, ticket_id):
    """Return the ordinary capture ticket and retain metadata for successful native slots."""
    with registry._lock:
        ticket = registry._tickets[ticket_id]
        sealed = tuple(f.spec for f in ticket.frames.values()) if ticket.phase.name == "SEALED" else ()
        registry.forget_ticket(ticket_id)
        for spec in sealed:
            meta = spec.metadata
            slot = meta.get(SLOT_FIELD) if isinstance(meta, dict) else None
            if (not isinstance(slot, NativeSlot) or spec.component not in ("k", "v")
                    or meta.get("layout") != "layer_major" or meta.get("layers") != LAYERS
                    or meta.get("page_size") != PAGE or spec.sealed.data_ptr() != spec.key[1]):
                continue
            binding = registry._osdi_native_sealed_pools[spec.key[0]]
            with binding.lock:
                if binding.slots.get(slot.number) is slot and slot.live:
                    slot.frames[spec.key] = Backing(slot, spec.key, ticket_id, spec.generation,
                                                    spec.component, spec.sealed.nbytes)


def authorize(registry, pool, slot, frame, component):
    """Resolve a CRC-verified source under the stage's already-held native pin."""
    info = frame.request
    if (frame.lease is not None or frame.representation != "int4" or info.code != 1
            or info.pool is not pool or frame.key != info.key or frame.key[0] != id(pool)
            or not isinstance(info.metadata, dict) or info.metadata.get("slot") != slot):
        return None
    with registry._lock:
        binding = getattr(registry, "_osdi_native_sealed_pools", {}).get(id(pool))
        if binding is None or binding.pool is not pool or frame.key in registry._current:
            return None
        with binding.lock:
            native = binding.slots.get(slot)
            item = native.frames.get(frame.key) if native is not None else None
            if (item is None or item.component != component or item.nbytes != frame.value.nbytes
                    or item.nbytes != info.sealed.nbytes or info.sealed.data_ptr() != frame.key[1]
                    or frame.value.data_ptr() != frame.key[1]):
                return None
            claim = AcknowledgedRead(registry, item)
            return claim if claim.live() else None


def patch_pipeline(source):
    """Add two isolated hooks to the currently attested GG placement pipeline."""
    if sha256(source.encode()).hexdigest() not in (PIPELINE_SHA, DEBITED_SHA):
        raise ValueError("acknowledged Host version source fingerprint changed")
    hooks = {
        "        self.registry.forget_ticket(ticket_id)\n":
            "        from sealed_backing import retire_capture\n"
            "        retire_capture(self.registry, ticket_id)\n",
        "                            spec=FrameSpec(key,self.registry.next_generation(key),component,self.pool,claim.lease,raw,\n":
            "                            if component in ('k', 'v') and group.code == 1:\n"
            "                                from sealed_backing import SLOT_FIELD, capture_slot\n"
            "                                metadata[SLOT_FIELD] = capture_slot(self.registry, transfer.host_pool, group.page_size, slot)\n"
            "                            spec=FrameSpec(key,self.registry.next_generation(key),component,self.pool,claim.lease,raw,\n",
    }
    for before, after in hooks.items():
        if source.count(before) != 1:
            raise ValueError("acknowledged Host version source anchor changed")
        source = source.replace(before, after, 1)
    compile(source, "rev15_pipeline.py", "exec")
    return source


def attach_pipeline(arm, out, manifest, worker_path, shell, sources):
    """Bind the patched bytes to the exact inherited read-only OCI mount and SHA."""
    [line] = [entry for entry in shell.splitlines() if entry.startswith("export OSDI_PLACEMENT_POLICY_MANIFEST=")]
    policy = json.loads(shlex.split(line.split("=", 1)[1])[0])
    module = policy["modules"]["rev15_pipeline"]
    dst = module["target"]
    [stock] = [arg for arg in arm.orig_mount(manifest, out, worker_path, out / "mount-preview")
               if arg.endswith(f":{dst}:ro")]
    key = "decode_graph_debited_pipeline"
    original, mount = arm.mappings[key]
    mounted, target, mode = mount.rsplit(":", 2)
    path = Path(mounted)
    if (original != stock or target != dst or mode != "ro"
            or path != out / "launch-sources/decode-graph/budget_pipeline.py"
            or module["effective_sha256"] != DEBITED_SHA
            or sources[key] != dict(target=dst, overlay_sha256=DEBITED_SHA, prior_sha256=PIPELINE_SHA)
            or sha256(path.read_bytes()).hexdigest() != DEBITED_SHA):
        raise ValueError("unqualified native placement source mount")
    updated = patch_pipeline(path.read_text())
    digest = sha256(updated.encode()).hexdigest()
    sources[key].update(overlay_sha256=digest, pre_sealed_backing_sha256=DEBITED_SHA)
    path.write_text(updated)
    return shell.replace(DEBITED_SHA, digest)
