"""Use the existing shared-address workspace in a single-owner decode batch."""

from dataclasses import dataclass, field
from os import environ
from time import monotonic_ns

from page_plan import build


PAGE = 256
ROLLING = 32
ENABLED = environ["OSDI_MIXED_PAGE_INDEX"] == "1"


@dataclass
class IndexState:
    cookie: object = field(default_factory=object)
    builds: int = 0
    layers: list = field(default_factory=list)


def page_views(plan, private, workspace):
    if not private:
        return None, None
    _, first = next(iter(private.values()))
    arena = first.obj["arena_owner"].batch
    if not ENABLED or workspace is None or len(private) != 1 or len(plan.rows) < 2 or plan.step_reads:
        arena._mixed_page_cookie = None
        return None, None
    scratch = workspace[-1].view(-1)
    n = plan.indices.numel() // PAGE + len(plan.rows) + 1
    if (n + ROLLING > scratch.numel() or scratch.dtype != plan.indices.dtype
            or scratch.device != plan.indices.device or plan.local_slots.numel() != ROLLING * PAGE):
        arena._mixed_page_cookie = None
        return None, None
    native, rolling = scratch[:n], scratch[n:n + ROLLING]
    stamp = plan.page_state
    if getattr(arena, "_mixed_page_cookie", None) is not stamp.cookie:
        # Publish the CPU stamp only after both writes were enqueued on the
        # same stream as the consumer. The existing workspace fence owns it.
        arena._mixed_page_cookie = None
        build(plan.offsets, plan.indices, out=native)
        rolling.copy_(plan.local_slots[::PAGE])
        arena._mixed_page_cookie = stamp.cookie
        stamp.builds += 1
    return native, rolling


def record(plan, private, layer, native, rolling):
    if len(private) != 1 or len(plan.rows) < 2:
        return
    stamp = plan.page_state
    stamp.layers.append((layer.layer_id, native is not None and rolling is not None))
    _, owner = next(iter(private.values()))
    lead = owner.obj
    if layer.layer_id != lead["layers"][-1]:
        return
    import resident

    resident.write(
        "mixed_page_decode_step", monotonic_ns=monotonic_ns(), owner=lead["id"],
        step=lead["strict_multi_steps"]["decode"], rows=len(plan.rows),
        layers=[num for num, _ in stamp.layers],
        checked_layers=[num for num, checked in stamp.layers if checked],
        builds=stamp.builds, native_slots=plan.indices.numel(),
        native_bytes=0 if native is None else native.nbytes,
        rolling_bytes=0 if rolling is None else rolling.nbytes,
        metadata_from="live_decode_csr",
    )
