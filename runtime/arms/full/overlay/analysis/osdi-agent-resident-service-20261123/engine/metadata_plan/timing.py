"""Qualification-only paired timing of actual packed consumer forwards."""
from contextlib import contextmanager
import time

import torch

completed = []
rid = None


@contextmanager
def packed_layer(layer, batch):
    import resident

    global rid
    obj = next(iter(resident.ACTIVE.values()),None)
    if obj is None or not obj.get("host") or not batch.forward_mode.is_decode():
        yield
        return
    row = getattr(batch,"_osdi_metadata_timing",None)
    if row is False:
        yield
        return
    first = layer.layer_id == obj["layers"][0]
    last = layer.layer_id == obj["layers"][-1]
    if first:
        assert row is None
        if obj["owner"] not in resident.owner_indices(batch):
            batch._osdi_metadata_timing = False
            yield
            return
        mirror = obj.get("borrowed_native_pages")
        mark = torch.cuda.Event(enable_timing=True)
        mark.record()
        row = [mark,None,time.perf_counter_ns(),0,0,
               0 if mirror is None else mirror.numel(),batch.batch_size]
        batch._osdi_metadata_timing = row
        rid = obj["id"]
    if row is None:
        raise RuntimeError("packed timing omitted first layer")
    start = time.perf_counter_ns()
    yield
    row[3] += time.perf_counter_ns()-start
    row[4] += 1
    if last:
        assert row[4] == len(obj["layers"])
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        row[1] = end
        completed.append(row)


def finish(rid_finished):
    import resident

    global rid
    if rid_finished != rid or not completed:
        return
    completed[-1][1].synchronize()
    rows = [dict(index=i, gpu_span_first_to_last_layer_ms=start.elapsed_time(end), cpu_packed_calls_ms=cpu/1e6,
                 layers=layers, borrowed_pages=pages, batch=batch, first_layer_launch_monotonic_ns=launch)
            for i,(start,end,launch,cpu,layers,pages,batch) in enumerate(completed)]
    resident.write("metadata_qualification_decode_timing",rid=rid,rows=rows)
    completed.clear()
    rid = None
