"""The eager kernels read request-private descriptors. Native rows retain graph replay."""
import resident


def packed_batch(batch):
    if not resident.ACTIVE:
        return False
    return any(owner in resident.ACTIVE for owner in resident.owner_indices(batch))



def _missing_owners(batch):
    return [resident.ACTIVE[slot] for slot in resident.owner_indices(batch) if slot in resident.ACTIVE]


def allow_missing_prefill(runner, batch):
    from sglang.srt.model_executor.cuda_graph_config import Backend

    if runner.tp_size != 1 or runner.prefill_cuda_graph_runner.prefill_backend_name != Backend.BREAKABLE:
        return False
    owners = _missing_owners(batch)
    return len(owners) == 1 and "shape" in owners[0] and owners[0]["status"] == "compressed"


def verify_missing_prefill(batch, prior_calls):
    owner, = _missing_owners(batch)
    calls = resident.COUNTS["triton_prefill"] - prior_calls
    if calls != len(owner["layers"]) or not owner["last_use"]:
        raise RuntimeError("breakable prefill did not consume the authenticated Host segment on every FA layer")
    resident.write("missing_suffix_breakable_prefill", rid=owner["id"], consumed_layers=calls,
                   missing_tokens=owner["shape"].missing, head_tokens=owner["shape"].head,
                   request_slot=owner["owner"], batch_size=batch.batch_size)
