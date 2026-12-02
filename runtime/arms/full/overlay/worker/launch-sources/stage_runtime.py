"""Hold per-owner stage and private views in the existing central GG arena."""
import torch

from batch_workspace import BatchWorkspace


def attach_owner(backup, rid, shape, state_bytes, ordinary_reserve):
    arena = getattr(backup, "_strict_batch_arena", None)
    if arena is None:
        arena = backup._strict_batch_arena = BatchWorkspace(backup, ordinary_reserve)
        arena._strict_copy = torch.cuda.Stream(device=backup.gpu_slab.device)
    if arena.ordinary_reserve != ordinary_reserve:
        return None
    if rid in arena.owners:
        raise RuntimeError("duplicate strict stage")
    for owner in tuple(arena.owners.values()):
        if getattr(owner, "decode_ready", False):
            owner.try_retire_prefill()
    return arena.try_attach(rid, shape, state_bytes=state_bytes)


def wait_workspace(workspace):
    workspace.batch._sync(tuple(workspace._tails.values()))
    packed = getattr(workspace, "_packed_frames", None)
    if packed is not None:
        packed.close("owner_host_release")


def quarantine_workspace(workspace, error):
    arena = workspace.batch
    scratch = getattr(arena,"_strict_decode_scratch",None)
    if scratch is not None and not scratch[0].closed:
        scratch[0].quarantine(error)
    if not arena.failed:
        arena._quarantine(error)


def close_workspace(workspace):
    arena = workspace.batch
    scratch = getattr(arena,"_strict_decode_scratch",None)
    last = len(arena.owners) == 1
    if scratch is not None and last:
        try:
            arena._sync(tuple(scratch[-1].values()))
        except BaseException as error:
            scratch[0].quarantine(error)
            raise
    workspace.close()
    if scratch is not None and last:
        scratch[0].release()
        arena._strict_decode_scratch = None
