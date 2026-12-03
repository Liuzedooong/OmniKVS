"""Standalone diagnostic subset of the r3 Full mechanism fixture.

Call only after an isolated Full worker is ready, under the normal GPU-stage
controller. This module does not start workers, change runtime policy, write
audit.json/qualification.json, or substitute for the complete mechanism audit.
"""
import time

from assemble import write_json
from evidence import wait_drain
from osdi_tp8_geometry import PAGE, profile_geometry, require
from workload import Stream, ids


def private_branches(run, port, profile, budget, ranks, *,
                     labels=("pure", "mixed"), alive=None):
    """Keep the existing branch inputs/budgets, skip SSD/Host-return/successor."""
    require(tuple(labels) in (("pure",), ("mixed",), ("pure", "mixed")),
            "diagnostic labels must preserve the original branch order")
    slots, context = profile["native_slots"], profile["context"]
    seed_bound = (context - 8 * PAGE) // PAGE * PAGE
    peer_output, native_tail_reserve = 1024, 48 * PAGE
    peer_length = (slots - 4 * peer_output - native_tail_reserve) // 4 // PAGE * PAGE
    kv_frame_bytes = 2 * profile_geometry().frames()["k"]
    slab_cap = budget["slab_mib"] * 2**20 * 7 // 10 // kv_frame_bytes * PAGE
    seed = min(seed_bound, (slab_cap - 8 * PAGE) // 4096 * 4096)
    require(4 * peer_length + 4 * peer_output + native_tail_reserve <= slots
            and seed >= 8192 and 0 < slots - 4 * peer_length < seed,
            "private diagnostic violates the r3 branch geometry")
    write_json(run / "private-branch-plan.json", dict(
        purpose="Full private geometry diagnostic only; not a complete mechanism qualification",
        labels=list(labels), branch_seed_tokens=seed, rolling_slab_cap_tokens=slab_cap,
        peer_tokens=peer_length, peer_output_tokens=peer_output,
        native_tail_reserve_tokens=native_tail_reserve,
        removed_sections=["ssd-return", "host-return", "successor"],
        required_followup="complete unchanged Full mechanism smoke and formal workload"))
    requests = Stream(run, port)

    def request(name, prompt, new=1):
        return requests.send(name, prompt, new).result(timeout=420)

    def settle():
        wait_drain(run, ranks, time.time(), alive=alive)

    try:
        for label in labels:
            common = ids(f"{label}-common", seed - 6 * PAGE)
            branches = [common + ids(f"{label}-branch-{i}", 6 * PAGE) for i in range(2)]
            for i, branch in enumerate(branches):
                request(f"{label}-seed-{i}", branch + [4600])
                settle()
            for i in range((slots + seed - 1) // seed):
                request(f"{label}-turn-{i}", ids(f"{label}-turn-{i}", seed))
            settle()
            peers = [(f"{label}-peer-{i}", requests.send(
                f"{label}-peer-{i}", ids(f"{label}-peer-{i}", peer_length), peer_output))
                for i in range(4)]
            for name, future in peers:
                requests.until_tokens(name, 1, future)
            if label == "mixed":
                request("mixed-native-head", common[:4 * PAGE] + [4700])
            left = requests.send(f"{label}-reader-0", branches[0] + ids(f"{label}-tail-0", PAGE), 320)
            requests.until_tokens(f"{label}-reader-0", 2, left)
            right = requests.send(f"{label}-reader-1", branches[1] + ids(f"{label}-tail-1", PAGE), 176)
            left.result(timeout=420)
            right.result(timeout=420)
            for _, future in peers:
                future.result(timeout=420)
            settle()
        return requests.out
    finally:
        requests.close()
