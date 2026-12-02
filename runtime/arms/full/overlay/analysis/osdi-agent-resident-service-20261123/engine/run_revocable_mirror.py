"""Stage a separately fingerprinted optional native mirror on a frozen Host arm."""
import json
import os
from pathlib import Path

import run_host_arm as host
from run_graph_arm import GraphArm
from patch_mirror_attention import patch_attention
from patch_revocable_mirror import (
    patch_candidate_source, patch_host_execution, patch_model_runner, patch_schedule_policy, patch_scheduler,
)


class MirrorGraph(GraphArm):
    def prepare(self, out, manifest, direct, port):
        new = super().prepare(out, manifest, direct, port)
        self.add_mirror(out)
        return new

    def add_mirror(self, out):
        assert self.policy in {"keep", "promote"}
        mode = os.environ.get("RESIDENT_MIRROR_MODE", "same-hq")
        policy = os.environ.get("RESIDENT_MIRROR_POLICY", "revocable")
        assert policy in {"revocable", "pin-if-fits"}
        assert mode in {"same-hq", "original-bf16", "disabled"}
        profile_path = out / "resident-profile.json"
        profile = json.loads(profile_path.read_bytes())
        server = out / "server.sh"
        sh = server.read_text()
        for name, patch in (
            ("scheduler", patch_scheduler),
            ("model_runner", patch_model_runner),
            ("host_execution", patch_host_execution),
            ("candidate_source", patch_candidate_source),
            ("schedule_policy", patch_schedule_policy),
            ("resident_fa3", patch_attention),
        ):
            path = Path(self.mappings[name][1].rsplit(":", 2)[0])
            old = host.get_sha(path)
            body = patch(path.read_text())
            compile(body, str(path), "exec")
            path.write_text(body)
            new_hash = host.get_sha(path)
            sh = sh.replace(old, new_hash)
            profile["source_sha256"][name]["overlay_sha256"] = new_hash
        for name in ("revocable_mirror", "mirror_attention", "mirror_pin_if_fits"):
            source = host.HERE / (name + ".py")
            path = out / "launch-sources/resident" / source.name
            body = source.read_bytes()
            compile(body, str(path), "exec")
            path.write_bytes(body)
            dst = "/work/" + str(source.relative_to(host.ROOT))
            self.mappings[name] = (None, f"{path}:{dst}:ro")
            profile["source_sha256"][name] = {"overlay_sha256": host.get_sha(path), "target": dst}
        profile["mirror_mode"] = mode
        profile["mirror_policy"] = policy
        shell_header, shell_body = sh.split("\n", 1)
        server.write_text(shell_header + "\n"
                          + f"export RESIDENT_MIRROR_MODE={mode}\n"
                          + f"export RESIDENT_MIRROR_POLICY={policy}\n" + shell_body)
        host.base.write(profile_path, profile)


if __name__ == "__main__":
    host.Arm = MirrorGraph
    host.main()
