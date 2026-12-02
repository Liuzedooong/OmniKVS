"""Keep the production graph/overlap path for every batch without a packed owner."""
import json
from pathlib import Path

import run_host_arm as host


class GraphArm(host.Arm):
    def prepare(self, out, manifest, direct, port):
        new = super().prepare(out, manifest, direct, port)
        server = out / "server.sh"
        shell = host.patch_engine.replace(server.read_text(),
            "--disable-overlap-schedule --cuda-graph-backend-decode disabled "
            "--cuda-graph-backend-prefill disabled --attention-backend triton ",
            "--attention-backend triton ")
        profile_file = out / "resident-profile.json"
        profile = json.loads(profile_file.read_bytes())
        profile["worker_execution"] = "production-overlap-graphs-native-rows"
        if self.policy != "native":
            destination = host.PACKAGE + "/model_executor/model_runner.py"
            args = self.orig_mount(manifest, out, new, out / "mount-preview")
            stock = [arg for arg in args if arg.endswith(destination + ":ro")]
            assert len(stock) <= 1
            original = (Path(stock[0].rsplit(":", 2)[0]) if stock
                        else host.ROOT / destination.removeprefix("/work/"))
            path = out / "launch-sources/resident/model_runner.py"
            source = original.read_text()
            source = host.patch_engine.replace(source,
                "            can_run_graph = bool(\n                mode_check()",
                "            from graph_resident import packed_batch\n"
                "            private_execution = packed_batch(forward_batch)\n"
                "            can_run_graph = bool(\n                not private_execution and mode_check()")
            before = "                and self.prefill_cuda_graph_runner.can_run_graph(forward_batch)"
            source = host.patch_engine.replace(source, before, "                and not private_execution\n" + before)
            compile(source, str(path), "exec")
            path.write_text(source)
            self.mappings["model_runner"] = (stock[0] if stock else None, f"{path}:{destination}:ro")
            if stock:
                shell = host.patch_engine.replace(shell, host.get_sha(original), host.get_sha(path))
            profile["source_sha256"]["model_runner"] = dict(prior_sha256=host.get_sha(original),
                            overlay_sha256=host.get_sha(path),target=destination)
            for n in ("resident", "candidate_source", "host_execution", "resident_fa3", "graph_resident"):
                src = host.HERE / (n + ".py")
                path = out / "launch-sources/resident" / src.name
                path.write_bytes(src.read_bytes())
                # Isolate this experiment from subsequent development in the shared checkout.
                dst = "/work/" + str(src.relative_to(host.ROOT))
                self.mappings[n] = (None, f"{path}:{dst}:ro")
                profile["source_sha256"][n] = dict(overlay_sha256=host.get_sha(path),target=dst)
        server.write_text(shell)
        host.base.write(profile_file, profile)
        return new


if __name__ == "__main__":
    host.Arm = GraphArm
    host.main()
