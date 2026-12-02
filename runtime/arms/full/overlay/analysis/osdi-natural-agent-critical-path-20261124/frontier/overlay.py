"""Build a fresh serving arm with optional movement of the native/Host boundary."""
import json
from pathlib import Path

from missing_suffix.overlay import MissingSuffixArm, ROOT, base, get_sha, replace


def policy(source):
    mutex = """        with self._lock_node(req.last_node):
            admission = self._select_prefill_admission("""
    scope = """        from contextlib import ExitStack
        with ExitStack() as natural_native_pin:
            natural_native_pin.enter_context(self._lock_node(req.last_node))
            admission = self._select_prefill_admission("""
    source = replace(source, mutex, scope)
    after = """                if partial is not None:
                    return partial
"""
    return replace(source, after, after + """                from frontier.admission import try_after_denial
                return try_after_denial(
                    self, req, total_tokens, mamba_gap_reserve,
                    dict(host_hit_length=req.host_hit_length, swa_host_hit_length=req.swa_host_hit_length,
                         truncation_align_size=truncation_align_size, has_chunked_req=has_chunked_req),
                    AddReqResult, natural_native_pin,
                )
""")


class FrontierArm(MissingSuffixArm):
    def attach_missing(self, out):
        super().attach_missing(out)
        path, target, _ = self.mappings["schedule_policy"][1].rsplit(":", 2)
        policy_file = Path(path)
        if not policy_file.is_relative_to(out / "launch-sources"):
            raise RuntimeError("policy must be private to this arm")
        before = get_sha(policy_file)
        updated = policy(policy_file.read_text())
        compile(updated, path, "exec")
        policy_file.write_text(updated)
        digest = get_sha(policy_file)
        server = out / "server.sh"
        server.write_text(replace(server.read_text(), before, digest))
        profile_path = out / "resident-profile.json"
        profile = json.loads(profile_path.read_bytes())
        profile["source_sha256"]["schedule_policy"]["overlay_sha256"] = digest
        module = Path(__file__).resolve().with_name("admission.py")
        frozen = out / "launch-sources" / "resident" / "frontier"
        frozen.mkdir()
        copy = frozen / module.name
        copy.write_bytes(module.read_bytes())
        compile(copy.read_text(), str(copy), "exec")
        destination = "/work/" + str(module.relative_to(ROOT))
        self.mappings["frontier_admission"] = None, f"{copy}:{destination}:ro"
        profile["source_sha256"]["frontier_admission"] = dict(overlay_sha256=get_sha(copy), target=destination)
        profile["move_only_backed_native_edges"] = True
        base.write(profile_path, profile)
