"""Run a production Weka arm with the qualified shared packed metadata."""
from argparse import ArgumentParser
import os
import sys

from overlay import attach
import run_host_arm as host
from run_graph_arm import GraphArm


def main():
    parser = ArgumentParser(add_help=False)
    policies = ("off", "revocable", "pin-if-fits")
    parser.add_argument("--mirror-policy", choices=policies)
    args, other = parser.parse_known_args()
    mirror = args.mirror_policy or os.environ.get("RESIDENT_MIRROR_POLICY", "off")
    if mirror not in policies:
        parser.error("RESIDENT_MIRROR_POLICY must be off, revocable, or pin-if-fits")
    base_port = os.environ.get("RESIDENT_METADATA_PORT_BASE")
    if base_port is not None:
        if not base_port.isdecimal() or not 1024 <= int(base_port) <= 65533:
            parser.error("invalid RESIDENT_METADATA_PORT_BASE")
        host.weka.PORT = int(base_port) + ("off", "pin-if-fits", "revocable").index(mirror)
    graph = GraphArm
    if mirror != "off":
        from run_revocable_mirror import MirrorGraph

        os.environ["RESIDENT_MIRROR_MODE"] = "original-bf16"
        os.environ["RESIDENT_MIRROR_POLICY"] = mirror
        graph = MirrorGraph

    class Arm(graph):
        def __init__(self, policy, *values, **options):
            if policy == "native" and mirror != "off":
                raise ValueError("mirror policy requires keep or promote")
            super().__init__(policy, *values, **options)

        def prepare(self, out, manifest, direct, port):
            relocated = super().prepare(out, manifest, direct, port)
            if self.policy != "native":
                attach(self, out, optimize=True)
            return relocated

    if "-h" in other or "--help" in other:
        print("Additional option: --mirror-policy {off,revocable,pin-if-fits} (defaults to RESIDENT_MIRROR_POLICY, then off)")
    host.Arm = Arm
    sys.argv[1:] = other
    host.main()


if __name__ == "__main__":
    main()
