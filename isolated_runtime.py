"""Run the unchanged frozen worker in a private mount namespace in an existing Pod.

All project mounts and shm are private to this process tree. Host training paths
are not rewritten. The receipt says rootfs (not Docker) and retains package pins.
"""
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys


def identity(rootfs, runtime):
    rootfs, runtime = Path(rootfs).resolve(), Path(runtime).resolve()
    records = {}
    for path in [rootfs / 'etc/os-release', rootfs / 'usr/bin/python3.12',
                 rootfs / 'var/lib/dpkg/status', runtime / 'pyvenv.cfg']:
        records[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    for path in sorted((runtime / 'bin').glob('*')):
        if path.is_file():
            records[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    for path in sorted((runtime / 'include/cuda-libraries').rglob('*')):
        if path.is_file():
            records[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    for path in sorted((runtime / 'lib/nvrtc').glob('*')):
        if path.is_file():
            records[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    # Package RECORD files pin distributions without repeatedly hashing CUDA's GB of libraries.
    for site in [runtime / 'lib/python3.12/site-packages', rootfs / 'opt/sglang-0521/lib/python3.12/site-packages']:
        for pattern in ('*.dist-info/RECORD', '*.dist-info/METADATA', '*.pth'):
            for path in sorted(site.glob(pattern)):
                records[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return 'isolated-rootfs-sha256:' + hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


def run(argv):
    spec = json.loads(Path(argv[0]).read_text())
    root = Path(spec['rootfs']).resolve()
    assert root.is_dir() and (root / 'usr/bin/python3.12').is_file()
    assert os.geteuid() == 0
    call = lambda *args: subprocess.run(args, check=True)
    call('mount', '--make-rprivate', '/')
    resource.setrlimit(resource.RLIMIT_MEMLOCK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))

    def bind(source, destination, readonly=False, recursive=False):
        source = Path(source).resolve(strict=True)
        target = root / destination.lstrip('/')
        assert str(target).startswith(str(root) + '/')
        if source.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch(exist_ok=True)
        call('mount', '--rbind' if recursive else '--bind', str(source), str(target))
        if readonly:
            call('mount', '-o', 'remount,bind,ro', str(target))

    bind('/dev', '/dev', recursive=True)
    bind('/proc', '/proc', recursive=True)
    call('mount', '--make-rslave', str(root / 'proc'))
    bind('/sys', '/sys', readonly=True)
    # /sys is a non-recursive bind. Make the existing cgroup hierarchy visible
    # explicitly so SGLang honors the Pod's memory limit rather than host RAM.
    # Every bind is private and read-only; no cgroup setting is changed.
    cgroup_root = Path('/sys/fs/cgroup')
    if cgroup_root.is_dir():
        hierarchy = []
        for line in Path('/proc/self/mountinfo').read_text().splitlines():
            before, after = line.split(' - ', 1)
            if after.split()[0] in {'cgroup', 'cgroup2'}:
                mountpoint = Path(before.split()[4])
                if mountpoint.is_relative_to(cgroup_root):
                    hierarchy.append(mountpoint)
        bind(cgroup_root, '/sys/fs/cgroup', readonly=True)
        for mountpoint in sorted(set(hierarchy), key=lambda p: len(p.parts)):
            if mountpoint != cgroup_root:
                bind(mountpoint, str(mountpoint), readonly=True)
    for name in ('hosts', 'hostname', 'resolv.conf'):
        if Path('/etc', name).exists():
            bind(Path('/etc', name), '/etc/' + name, readonly=True)
    for binary in ('/usr/bin/nvidia-smi', '/bin/nvidia-smi'):
        if Path(binary).exists():
            bind(binary, '/usr/bin/nvidia-smi', readonly=True)
            break
    # Use a separate shm of the same size as the guide; never remount the Pod's shm.
    call('mount', '-t', 'tmpfs', '-o', f"size={spec['shm_gib']}g,mode=1777", 'tmpfs', str(root / 'dev/shm'))
    for src, dst, mode in spec['mounts']:
        bind(src, dst, readonly=mode == 'readonly')
    lib = Path('/usr/lib64/libnvidia-ml.so.1')
    if lib.exists():
        bind(lib, '/opt/host-nvidia/libnvidia-ml.so.1', readonly=True)
    env = {'PATH': '/runtime/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',
           'HOME': '/run/osdi', 'PYTHONDONTWRITEBYTECODE': '1',
           'CPATH': '/runtime/include/cuda-libraries',
           'LD_LIBRARY_PATH': '/usr/local/cuda-13.0/compat:/usr/local/cuda-13.0/lib64:/runtime/lib/nvrtc:/opt/host-nvidia',
           **spec['env']}
    # Writable caches belong to this arm's run directory, never the model or training env.
    env.setdefault('CUDA_CACHE_PATH', '/run/osdi/cuda-cache')
    os.execv('/usr/sbin/chroot', ['chroot', str(root), '/usr/bin/env', '-i',
                               *[f'{k}={v}' for k, v in env.items()], '/runtime/bin/python', *argv[1:]])


if __name__ == '__main__':
    run(sys.argv[1:])
