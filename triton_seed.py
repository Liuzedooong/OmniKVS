"""Copy only verified same-arm compiler artifacts into a fresh worker lane."""
from pathlib import Path
import hashlib
import json
import shutil


def seed_cache(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or not (source / 'physical-drain.json').is_file():
        raise ValueError('cache seed requires a distinct completed, drained source lane')
    read = lambda p: json.loads(p.read_text())
    for name in ('profile.json', 'command.json'):
        if read(source / name) != read(destination / name):
            raise ValueError('cache seed configuration mismatch: ' + name)
    old, new = (read(p / 'mounts.json') for p in (source, destination))
    for key in ('arm', 'independent', 'engine', 'effective'):
        if old[key] != new[key]:
            raise ValueError('cache seed deployed code mismatch: ' + key)
    root, target = source / 'triton', destination / 'triton'
    if (not root.is_dir() or root.is_symlink() or target.is_symlink()
            or (target.exists() and (not target.is_dir() or any(target.iterdir())))):
        raise ValueError('cache source missing or destination not empty')
    files = sorted(root.rglob('*'))
    if any(p.is_symlink() for p in files):
        raise ValueError('cache seed must not contain symlinks')
    manifest = []
    target.mkdir(exist_ok=True)
    for path in files:
        if not path.is_file():
            continue
        before = path.stat()
        data = path.read_bytes()
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError('cache source changed during copy')
        relative = path.relative_to(root)
        output = target / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(data)
        checksum = hashlib.sha256(data).hexdigest()
        if hashlib.sha256(output.read_bytes()).hexdigest() != checksum:
            raise ValueError('copied cache digest mismatch')
        manifest.append({'path': str(relative), 'bytes': len(data), 'sha256': checksum})
    if not any(p['path'].endswith(('.cubin', '.ptx')) for p in manifest):
        raise ValueError('cache seed contains no compiled GPU artifact')
    result = {'policy': 'same-arm kernel-cache seed; fresh model process and empty KV/Host/SSD history',
              'source_lane': str(source), 'files': manifest,
              'scope': 'Compiler cache only. New shapes may still compile; inspect triton-replay.json.',
              'bundled_private_seed_enabled': False}
    (destination / 'triton-seed.json').write_text(json.dumps(result, indent=2) + '\n')
    return result
