"""Compiler seeding must preserve cold histories and reject incompatible lanes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from triton_seed import seed_cache


def lane(root, name, arm='raw'):
    p = root / name
    p.mkdir()
    for n, v in [('profile.json', {'native_slots': 393216}),
                 ('command.json', {'env': {'OSDI_PREFETCH_TIMING': 'late'}, 'args': ['--tp-size', '8']}),
                 ('mounts.json', {'arm': arm, 'independent': False, 'engine': 'sha', 'effective': {'kernel.py': 'a'}})]:
        (p / n).write_text(json.dumps(v))
    return p


with TemporaryDirectory() as tmp:
    root = Path(tmp)
    src = lane(root, 'source')
    (src / 'physical-drain.json').write_text('{}')
    (src / 'triton/key').mkdir(parents=True)
    (src / 'triton/key/kernel.cubin').write_bytes(b'compiler-artifact')
    (src / 'triton/key/kernel.json').write_text('{"path":"/run/osdi/triton/key/kernel.cubin"}')
    (src / 'sensitive-history').write_bytes(b'must-not-be-copied')
    dst = lane(root, 'destination')
    (dst / 'triton').mkdir()  # assemble creates this empty mount before seeding
    result = seed_cache(src, dst)
    try:
        seed_cache(src, dst)
    except ValueError:
        pass
    else:
        raise AssertionError('nonempty destination accepted')
    assert len(result['files']) == 2 and not (dst / 'sensitive-history').exists()
    assert (dst / 'triton/key/kernel.cubin').read_bytes() == b'compiler-artifact'
    for i, (name, value) in enumerate([
        ('profile.json', {'native_slots': 1}),
        ('command.json', {'env': {'OSDI_PREFETCH_TIMING': 'early'}, 'args': ['--tp-size', '8']}),
        ('mounts.json', {'arm': 'full', 'independent': False, 'engine': 'sha', 'effective': {'kernel.py': 'a'}}),
        ('mounts.json', {'arm': 'raw', 'independent': False, 'engine': 'sha', 'effective': {'kernel.py': 'different'}})]):
        bad = lane(root, f'bad-{i}')
        (bad / name).write_text(json.dumps(value))
        try:
            seed_cache(src, bad)
        except ValueError:
            pass
        else:
            raise AssertionError('incompatible seed accepted')
        assert not (bad / 'triton').exists()
    (src / 'triton/link').symlink_to(src / 'sensitive-history')
    try:
        seed_cache(src, lane(root, 'symlink'))
    except ValueError:
        pass
    else:
        raise AssertionError('symlink seed accepted')
print('PASS compiler-only copy, configuration/code/arm drift and symlink rejection')
