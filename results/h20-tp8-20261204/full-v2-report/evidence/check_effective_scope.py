"""CPU materialization and byte-level baseline scope check for Full-v2."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / 'source-h20-v06'
NEW = ROOT / 'source-h20-v07-full-v2'

def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')

def materialize(source, arm, dest):
    code = '''
import sys,json
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,sys.argv[1])
import assemble
from osdi_tp8_geometry import profile_geometry
profile=json.loads((Path(sys.argv[1])/'config/h20.json').read_text())
assemble.materialize(Path(sys.argv[3]),sys.argv[2],profile,
    profile_geometry().budget(profile,arm=sys.argv[2]),list(range(192)),32970,replay=True)
'''
    subprocess.run([sys.executable,'-B','-c',code,str(source),arm,str(dest)],check=True)

def hashes(root):
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts}

if __name__ == '__main__':
    base_files, new_files = hashes(BASE), hashes(NEW)
    differences = sorted(k for k in set(base_files)|set(new_files) if base_files.get(k)!=new_files.get(k))
    assert all(not k.startswith('runtime/arms/'+arm+'/') for k in differences
               for arm in ('raw','naive','strong-gg'))
    assert not any(k.startswith(('runtime/shared/','config/','vendor/')) for k in differences)
    result = dict(epoch=time.time(), source_changes=differences, arms={})
    for arm in ('raw','naive','strong-gg'):
        records=[]
        for label,source in [('base',BASE),('candidate',NEW)]:
            dest=HERE/f'scope-{arm}-{label}'
            assert not dest.exists()
            materialize(source,arm,dest)
            records.append({name:json.loads((dest/name).read_text()) for name in ('mounts.json','command.json','profile.json')})
            write(HERE/f'{arm}-{label}-effective.json',records[-1])
            shutil.rmtree(dest)
        assert records[0]==records[1],arm
        result['arms'][arm]=dict(effective_files=len(records[0]['mounts.json']['effective']),
            all_effective_file_hashes_equal=True,command_and_environment_equal=True,profile_equal=True)
    dest=HERE/'materialized-full'
    if dest.exists():
        old=HERE/'materialized-full-before-final-census'
        assert not old.exists()
        dest.rename(old)
    materialize(NEW,'full',dest)
    assert all(hashlib.sha256((dest/'work'/k).read_bytes()).hexdigest()==v
               for k,v in json.loads((dest/'mounts.json').read_text())['effective'].items())
    result['full_materialized_mounts_sha256']=hashlib.sha256((dest/'mounts.json').read_bytes()).hexdigest()
    result['passed']=True
    write(HERE/'EFFECTIVE_SCOPE.json',result)
    print(json.dumps(result))
