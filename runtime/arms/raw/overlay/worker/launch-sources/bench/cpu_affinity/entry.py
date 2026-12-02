"""Versioned CPU-affinity parser extension for explicit physical-core presets."""
import hashlib
import json
import subprocess
from pathlib import Path


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(root, backend_snapshot, preset):
    if preset not in ('baseline8','local16','local24'):
        raise ValueError('unsupported CPU affinity preset')
    if preset=='baseline8':
        return {'preset':preset,'active_overlay':False}
    root=Path(root).resolve(); backend=Path(backend_snapshot).resolve(); backend.relative_to(root)
    path=root/'bench/cpu_affinity/manifest.json'; spec=json.loads(path.read_text())
    base=str((backend/'rev15_observability.py').relative_to(root))
    required={'schema':'osdi_cpu_affinity_v1','base_source':base,
              'effective_source':'bench/cpu_affinity/rev15_observability.py',
              'patch_source':'bench/cpu_affinity/rev15_observability.patch',
              'container_target':'/work/'+base}
    if any(spec.get(k)!=v for k,v in required.items()):
        raise ValueError('CPU affinity overlay scope differs')
    for k,h in [('base_source','base_sha256'),('effective_source','effective_sha256'),('patch_source','patch_sha256')]:
        p=(root/spec[k]).resolve();p.relative_to(root)
        if _sha(p)!=spec.get(h):
            raise ValueError('CPU affinity overlay SHA differs')
    applied=subprocess.run(['patch','-s','-o','-',str(root/spec['base_source']),'-i',str(root/spec['patch_source'])],
                           capture_output=True,check=True,timeout=10).stdout
    if hashlib.sha256(applied).hexdigest()!=spec['effective_sha256']:
        raise ValueError('CPU affinity patch does not produce source')
    return {**spec,'preset':preset,'active_overlay':True,
            'manifest_source':str(path.relative_to(root)),
            'manifest_sha256':_sha(path),'bind_read_only':True}


def mounts(spec,output):
    if not spec['active_overlay']:
        return []
    frozen=Path(output)/'launch-sources'/spec['effective_source']
    if _sha(frozen)!=spec['effective_sha256']:
        raise RuntimeError('frozen CPU affinity source differs')
    return ['-v',str(frozen)+':'+spec['container_target']+':ro']


def audit(rows,spec):
    found=[x for x in rows if x.get('event')=='osdi_cpu_affinity_module_verified']
    pids={x.get('pid') for x in rows if x.get('event')=='rev15_runtime_verified'}
    if (not found or len(pids)!=1 or not pids<={x.get('pid') for x in found} or
            any(x.get('module_path')!=spec['container_target'] or x.get('sha256')!=spec['effective_sha256'] for x in found)):
        raise RuntimeError('actual CPU affinity module differs')
    return {'status':'PASS','preset':spec['preset'],'effective_sha256':spec['effective_sha256']}
