"""Validated, versioned entry for static component encode-placement probes."""
import hashlib
import json
import subprocess
from pathlib import Path

POLICIES = ('default', 'cpu_temporal', 'cpu_kv')


def validate_scope(policy, modes, restore_policy, codec_policy, scratch):
    if policy not in POLICIES:
        raise ValueError('unsupported encode placement')
    if policy == 'default':
        return
    if (list(modes) != ['GG'] or restore_policy != 'cpu_optimized' or
            codec_policy != 'optimized' or scratch is not None):
        raise ValueError('component encode placement requires single GG, cpu_optimized restore, optimized CPU codec and no scratch overlay')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(root, backend_snapshot, policy):
    if policy not in POLICIES:
        raise ValueError('unsupported encode placement')
    if policy == 'default':
        return {'policy': policy, 'active_overlay': False}
    root=Path(root).resolve(); backend=Path(backend_snapshot).resolve()
    backend.relative_to(root)
    manifest_path=root/'bench/encode_placement/manifest.json'
    spec=json.loads(manifest_path.read_text())
    if spec.get('schema')!='osdi_encode_placement_v1' or spec.get('policies')!=list(POLICIES):
        raise ValueError('encode placement manifest schema or scope differs')
    if set(spec.get('modules',{}))!={'rev15_pipeline','rev15_admission'}:
        raise ValueError('encode placement module set differs')
    for name,item in spec['modules'].items():
        base=str((backend/(name+'.py')).relative_to(root))
        if (item.get('base_source')!=base or item.get('target')!='/work/'+base or
                item.get('overlay')!='bench/encode_placement/'+name+'.py' or
                item.get('patch')!='bench/encode_placement/'+name+'.patch'):
            raise ValueError('encode placement module scope differs')
        for k,h in [('base_source','base_sha256'),('overlay','effective_sha256'),('patch','patch_sha256')]:
            p=(root/item[k]).resolve();p.relative_to(root)
            if _sha(p)!=item.get(h):
                raise ValueError('encode placement source SHA differs: '+name+'/'+k)
        applied=subprocess.run(['patch','-s','-o','-',str(root/item['base_source']),'-i',str(root/item['patch'])],
                               capture_output=True,check=True,timeout=10).stdout
        if hashlib.sha256(applied).hexdigest()!=item['effective_sha256']:
            raise ValueError('encode placement patch does not produce effective source')
    helper=spec.get('helper',{})
    if helper.get('source')!='bench/encode_placement/placement.py' or _sha(root/helper['source'])!=helper.get('sha256'):
        raise ValueError('encode placement helper differs')
    return {**spec,'policy':policy,'active_overlay':True,
            'manifest_source':str(manifest_path.relative_to(root)),
            'manifest_sha256':_sha(manifest_path),'bind_read_only':True}


def mounts(spec, output):
    if not spec['active_overlay']:
        return []
    result=[]
    for item in spec['modules'].values():
        path=Path(output)/'launch-sources'/item['overlay']
        if _sha(path)!=item['effective_sha256']:
            raise RuntimeError('frozen encode placement module differs')
        result.extend(['-v',str(path)+':'+item['target']+':ro'])
    helper=Path(output)/'launch-sources'/spec['helper']['source']
    if _sha(helper)!=spec['helper']['sha256']:
        raise RuntimeError('frozen encode placement helper differs')
    # The helper is imported from this exact read-only file through PYTHONPATH.
    target='/work/analysis/'+Path(output).name+'/launch-sources/'+spec['helper']['source']
    result.extend(['-v',str(helper)+':'+target+':ro'])
    return result


def audit(rows,spec):
    checks=[x for x in rows if x.get('event')=='osdi_encode_placement_module_verified']
    actual={x.get('module'):x for x in checks}
    expected={name:(item['target'],item['effective_sha256'])
              for name,item in spec['modules'].items()}
    expected['placement']=(spec['helper_target'],spec['helper']['sha256'])
    if set(actual)!=set(expected):
        raise RuntimeError('encode placement actual import evidence incomplete')
    for name,(path,sha) in expected.items():
        if actual[name].get('module_path')!=path or actual[name].get('sha256')!=sha:
            raise RuntimeError('encode placement actual import differs')
    policies=[x for x in rows if x.get('event')=='rev15_encode_placement_installed']
    wanted={'placement':spec['policy'],
            'kv_encode':'cpu' if spec['policy']=='cpu_kv' else 'gpu',
            'temporal_encode':'cpu' if spec['policy']=='cpu_temporal' else 'gpu',
            'restore':'gpu'}
    if len(policies)!=1 or any(policies[0].get(k)!=v for k,v in wanted.items()):
        raise RuntimeError('encode placement runtime policy differs')
    return {'status':'PASS',**wanted,'module_count':len(actual)}
