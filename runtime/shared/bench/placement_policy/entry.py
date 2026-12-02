"""Frozen placement observation/intervention overlay with common source guard."""
import hashlib
import json
import subprocess
from pathlib import Path

POLICIES = ('off', 'observe', 'resource_temporal', 'opportunistic_temporal')


def validate_scope(policy, mode, static_placement):
    if policy not in POLICIES:
        raise ValueError('unsupported placement policy')
    if policy == 'off':
        return
    if mode not in ('GG', 'CG') or (mode == 'CG' and static_placement != 'default'):
        raise ValueError('placement observation supports GG or default CG')
    if mode == 'GG' and static_placement not in ('default', 'cpu_temporal'):
        raise ValueError('unqualified static placement')
    if policy in ('resource_temporal', 'opportunistic_temporal') and (mode != 'GG' or static_placement != 'default'):
        raise ValueError(policy + ' requires GG default placement')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(root, backend_snapshot, policy, mode, static_placement):
    validate_scope(policy, mode, static_placement)
    if policy == 'off':
        return {'policy': policy, 'mode': mode, 'static_placement': static_placement,
                'active_overlay': False}
    root=Path(root).resolve(); backend=Path(backend_snapshot).resolve()
    backend.relative_to(root)
    manifest_path=root/'bench/placement_policy/manifest.json'
    spec=json.loads(manifest_path.read_text())
    if spec.get('schema')!='osdi_placement_policy_v1' or spec.get('policies')!=list(POLICIES):
        raise ValueError('placement policy manifest schema differs')
    if set(spec.get('modules',{}))!={'rev15_pipeline','rev15_admission','rev15_lifecycle'}:
        raise ValueError('placement policy module set differs')
    for name,item in spec['modules'].items():
        base=str((backend/(name+'.py')).relative_to(root))
        if (item.get('base_source')!=base or item.get('target')!='/work/'+base or
                item.get('overlay')!='bench/placement_policy/'+name+'.py' or
                item.get('patch')!='bench/placement_policy/'+name+'.patch'):
            raise ValueError('placement policy module scope differs')
        for key,digest in [('base_source','base_sha256'),('overlay','effective_sha256'),('patch','patch_sha256')]:
            path=(root/item[key]).resolve();path.relative_to(root)
            if _sha(path)!=item.get(digest):
                raise ValueError('placement policy source SHA differs: '+name+'/'+key)
        applied=subprocess.run(['patch','-s','-o','-',str(root/item['base_source']),'-i',str(root/item['patch'])],
                               capture_output=True,check=True,timeout=10).stdout
        if hashlib.sha256(applied).hexdigest()!=item['effective_sha256']:
            raise ValueError('placement patch does not reproduce effective source')
    if set(spec.get('helpers',{}))!={'placement_policy_helper','placement_policy_observer'}:
        raise ValueError('placement helper set differs')
    for name,item in spec['helpers'].items():
        if item.get('source')!='bench/placement_policy/'+name+'.py' or _sha(root/item['source'])!=item.get('sha256'):
            raise ValueError('placement helper SHA or scope differs: '+name)
    return {**spec,'policy':policy,'mode':mode,'static_placement':static_placement,
            'active_overlay':True,'manifest_source':str(manifest_path.relative_to(root)),
            'manifest_sha256':_sha(manifest_path),'bind_read_only':True}


def mounts(spec, output):
    if not spec['active_overlay']:
        return []
    result=[]
    for item in spec['modules'].values():
        path=Path(output)/'launch-sources'/item['overlay']
        if _sha(path)!=item['effective_sha256']:
            raise RuntimeError('frozen placement module differs')
        result.extend(['-v',str(path)+':'+item['target']+':ro'])
    for name,item in spec['helpers'].items():
        helper=Path(output)/'launch-sources'/item['source']
        if _sha(helper)!=item['sha256']:
            raise RuntimeError('frozen placement helper differs')
        target='/work/analysis/'+Path(output).name+'/launch-sources/'+item['source']
        if spec.get('helper_targets',{}).get(name,target)!=target:
            raise RuntimeError('placement helper target differs')
        result.extend(['-v',str(helper)+':'+target+':ro'])
    return result


def audit(rows,spec,scheduler_pid=None):
    installed=[x for x in rows if x.get('event')=='osdi_placement_policy_installed']
    wanted={k:spec[k] for k in ('policy','mode','static_placement')}
    if len(installed)!=1 or any(installed[0].get(k)!=v for k,v in wanted.items()):
        raise RuntimeError('placement runtime policy differs')
    pid=installed[0].get('pid')
    if type(pid) is not int or pid<=0 or (scheduler_pid is not None and scheduler_pid!=pid):
        raise RuntimeError('placement scheduler PID missing or differs')
    checks=[x for x in rows if x.get('event')=='osdi_placement_policy_module_verified' and x.get('pid')==pid]
    expected={name:(item['target'],item['effective_sha256']) for name,item in spec['modules'].items()}
    expected.update({name:(spec['helper_targets'][name],item['sha256']) for name,item in spec['helpers'].items()})
    actual=set()
    for check in checks:
        name=check.get('module')
        if name not in expected or (check.get('module_path'),check.get('sha256'))!=expected[name]:
            raise RuntimeError('placement actual import differs or conflicts for scheduler: '+str(name))
        actual.add(name)
    if actual!=set(expected):
        raise RuntimeError('placement scheduler import evidence incomplete')
    observers=[x for x in rows if x.get('event')=='osdi_placement_observer_installed' and x.get('pid')==pid]
    if len(observers)!=1 or observers[0].get('policy')!=spec['policy']:
        raise RuntimeError('placement scheduler observer installation missing or differs')
    return {'status':'PASS',**wanted,'scheduler_pid':pid,
            'common_admission_invariant':'immutable_restore_sources_v1',
            'module_count':len(actual),'verification_events':len(checks),'observer_installed':True}
