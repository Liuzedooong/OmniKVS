"""One requested read-only machine snapshot; no environment/credential capture."""
from pathlib import Path
import datetime
import hashlib
import json
import re
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import ops

REMOTE = r'''
import ast,datetime,importlib.metadata,json,os,platform,subprocess,sys,time
from pathlib import Path
root=Path(PAYLOAD['root'])
start=time.time()
def moment():
 t=datetime.datetime.now(datetime.timezone.utc)
 return {'utc':t.isoformat(),'beijing':t.astimezone(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),'epoch':t.timestamp()}
def command(argv):
 before=moment();t=time.monotonic()
 try:
  p=subprocess.run(argv,capture_output=True,text=True,timeout=20)
  return {'argv':argv,'started':before,'duration_s':time.monotonic()-t,'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
 except Exception as e:
  return {'argv':argv,'started':before,'duration_s':time.monotonic()-t,'error':repr(e)}
commands=[['hostname'],['uname','-a'],['nvidia-smi'],
 ['nvidia-smi','--query-gpu=index,uuid,name,driver_version,pci.bus_id,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory,pstate,power.draw','--format=csv'],
 ['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv'],
 ['nvidia-smi','topo','-m'],['lscpu','--json'],['free','-b'],
 ['lsblk','--json','-o','NAME,TYPE,SIZE,FSTYPE,MOUNTPOINTS,MODEL'],
 ['findmnt','--json','-T',str(root),'-o','SOURCE,TARGET,FSTYPE,MAJ:MIN'],
 ['findmnt','--json','-T',str(root/'ssd'),'-o','SOURCE,TARGET,FSTYPE,MAJ:MIN'],
 ['df','-B1','--output=source,fstype,size,used,avail,pcent,target',str(root),str(root/'ssd')]]
result={'snapshot_started':moment(),'scope':'Current shell/pod only. Read-only commands; no GPU computation, environment dump, token, kubeconfig or full /proc/environ.','commands':[command(c) for c in commands]}
result['current_shell']={'python_executable':sys.executable,'python_version':sys.version,'platform':platform.platform(),'cpu_affinity':sorted(os.sched_getaffinity(0)),'versions':{}}
for name in ['torch','sglang','triton','flashinfer-python']:
 try: result['current_shell']['versions'][name]=importlib.metadata.version(name)
 except importlib.metadata.PackageNotFoundError:result['current_shell']['versions'][name]=None
try:
 version_file=Path(importlib.metadata.distribution('torch').locate_file('torch/version.py'))
 constants={}
 for node in ast.parse(version_file.read_text()).body:
  if isinstance(node,ast.Assign) and isinstance(node.value,ast.Constant):
   for target in node.targets:
    if isinstance(target,ast.Name) and target.id in ['__version__','cuda','hip']:constants[target.id]=node.value.value
 result['current_shell']['torch_version_file_constants']=constants
except Exception as e:result['current_shell']['torch_version_file_constants_error']=repr(e)
safe_paths=['/proc/self/cgroup','/sys/fs/cgroup/memory.max','/sys/fs/cgroup/memory.current','/sys/fs/cgroup/cpu.max','/sys/fs/cgroup/cpuset.cpus.effective','/sys/fs/cgroup/memory/memory.limit_in_bytes']
result['current_shell']['cgroup_files']={p:Path(p).read_text() for p in safe_paths if Path(p).is_file()}
# Keep only executable/script basenames and namespace PID mapping; never argv values.
processes=[]
for entry in Path('/proc').iterdir():
 if not entry.name.isdigit():continue
 try:
  status={line.split(':',1)[0]:line.split(':',1)[1].strip() for line in (entry/'status').read_text().splitlines() if ':' in line}
  args=(entry/'cmdline').read_bytes().split(b'\0');args=[a.decode(errors='replace') for a in args if a]
  scripts=[Path(a).name for a in args if a.endswith('.py') and len(a)<512]
  own=any(str(root) in a for a in args)
  record={'pid':int(entry.name),'name':status.get('Name'),'ppid':status.get('PPid'),'state':status.get('State'),'namespace_pids':status.get('NSpid'),'executable_basename':Path(args[0]).name if args else None,'script_basenames':scripts,'contains_project_root':own}
  processes.append(record)
 except (OSError,PermissionError):pass
result['current_safe_process_inventory']=processes
result['snapshot_ended']=moment()
print(json.dumps(result))
'''


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def main():
    node = sys.argv[1]
    assert node in ['224', '230']
    if node == '230':
        selected = json.loads((ROOT / 'agent230/restarted-pod-20261203/discovered-pods.json').read_text())[0]
        ops.transport.DEST = selected['metadata']['name']
        ops.transport.DEST_NS = selected['metadata']['namespace']
    pod = ops.transport.SOURCE if node == '224' else ops.transport.DEST
    namespace = ops.transport.NS if node == '224' else ops.transport.DEST_NS
    result = {'requested_node': node, 'collected_utc': now(), 'pod_query_identity': {'pod': pod, 'namespace': namespace}, 'read_only': True}
    before = now()
    try:
        raw = json.loads(ops.transport.kube(['get', 'pod', pod, '-o', 'json'], namespace=namespace))
        meta, spec, status = raw['metadata'], raw['spec'], raw.get('status', {})
        safe_labels = {k: v for k, v in meta.get('labels', {}).items()
            if re.search('gpu|owner|user|task|job|queue|node|sku|lease|expir', k, re.I) and len(str(v)) < 512}
        safe_annotations = {k: v for k, v in meta.get('annotations', {}).items()
            if re.search(r'(?:^|[/._-])(expiry|expiration|expireTime|owner|leaseExpiresAt|task-id)$', k, re.I) and len(str(v)) < 512}
        result['pod'] = {'name': meta['name'], 'namespace': meta['namespace'], 'uid': meta['uid'],
            'created': meta.get('creationTimestamp'), 'safe_selected_labels': safe_labels,
            'safe_selected_annotations': safe_annotations, 'ownerReferences': meta.get('ownerReferences', []),
            'nodeName': spec.get('nodeName'), 'schedulerName': spec.get('schedulerName'),
            'nodeSelector': spec.get('nodeSelector'), 'runtimeClassName': spec.get('runtimeClassName'),
            'containers': [{'name': c['name'], 'image': c.get('image'), 'resources': c.get('resources', {})} for c in spec['containers']],
            'status': {'phase': status.get('phase'), 'hostIP': status.get('hostIP'), 'podIP': status.get('podIP'),
                'containerStatuses': [{k: c.get(k) for k in ['name', 'image', 'imageID', 'containerID', 'ready', 'restartCount', 'state']} for c in status.get('containerStatuses', [])]}}
        result['pod_query'] = {'started_utc': before, 'ended_utc': now(), 'argv': ['kubectl', 'get', 'pod', pod, '-o', 'json'],
            'output_scope': 'Whitelisted identity/resources/status only; env, secrets and full annotations were not retained.'}
        try:
            nr = json.loads(ops.transport.kube(['get', 'node', spec['nodeName'], '-o', 'json'], namespace=namespace))
            result['node'] = {'name': nr['metadata']['name'], 'uid': nr['metadata']['uid'],
                'capacity': nr.get('status', {}).get('capacity'), 'allocatable': nr.get('status', {}).get('allocatable'),
                'nodeInfo': nr.get('status', {}).get('nodeInfo')}
        except Exception as e:result['node_query_error'] = repr(e)
    except Exception as e:result['pod_query_error'] = repr(e)
    try:
        result['remote_snapshot'] = json.loads(ops.remote(REMOTE, {'root': ops.ROOTS[node]}, timeout=240, node=node))
    except Exception as e:result['remote_snapshot_error'] = repr(e)
    result['collection_ended_utc'] = now()
    p = HERE / ('node' + node + '-current-safe.json')
    p.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    print(json.dumps({'node': node, 'path': str(p), 'sha256': digest, 'remote_obtained': 'remote_snapshot' in result,
        'pod_obtained': 'pod' in result, 'node_obtained': 'node' in result}))


if __name__ == '__main__':
    main()
