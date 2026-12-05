"""Run the same common input/budget/runtime-file contract on224, CPU only."""
import base64
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT));import ops


def main():
    source=json.loads((HERE/'SOURCE_REFERENCE_224.json').read_text())['source']
    baseline='/home/shared/moccl/omnikvs-h20-20261202/repo-h20-20261205-v09-full-v4'
    files={}
    for name,p in {'check_tight_contract.py':HERE/'check_tight_contract.py',
                   'check_cpu_contract.py':HERE/'check_cpu_contract.py',
                   'check_deterministic_budget.py':HERE/'check_deterministic_budget.py',
                   'check_scheduler_v8.py':HERE/'check_scheduler_v8.py',
                   'full_v5_mechanism_report.py':HERE/'full_v5_mechanism_report.py',
                   'SOURCE_V13_FULL_V8_MANIFEST.json':ROOT/'SOURCE_V13_FULL_V8_MANIFEST.json',
                   'OBSERVABILITY_CONTRACT.json':HERE/'OBSERVABILITY_CONTRACT.json',
                   'UNCHANGED_FUNCTIONS.json':HERE/'UNCHANGED_FUNCTIONS.json',
                   'tight_capacity.py':HERE/'tight_capacity.py',
                   'baseline-runtime-mounts.json':ROOT/'inputs-v10-tight220-cap180-20261205/baseline-runtime-mounts.json'}.items():
        raw=p.read_bytes();files[name]=dict(data=base64.b64encode(raw).decode(),sha256=sha256(raw).hexdigest())
    payload=dict(source=source,baseline=baseline,files=files,root=ops.ROOTS['224'],
        python='/home/shared/moccl/task38/migration-2_9-to-224-20261125/snapshot/home/shared/moccl/envs/mep-ncclep030/bin/python')
    result=json.loads(ops.remote('224','''from pathlib import Path
import base64,hashlib,json,os,subprocess,time
r=Path(PAYLOAD['root']);d=r/'cpu-contracts/full-v8-tight220-cap180-v01';d.mkdir(parents=True,exist_ok=True)
for name,item in PAYLOAD['files'].items():
 raw=base64.b64decode(item['data']);assert hashlib.sha256(raw).hexdigest()==item['sha256']
 p=d/name
 if p.exists():assert p.read_bytes()==raw,str(p)
 else:p.write_bytes(raw)
env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='';env['PYTHONDONTWRITEBYTECODE']='1'
focused_out=d/'CPU_CONTRACT_224.json'
focused=subprocess.run([PAYLOAD['python'],'-B',str(d/'check_cpu_contract.py'),'--source',PAYLOAD['source'],'--output',str(focused_out)],cwd=d,env=env,capture_output=True,text=True,timeout=90)
assert focused.returncode==0,focused.stderr
focused_contract=json.loads(focused_out.read_text())
assert focused_contract['passed'] is True
out=d/'CPU_TIGHT_224.json'
p=subprocess.run([PAYLOAD['python'],'-B',str(d/'check_tight_contract.py'),'--source',PAYLOAD['source'],
 '--baseline-source',PAYLOAD['baseline'],'--inputs',str(r/'inputs/h20-20261205-tight220-cap180-v01'),'--baseline-mounts',str(d/'baseline-runtime-mounts.json'),
 '--output',str(out)],cwd=d,env=env,capture_output=True,text=True,timeout=180)
(d/'stdout.log').write_text(p.stdout);(d/'stderr.log').write_text(p.stderr)
contract=json.loads(out.read_text()) if out.exists() else None
print(json.dumps(dict(returncode=p.returncode,contract=contract,stdout=p.stdout[-2500:],stderr=p.stderr[-3000:],
 source=PAYLOAD['source'],focused_contract=focused_contract,focused_script_sha256=PAYLOAD['files']['check_cpu_contract.py']['sha256'],focused_helper_sha256=PAYLOAD['files']['check_deterministic_budget.py']['sha256'],scheduling_helper_sha256=PAYLOAD['files']['check_scheduler_v8.py']['sha256'],GPU_used=False,node='224',epoch=time.time())))
''',payload,timeout=220))
    result['passed']=result['focused_contract']['passed'] is True and result['returncode']==0 and (result['contract'] or {}).get('passed') is True
    (HERE/'CPU_TIGHT_224.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (HERE/'CPU_CONTRACT_224.json').write_text(json.dumps(dict(passed=result['focused_contract']['passed'],contract=result['focused_contract'],script_sha256=result['focused_script_sha256'],helper_script_sha256=result['focused_helper_sha256'],scheduling_helper_sha256=result['scheduling_helper_sha256'],source_archive_sha256=json.loads((ROOT/'SOURCE_V13_FULL_V8_MANIFEST.json').read_text())['archive_sha256'],node='224',GPU_used=False),ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(passed=result['passed'],returncode=result['returncode'],
        checks=(result['contract'] or {}).get('checks_total'),stdout=result['stdout'],stderr=result['stderr'])))
    assert result['passed']


if __name__=='__main__':main()
