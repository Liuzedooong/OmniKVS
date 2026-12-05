"""Owner-invoked CPU metadata deployment; reuse the exact existing 224 wire."""
from pathlib import Path
import json
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT));import ops


def main():
    folder=ROOT/'inputs-v10-tight220-cap180-20261205'
    freeze=json.loads((folder/'FREEZE_RECEIPT.json').read_text())
    payload=dict(root=ops.ROOTS['224'],wire_sha256=freeze['wire_sha256'],wire_bytes=freeze['wire_bytes'],
        metadata={n:(folder/n).read_text() for n in ['profile.json','capacity.json','FREEZE_RECEIPT.json']})
    result=json.loads(ops.remote('224','''from pathlib import Path
from hashlib import sha256
import json
r=Path(PAYLOAD['root']);old=r/'inputs/h20-20261205-tight220-v01/tight220-scale015-delay015-cap15.json'
assert old.stat().st_size==PAYLOAD['wire_bytes'] and sha256(old.read_bytes()).hexdigest()==PAYLOAD['wire_sha256']
d=r/'inputs/h20-20261205-tight220-cap180-v01';d.mkdir(parents=True,exist_ok=True)
target=d/old.name
if target.exists() or target.is_symlink():assert target.resolve()==old.resolve(),str(target)
else:target.symlink_to(old)
for name,text in PAYLOAD['metadata'].items():
 p=d/name;raw=text.encode()
 if p.exists():assert p.read_bytes()==raw,str(p)
 else:
  tmp=p.with_suffix(p.suffix+'.incoming');assert not tmp.exists()
  tmp.write_bytes(raw);tmp.replace(p)
print(json.dumps(dict(destination=str(d),wire_reference=str(target),original_wire=str(old),wire_bytes=old.stat().st_size,
 wire_sha256=sha256(target.read_bytes()).hexdigest(),wire_copied=False,original_wire_unchanged=True,
 profile=json.loads(PAYLOAD['metadata']['profile.json']),capacity=json.loads(PAYLOAD['metadata']['capacity.json']))))
''',payload,timeout=90))
    result['epoch']=time.time()
    (HERE/'INPUTS_DEPLOYED_224.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
