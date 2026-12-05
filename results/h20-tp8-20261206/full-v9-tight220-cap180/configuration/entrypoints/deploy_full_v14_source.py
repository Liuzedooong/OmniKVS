"""Deploy only a verified v12 clone plus the frozen Full-v9 accounting change."""
import base64
from hashlib import sha256
import json
from pathlib import Path

import ops

ROOT = Path(__file__).resolve().parent
TASK = ROOT / 'full-v9-tight220-cap180'


def main():
    manifest = json.loads((ROOT / 'SOURCE_V14_FULL_V9_MANIFEST.json').read_text())
    old = json.loads((ROOT / 'SOURCE_V12_FULL_V7_MANIFEST.json').read_text())
    source = Path(manifest['source_directory'])
    changed = manifest['source_changes']
    assert changed and manifest['parent_archive_sha256'] == old['archive_sha256']
    assert set(changed) == {n for n, h in manifest['files'].items() if old['files'].get(n) != h}
    for name, expected in manifest['files'].items():
        assert sha256((source / name).read_bytes()).hexdigest() == expected, name
    payload = dict(root=ops.ROOTS['224'], manifest=manifest,
        parent_receipt='SOURCE_H20_20261206_V12_FULL_V7.json',
        receipt='SOURCE_H20_20261206_V14_FULL_V9.json',
        target_name='repo-h20-20261206-v14-full-v9',
        changes={name: dict(data=base64.b64encode((source / name).read_bytes()).decode(), sha256=h)
                 for name, h in changed.items()})
    result = json.loads(ops.remote('224', '''
from pathlib import Path
import base64,hashlib,json,shutil,time
r=Path(PAYLOAD['root']);m=PAYLOAD['manifest']
base=json.loads((r/PAYLOAD['parent_receipt']).read_text())
assert base['manifest']['archive_sha256']==m['parent_archive_sha256']
for name,expected in base['manifest']['files'].items():
 assert hashlib.sha256((Path(base['source'])/name).read_bytes()).hexdigest()==expected,name
target=r/PAYLOAD['target_name'];receipt=r/PAYLOAD['receipt']
assert target.parent==r and target.name=='repo-h20-20261206-v14-full-v9'
released=json.loads(receipt.read_text()) if receipt.exists() else None
if released:
 assert released['source']==str(target) and released['manifest']['archive_sha256']==m['archive_sha256']
else:
 if not target.exists():shutil.copytree(Path(base['source']),target)
 for name,expected in m['files'].items():
  p=target/name
  prior=base['manifest']['files'].get(name)
  if prior is None:assert not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()==expected,name
  else:assert p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() in {expected,prior},name
 for name,item in PAYLOAD['changes'].items():
  raw=base64.b64decode(item['data']);assert hashlib.sha256(raw).hexdigest()==item['sha256']==m['files'][name]
  (target/name).parent.mkdir(parents=True,exist_ok=True)
  (target/name).write_bytes(raw)
for name,expected in m['files'].items():
 assert hashlib.sha256((target/name).read_bytes()).hexdigest()==expected,name
if not released:
 released=dict(source=str(target),manifest=m,files_verified=len(m['files']),epoch=time.time(),
  parent_source=base['source'],parent_source_unchanged=True,
  deployment='verified v12 clone plus content-verified Full-v9 changes; no GPU or environment changes')
 tmp=receipt.with_suffix('.json.incoming');tmp.write_text(json.dumps(released,indent=2)+'\\n');tmp.replace(receipt)
print(json.dumps(dict(source=str(target),receipt=str(receipt),files_verified=len(m['files']),
 archive_sha256=m['archive_sha256'],changed_files=list(PAYLOAD['changes']),
 parent_source_unchanged=True,GPU_started=False,epoch=time.time())))
''', payload, timeout=100))
    (TASK / 'SOURCE_V14_DEPLOYED_224.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
