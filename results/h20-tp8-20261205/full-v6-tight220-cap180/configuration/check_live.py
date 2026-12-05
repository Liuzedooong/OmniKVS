"""Read-only single snapshot for the active gated arm."""
import argparse
import json
from pathlib import Path
import sys
import time
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent));import ops
p=argparse.ArgumentParser();p.add_argument('--arm',required=True);p.add_argument('--ready',type=Path);a=p.parse_args();folder=HERE/'arms'/a.arm
ready_path=a.ready or folder/'bound-v01/READY.json'
ready=json.loads(ready_path.read_text());plan=ready['plan']
source='''from pathlib import Path
import json
r=Path(PAYLOAD['root']);lane=r/'runs'/PAYLOAD['run']/PAYLOAD['lane']
def rd(p):return json.loads(p.read_text()) if p.exists() else None
out=dict(stage=rd(r/'stages'/PAYLOAD['stage']/'stage-status.json'),ready=(lane/'ready.json').exists(),failure=rd(lane/'failure.json'))
files=list((lane/'sse').glob('*.sse'));done=0
for f in files:
 with f.open('rb') as s:s.seek(max(0,f.stat().st_size-256));done+=b'data: [DONE]' in s.read()
out.update(SSE_started=len(files),SSE_finished=done)
f=lane/'server.log'
if f.exists():
 with f.open('rb') as s:s.seek(max(0,f.stat().st_size-2800));out['server_tail']=s.read().decode(errors='replace')
cmd=rd(lane/'command.json')
if cmd:out['capacity_env']={k:cmd['env'].get(k) for k in ['OSDI_SSD_CAP_GIB','OSDI_SSD_HIGH_GIB','OSDI_SSD_LOW_GIB','OSDI_PREFETCH_TIMING']}
print(json.dumps(out))'''
v=json.loads(ops.remote('224',source,dict(root=plan['root'],run=plan['run'],lane=ready['lane'],stage=plan['steps'][0]['label']),timeout=45));v['epoch']=time.time()
(ready_path.parent/'LIVE_STATUS.json').write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');print(json.dumps(v,ensure_ascii=False))
