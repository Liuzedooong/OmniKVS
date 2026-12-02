"""Fail-closed, run-owned QA reset and old-key canary support."""
import asyncio
import json
import os
import subprocess
from pathlib import Path
import time
from qa_core import snapshot_valid


async def wait_idle(out,mode,after_ns,deadline):
    from runtime import combined_drain
    last=None
    while time.monotonic()<deadline:
        last=combined_drain(out/'quiescence.jsonl',out/'rev19-scheduler.jsonl',mode,after_ns)
        if last.get('status')=='PASS':return last
        await asyncio.sleep(.25)
    raise TimeoutError('joint foreground/background drain not proven: '+repr(last))


def empty_owned_cache(path,ssd_root,run_id):
    root=Path(ssd_root).resolve();run=(root/run_id)
    if Path(run_id).name!=run_id or not run_id.startswith('osdi-'):raise ValueError('invalid owned run id')
    if run.is_symlink() or path.is_symlink():raise ValueError('symlinked SSD cache path')
    resolved=path.resolve(strict=True)
    if run.resolve(strict=True)!=root/run_id or resolved!=root/run_id/'cache':raise ValueError('cache not in run-owned namespace')
    files=[]
    def failed(exc):raise exc
    for parent,dirs,names in os.walk(resolved,followlinks=False,onerror=failed):
        for name in dirs:
            if (Path(parent)/name).is_symlink():raise ValueError('symlink in cache directory')
        for name in names:files.append(str((Path(parent)/name).relative_to(resolved)))
    return {'path':str(resolved),'file_count':len(files),'files_sample':files[:5]}


async def observer_event(trace,kind,start_ns,deadline):
    while time.monotonic()<deadline:
        if trace.is_file():
            rows=[]
            with trace.open() as f:
                for line in f:
                    try:r=json.loads(line)
                    except ValueError:continue
                    if r.get('event')==kind and type(r.get('wall_ns')) is int and r['wall_ns']>=start_ns:rows.append(r)
            if len(rows)>1:raise ValueError('duplicate reset observer event')
            if len(rows)==1:
                if not snapshot_valid(rows[0],kind):raise ValueError('reset observer state invalid: '+repr(rows[0]))
                return rows[0]
        await asyncio.sleep(.1)
    raise TimeoutError('missing reset observer event: '+kind)


def verify_owned_mount(out,ssd_root):
    root=Path(ssd_root).resolve();run_id=out.name;run=(root/run_id)
    if Path(run_id).name!=run_id or not run_id.startswith('osdi-') or run.is_symlink():raise ValueError('invalid owned run')
    cid=(out/'container-id').read_text().strip()
    if not cid or any(c not in '0123456789abcdef' for c in cid):raise ValueError('invalid container id')
    mounts=json.loads(subprocess.check_output(['docker','inspect','--format','{{json .Mounts}}',cid],text=True,timeout=5))
    matches=[m for m in mounts if m.get('Destination')=='/ssd']
    if len(matches)!=1 or Path(matches[0]['Source']).resolve()!=run.resolve(strict=True) or matches[0].get('RW') is not True:
        raise ValueError('container /ssd mount is not the owned run directory')
    script=(out/'server.sh').read_text()
    if 'export SGLANG_HICACHE_NIXL_BACKEND_PLUGIN=POSIX' not in script or 'export SGLANG_HICACHE_NIXL_BACKEND_STORAGE_DIR=/ssd/cache' not in script:
        raise ValueError('backend is not frozen owned POSIX cache')
    return {'container_id':cid,'mount_source':str(run.resolve()),'mount_destination':'/ssd','backend':'POSIX','storage_dir':'/ssd/cache'}


async def reset_once(short,url,out,mode,deadline,ssd_root,evidence_path):
    host,port=short.url_target(url);record={'started_wall_ns':time.time_ns()}
    limit=lambda: min(deadline,time.monotonic()+30)
    def persist():
        Path(evidence_path).write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    persist()
    try:
        record['mount']=verify_owned_mount(out,ssd_root)
        persist()
        cache=Path(ssd_root)/out.name/'cache'
        record['pre_clear_scan']=empty_owned_cache(cache,ssd_root,out.name)
        persist()
        record['pre_drain']=await wait_idle(out,mode,record['started_wall_ns'],limit())
        persist()
        stamp=time.time_ns();record['flush_http']={'status':None,'body':None,'start_ns':stamp,'received':False};persist()
        status,body=await asyncio.wait_for(short.exchange(host,port,'/flush_cache'),10)
        record['flush_http'].update(status=status,body=body.decode(errors='replace'),received=True,end_ns=time.time_ns())
        persist()
        if status!=200 or not body.startswith(b'Cache flushed.'):raise RuntimeError('flush failed')
        record['flush_observer']=await observer_event(out/'qa-reset-trace.jsonl','qa_flush_observed',stamp,limit())
        persist()
        record['post_flush_drain']=await wait_idle(out,mode,time.time_ns(),limit())
        persist()
        stamp=time.time_ns();record['clear_http']={'status':None,'body':None,'start_ns':stamp,'received':False};persist()
        status,body=await asyncio.wait_for(short.exchange(host,port,'/hicache/storage-backend/clear',{}),10)
        record['clear_http'].update(status=status,body=body.decode(errors='replace'),received=True,end_ns=time.time_ns())
        persist()
        if status!=200 or not body.startswith(b'Hierarchical cache storage backend cleared.'):
            raise RuntimeError('storage clear failed')
        # Scheduler wrapper historically ignored the backend return. The observer
        # verifies the actual clear_storage_backend bool and empty existence index.
        record['clear_observer']=await observer_event(out/'qa-reset-trace.jsonl','qa_storage_clear_observed',stamp,limit())
        persist()
        record['scan1']=empty_owned_cache(cache,ssd_root,out.name)
        persist()
        if record['scan1']['file_count']!=0:raise RuntimeError('clear left storage files')
        record['post_clear_drain']=await wait_idle(out,mode,time.time_ns(),limit())
        persist()
        record['scan2']=empty_owned_cache(cache,ssd_root,out.name)
        persist()
        if record['scan2']['file_count']!=0:raise RuntimeError('storage changed after clear')
        record['completed_wall_ns']=time.time_ns()
        record['status']='PASS';persist()
        return record
    except Exception as exc:
        record.update(status='FAIL',error=f'{type(exc).__name__}: {exc}')
        for key in ('flush_http','clear_http'):
            if key in record and not record[key]['received']:
                record[key].update(error=record['error'],end_ns=time.time_ns())
        persist()
        raise
