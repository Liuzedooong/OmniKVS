"""Parameterized shared scheduler/eviction release; no codec-success gate."""
from __future__ import annotations
import json
import math
import os
from pathlib import Path
import time

PERIOD_NS=3_000_000_000
SCHED_MAX_NS=2_000_000_000
GPU_MAX_NS=6_000_000_000


def atomic_create(path,doc):
    tmp=path.with_name(path.name+'.tmp-'+str(os.getpid()));raw=(json.dumps(doc,sort_keys=True,allow_nan=False)+'\n').encode()
    fd=os.open(tmp,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    try:
        with os.fdopen(fd,'wb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
        os.link(tmp,path)
    finally:tmp.unlink(missing_ok=True)


class Reader:
    def __init__(self,path):self.path=Path(path);self.offset=0;self.inode=None;self.tail=b'';self.last=None;self.failed=None
    def poll(self):
        if not self.path.exists():return []
        stat=self.path.stat();identity=(stat.st_dev,stat.st_ino)
        if self.inode is not None and (identity!=self.inode or stat.st_size<self.offset):raise RuntimeError('live evidence file replaced or truncated: '+str(self.path))
        self.inode=identity
        with self.path.open('rb') as f:f.seek(self.offset);raw=f.read();self.offset=f.tell()
        raw=self.tail+raw;cut=raw.rfind(b'\n')
        if cut<0:self.tail=raw;return []
        self.tail=raw[cut+1:];return [json.loads(x) for x in raw[:cut+1].splitlines() if x.strip()]


def _parse_gpu(row,expected_uuid):
    if not isinstance(row,dict) or not isinstance(row.get('gpu'),str) or type(row.get('time_unix')) not in (int,float):return None
    pieces=[x.strip() for x in row['gpu'].split(',')]
    if len(pieces)<3 or pieces[1]!=expected_uuid:return None
    try:util=float(pieces[2]);wall_ns=int(row['time_unix']*1e9)
    except (ValueError,OverflowError):return None
    if not math.isfinite(util) or not 0<=util<=100:return None
    return {'wall_ns':wall_ns,'uuid':pieces[1],'utilization':util,'sample_identity':str(wall_ns)+':'+pieces[1]}


def _valid_snapshot(snap,now_ns,release_ns,min_pressure_rids=4,require_waiting=True,require_executing=True):
    if not isinstance(snap,dict) or snap.get('event')!='rev19_scheduler_snapshot' or type(snap.get('pid')) is not int:return False,'missing_scheduler'
    wall=snap.get('wall_ns');mono=snap.get('monotonic_ns')
    if type(wall) is not int or type(mono) is not int or not 0<=now_ns-wall<=SCHED_MAX_NS or wall<release_ns:return False,'stale_scheduler'
    waiting=snap.get('pressure_waiting_rids');executing=snap.get('pressure_executing_rids')
    if not isinstance(waiting,list) or not isinstance(executing,list) or any(not isinstance(x,str) or not x.startswith('rev18-pressure-') for x in waiting+executing):return False,'invalid_pressure_rids'
    if ((require_executing and snap.get('snapshot_kind')!='after_run') or (require_waiting and not waiting) or (require_executing and not executing) or len(set(waiting)|set(executing))<min_pressure_rids):return False,'insufficient_scheduler_pressure'
    batch_start=snap.get('batch_start_wall_ns');batch_end=snap.get('batch_end_wall_ns')
    if require_executing and (type(batch_start) is not int or type(batch_end) is not int or not batch_start<=batch_end<=wall or not 0<=now_ns-batch_end<=SCHED_MAX_NS):return False,'stale_or_invalid_submitted_batch'
    fg_wait=snap.get('foreground_waiting_rids');fg_exec=snap.get('foreground_executing_rids')
    if not isinstance(fg_wait,list) or not isinstance(fg_exec,list) or not set(waiting)<=set(fg_wait) or not set(executing)<=set(fg_exec):return False,'pressure_not_scheduler_foreground'
    if not isinstance(snap.get('targets'),dict):return False,'missing_targets'
    return True,None


def _root_absence(snap,registrations,seeds,page_caps):
    out={};snap_ns=snap.get('wall_ns')
    for root,v in snap.get('targets',{}).items():
        if root not in seeds or not isinstance(v,dict):continue
        rid=seeds[root];reg=registrations.get(rid)
        if not isinstance(reg,dict) or reg.get('root')!=root:continue
        pages=v.get('absent_evicted_page_ids');known=v.get('known_warm_pages');device=v.get('device_prefix_pages');idx=v.get('first_missing_page_index')
        proof=v.get('eviction_evidence') or {};recorded=reg.get('page_ids');times=reg.get('first_device_present_ns')
        if not (type(known) is int and known>0 and type(device) is int and 0<=device<known and idx==device
                and v.get('seed_rid')==rid and isinstance(recorded,list) and isinstance(times,list)
                and len(recorded)==known==len(times) and known<=page_caps[root]
                and isinstance(pages,list) and len(pages)==1 and pages[0]==recorded[idx]
                and isinstance(pages[0],str) and len(pages[0])==64 and all(c in '0123456789abcdef' for c in pages[0])):continue
        first=proof.get('first_device_present_ns');evicted=proof.get('wall_ns')
        if type(first) is not int or type(evicted) is not int or first!=times[idx] or not first<=evicted<=snap_ns:continue
        if proof.get('method') not in ('_evict_device_leaf','_demote') or proof.get('node') is None:continue
        out[root]=pages
    return out


class PressureGate:
    """Only the candidate arm calls poll; release requires two fresh checks."""
    def __init__(self,barrier,pair_dirs,run_ids,manifest_sha,pressure_release,target_window_s,criteria=None):
        self.criteria={'common_evicted_roots':8,'min_pressure_rids':4,'require_waiting':True,'require_executing':True,'min_gpu_util':90,'min_pressure_completed':0,**(criteria or {})}
        self.barrier=Path(barrier);self.run_ids=list(run_ids);self.manifest_sha=manifest_sha
        if not self.run_ids or len(set(self.run_ids))!=len(self.run_ids):raise ValueError('distinct arms required')
        self.dirs={r:Path(pair_dirs[r]) for r in self.run_ids} if isinstance(pair_dirs,dict) else dict(zip(self.run_ids,map(Path,pair_dirs)))
        if set(self.dirs)!=set(self.run_ids) or type(target_window_s) is not int or target_window_s<1:raise ValueError('invalid pair dirs/window')
        self.window=target_window_s;self.release=pressure_release
        if pressure_release.get('phase')!='pressure' or pressure_release.get('pair_members')!=self.run_ids or pressure_release.get('manifest_sha256')!=manifest_sha or type(pressure_release.get('wall_ns')) is not int:
            raise ValueError('invalid shared pressure release')
        self.uuid={r:json.loads((self.dirs[r]/'manifest.json').read_text())['gpu_uuid'] for r in self.run_ids}
        if len(set(self.uuid.values()))!=len(self.run_ids):raise ValueError('GPU UUID collision')
        self.readers={r:{'scheduler':Reader(self.dirs[r]/'rev19-scheduler.jsonl'),'gpu':Reader(self.dirs[r]/'runtime-metrics.jsonl'),'client':Reader(self.dirs[r]/'workload-events.jsonl')} for r in self.run_ids}
        self.latest={r:{'scheduler':None,'gpu':None} for r in self.run_ids}
        self.pressure_completed={r:set() for r in self.run_ids}
        self.registrations={r:{} for r in self.run_ids};self.seeds={};self.page_caps={}
        for run in self.run_ids:
            ready=json.loads((self.barrier/('warm-ready-'+run+'.json')).read_text())
            if ready.get('run_id')!=run or ready.get('phase')!='warm' or ready.get('manifest_sha256')!=manifest_sha:raise ValueError('invalid warm-ready proof')
            seeds={x['root']:x['server_rid'] for x in ready.get('completions',[]) if x.get('turn_index')==1}
            plan=json.loads((self.dirs[run]/'workload-plan.json').read_text());caps=plan.get('target_prefix_pages')
            if not seeds or not isinstance(caps,dict) or set(seeds)!=set(caps) or any(type(v) is not int or v<1 for v in caps.values()):raise ValueError('invalid warm seed/page map')
            self.seeds[run]=seeds;self.page_caps[run]=caps
        if any(self.seeds[self.run_ids[0]]!=self.seeds[r] or self.page_caps[self.run_ids[0]]!=self.page_caps[r] for r in self.run_ids):raise ValueError('warm seed/page maps differ across arms')
        self.prev=None;self.last_poll_mono=None
        self.check_path=self.barrier/'pressure-checks.jsonl';self.release_path=self.barrier/'release-target.json'
        if self.check_path.exists() or self.release_path.exists():raise FileExistsError('stale pressure gate outputs')

    def poll(self):
        mono=time.monotonic_ns()
        if self.last_poll_mono is not None and mono-self.last_poll_mono<PERIOD_NS:return None
        self.last_poll_mono=mono;now=time.time_ns();arms={};reasons=[];rootsets=[]
        for run in self.run_ids:
            for row in self.readers[run]['scheduler'].poll():
                if row.get('event')=='rev19_observation_error':raise RuntimeError('scheduler observation error: '+repr(row))
                if row.get('event')=='rev19_warm_registered':
                    rid=row.get('seed_rid')
                    if rid in self.registrations[run]:raise RuntimeError('duplicate warm page registration')
                    self.registrations[run][rid]=row
                if row.get('event')=='rev19_scheduler_snapshot':self.latest[run]['scheduler']=row
            for row in self.readers[run]['gpu'].poll():
                parsed=_parse_gpu(row,self.uuid[run])
                if parsed:self.latest[run]['gpu']=parsed
            for row in self.readers[run]['client'].poll():
                if row.get('event')=='request_terminal' and row.get('group')=='pressure' and row.get('source_kind')=='weka_main' and row.get('turn_index')==0 and row.get('status')=='success':
                    self.pressure_completed[run].add(row['source_trace_id'])
            if len(self.pressure_completed[run])<self.criteria['min_pressure_completed']:
                reasons.append(run+':insufficient_completed_pressure_roots')
            snap=self.latest[run]['scheduler'];gpu=self.latest[run]['gpu']
            valid,reason=_valid_snapshot(snap,now,self.release['wall_ns'],self.criteria['min_pressure_rids'],self.criteria['require_waiting'],self.criteria['require_executing'])
            if not valid:reasons.append(run+':'+reason)
            if not isinstance(gpu,dict) or not 0<=now-gpu.get('wall_ns',0)<=GPU_MAX_NS or gpu.get('wall_ns',0)<self.release['wall_ns'] or gpu.get('utilization',-1)<self.criteria['min_gpu_util']:
                reasons.append(run+':gpu_missing_stale_or_below_90')
            absence=_root_absence(snap,self.registrations[run],self.seeds[run],self.page_caps[run]) if isinstance(snap,dict) else {};rootsets.append(set(absence))
            arms[run]={'scheduler':snap,'gpu':gpu,'absent_targets':absence,'completed_pressure_roots':sorted(self.pressure_completed[run])}
        common=set.intersection(*rootsets) if rootsets else set()
        if len(common)<self.criteria['common_evicted_roots']:reasons.append('insufficient_common_absent_roots')
        check={'event':'rev19_pressure_check','wall_ns':now,'monotonic_ns':mono,'valid':not reasons,
               'reasons':reasons,'arms':arms,'common_target_roots':sorted(common)}
        if check['valid'] and self.prev:
            for run in self.run_ids:
                old=self.prev['arms'][run];cur=arms[run]
                if old['scheduler']['monotonic_ns']==cur['scheduler']['monotonic_ns'] or old['gpu']['sample_identity']==cur['gpu']['sample_identity']:
                    reasons.append(run+':reused_scheduler_or_gpu_sample')
            if len(set(self.prev['common_target_roots'])&common)<self.criteria['common_evicted_roots']:reasons.append('insufficient_stable_common_roots')
            check['valid']=not reasons
        with self.check_path.open('a') as f:f.write(json.dumps(check,allow_nan=False,separators=(',',':'))+'\n');f.flush()
        if not check['valid']:self.prev=None;return None
        if self.prev is None:self.prev=check;return None
        stable=sorted(set(self.prev['common_target_roots'])&common)
        wall=time.time_ns();m=time.monotonic_ns()
        # Never invent a later timestamp if a clock stalls or changes.
        if wall<=check['wall_ns'] or m<=check['monotonic_ns']:
            self.prev=None;return None
        pressure_deadline=self.release.get('deadline_monotonic_ns')
        if type(pressure_deadline) is not int or m>=pressure_deadline:
            self.prev=None;return None
        result={'phase':'target','prerequisite_phase':'pressure','pair_members':self.run_ids,'manifest_sha256':self.manifest_sha,
                'wall_ns':wall,'monotonic_ns':m,'deadline_ns':wall+self.window*1_000_000_000,
                'deadline_monotonic_ns':m+self.window*1_000_000_000,'gate_checks':[self.prev,check],
                'stable_common_target_roots':stable}
        atomic_create(self.release_path,result);return result
