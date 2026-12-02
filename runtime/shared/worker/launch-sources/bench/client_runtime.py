"""Parameterized AgentX gate, all-request HTTP credits and exact-response evidence."""
from __future__ import annotations
import asyncio
import hashlib
import inspect
import json
import os
from pathlib import Path
import time

from aiperf.credit.issuer import CreditIssuer
from aiperf.credit.callback_handler import CreditCallbackHandler
from aiperf.credit.dispatch import ChildDispatchResult
from aiperf.endpoints.openai_chat import ChatEndpoint
from aiperf.timing.strategies import cache_bust
from aiperf.timing.strategies.agentic_replay import AgenticReplayStrategy
from aiperf.timing.branch_orchestrator import BranchOrchestrator
from aiperf.timing.phase.runner import PhaseRunner
from aiperf.credit.structs import TurnToSend
from aiperf.workers.worker import Worker

from client_gate import SharedLedger, permitted
from session_release import release_due
CONTROL=Path(os.environ['OSDI_CONTROL'])
MANIFEST=Path(os.environ['OSDI_MANIFEST'])
TRACE=Path(os.environ['OSDI_EVENTS'])
LEDGER=SharedLedger(TRACE.parent/'http-credits.json')
if not all(x.is_absolute() for x in (CONTROL,MANIFEST,TRACE)):raise RuntimeError('absolute Rev18 paths required')
doc=json.loads(MANIFEST.read_text());rows=doc['roots'];ROOTS={r['id']:r for r in rows}
if not ROOTS or len(ROOTS)!=len(rows) or any(r['group'] not in ('target','pressure') for r in rows):
    raise RuntimeError('invalid source root manifest')
OPTIONS=doc['client_options']


def emit(event,**data):
    row={'event':event,'wall_ns':time.time_ns(),'monotonic_ns':time.monotonic_ns(),'pid':os.getpid(),**data}
    line=(json.dumps(row,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()
    fd=os.open(TRACE,os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o644)
    try:
        if os.write(fd,line)!=len(line):raise IOError('short Rev18 event write')
    finally:os.close(fd)


# A controlled finite-source run consumes each initial root exactly once.
# AgentX normally recycles a drained lane from its wrapping sampler. Its native
# recycled-lane path treats None as source exhaustion before creating a session.
if OPTIONS.get('source_once') is True:
    original_permitted=permitted
    def finite_source_permitted(phase,group,main,turn,*args,**kwargs):
        limit=OPTIONS.get('max_target_turns')
        if phase=='measure' and group=='target' and main and type(limit) is int and turn>=limit:
            return False
        return original_permitted(phase,group,main,turn,*args,**kwargs)
    # Both direct continuations and child-return joins use this same predicate.
    # Outside-cohort main work parks until the fixed cutoff and is then censored.
    permitted=finite_source_permitted
    from aiperf.timing.trajectory_source import TrajectorySource
    if tuple(inspect.signature(TrajectorySource.next_recycle_conversation_id).parameters)!=('self',):
        raise RuntimeError('unsupported finite-source recycle API')
    old_setup_phase=AgenticReplayStrategy.setup_phase
    async def setup_source_once(self):
        source=self.conversation_source
        ids=[item.conversation_id for item in source.trajectories]
        if not isinstance(source,TrajectorySource) or len(ids)!=len(ROOTS) or set(ids)!=set(ROOTS):
            raise RuntimeError('finite source requires every declared root in exactly one initial trajectory')
        emit('source_once_initial_roots_verified',root_count=len(ids),root_ids=sorted(ids))
        return await old_setup_phase(self)
    def exhausted_source(self):
        emit('source_once_exhausted',reason='all_declared_roots_owned_by_initial_trajectories')
        return None
    AgenticReplayStrategy.setup_phase=setup_source_once
    TrajectorySource.next_recycle_conversation_id=exhausted_source


def source_identity(info):
    root=getattr(info,'source_trace_id',None);kind=getattr(info,'source_kind',None)
    outer=getattr(info,'source_outer_idx',None);inner=getattr(info,'source_inner_idx',None)
    conv=getattr(info,'conversation_id',None);turn=getattr(info,'turn_index',None)
    if root not in ROOTS or not isinstance(kind,str) or type(outer) is not int or not isinstance(conv,str) or conv.split('::',1)[0]!=root or type(turn) is not int:
        raise RuntimeError('missing or foreign source identity')
    return {'source_trace_id':root,'source_kind':kind,'source_outer_idx':outer,'source_inner_idx':inner,
            'conversation_id':conv,'turn_index':turn}


def stable_rid(identity):
    raw=json.dumps(identity,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
    return 'rev18-'+ROOTS[identity['source_trace_id']]['group']+'-'+hashlib.sha256(raw).hexdigest()[:32]


original_marker=cache_bust.build_cache_bust_marker
if tuple(inspect.signature(original_marker).parameters)!=('benchmark_id','recycle_pass','trajectory_index','trace_id','target'):
    raise RuntimeError('unsupported marker API')
def marker(benchmark_id,recycle_pass,trajectory_index,trace_id,*,target):
    root=cache_bust.base_trace_id(trace_id)
    if root not in ROOTS:raise ValueError('unknown source for stable marker')
    return original_marker('rev16-weka64-v1',0,0,root,target=target)
cache_bust.build_cache_bust_marker=marker

original_format=ChatEndpoint.format_payload
def format_payload(self,request_info):
    identity=source_identity(request_info);payload=original_format(self,request_info)
    if not isinstance(payload,dict) or 'rid' in payload:raise RuntimeError('unexpected formatted chat payload')
    payload['rid']=stable_rid(identity)
    return payload
ChatEndpoint.format_payload=format_payload


def get_control():
    d=json.loads(CONTROL.read_text())
    if d.get('phase') not in ('warm','pressure','target','measure','finish_children','stop') or type(d.get('epoch')) is not int:
        raise RuntimeError('invalid Rev18 control')
    return d


def group_of(turn):
    conv=turn.conversation_id;root=conv.split('::',1)[0]
    if root not in ROOTS:raise RuntimeError('foreign root')
    return root,ROOTS[root]['group'],conv==root and turn.agent_depth==0


async def wait_permit(self,turn,kind):
    root,group,main=group_of(turn);waiting=False
    fresh,ready=LEDGER.ready(turn.conversation_id,turn.turn_index)
    if fresh:
        emit('request_ready',root=root,group=group,conversation_id=turn.conversation_id,
             turn_index=turn.turn_index,main=main,ready_wall_ns=ready['wall_ns'],
             ready_monotonic_ns=ready['monotonic_ns'])
    while True:
        ctl=get_control();phase=ctl['phase'];ti=turn.turn_index
        allow=permitted(phase,group,main,ti,OPTIONS.get('warm_turns',2),OPTIONS.get('max_target_turns',3),OPTIONS.get('pressure_max_main_turns'))
        due=release_due(OPTIONS,ctl,root,group,main,ti) if allow else None
        if due is not None and time.monotonic_ns()<due['scheduled_due_monotonic_ns']:
            allow=False
        if allow:
            fresh,eligibility=LEDGER.eligible(turn.conversation_id,turn.turn_index,due=due)
            if fresh:emit('request_eligible',root=root,group=group,conversation_id=turn.conversation_id,turn_index=ti,main=main,
                          ready_wall_ns=ready['wall_ns'],eligible_ready_wall_ns=eligibility['eligible_wall_ns'],phase=phase,phase_label=ctl.get('phase_label',phase),
                          **{k:eligibility[k] for k in ('scheduled_due_wall_ns','scheduled_due_monotonic_ns','eligible_monotonic_ns','eligibility_observed_wall_ns','eligibility_observed_monotonic_ns') if k in eligibility})
            if waiting:emit('gate_release',root=root,group=group,kind=kind,turn_index=ti,epoch=ctl['epoch'])
            return True
        if not waiting:
            emit('gate_park',root=root,group=group,kind=kind,conversation_id=turn.conversation_id,
                 turn_index=ti,epoch=ctl['epoch']);waiting=True
        checker=getattr(self,'_stop_checker',None)
        if phase=='finish_children' and main:
            emit('main_outside_fixed_cohort',root=root,group=group,conversation_id=turn.conversation_id,
                 turn_index=ti,ready_wall_ns=ready['wall_ns'],reason='fixed_target_cohort_reached_terminal_states')
            return False
        if phase=='stop':
            emit('request_censored_before_issue',root=root,group=group,conversation_id=turn.conversation_id,
                 turn_index=ti,ready_wall_ns=ready['wall_ns'],reason='predeclared_measurement_cutoff')
            return False
        if checker is not None:
            allowed=checker.can_send_child_turn() if turn.agent_depth else (checker.can_start_new_session() if (ti==0 or turn.is_session_start) else checker.can_send_any_turn())
            if not allowed:
                emit('request_censored_before_issue',root=root,group=group,conversation_id=turn.conversation_id,
                     turn_index=ti,ready_wall_ns=ready['wall_ns'],reason='native_client_deadline')
                return False
        await asyncio.sleep(.1)


# The return-router awaits callbacks serially. A zero-delay root continuation
# must be scheduled, not awaited in that callback, or a parked target turn2
# can prevent other warm completions from being processed. Preserve the
# strategy's native delay path and its normal task-group cancellation.
old_next_turn=AgenticReplayStrategy._dispatch_next_turn
async def next_turn(self,credit):
    if credit.agent_depth==0:
        meta=self.conversation_source.get_next_turn_metadata(credit)
        if meta.delay_ms is None or meta.delay_ms<=0:
            turn=TurnToSend.from_previous_credit(credit,meta)
            self.scheduler.schedule_later(0.0,self.credit_issuer.issue_credit(turn),group_id=credit.effective_root_correlation_id)
            return
    return await old_next_turn(self,credit)
AgenticReplayStrategy._dispatch_next_turn=next_turn

# A child return may release a main-lane join directly inside the serial
# return callback. Park that continuation in the native tracked scheduler,
# not inside the callback, so unrelated warm completions can still drain.
old_release_join=BranchOrchestrator._release_blocked_join
async def release_join(self,pending):
    conversation=pending.parent_conversation_id
    root=conversation.split('::',1)[0]
    if root not in ROOTS:raise RuntimeError('foreign parent join root')
    group=ROOTS[root]['group']
    main=conversation==root and pending.parent_agent_depth==0
    ctl=get_control()
    allowed=permitted(ctl['phase'],group,main,pending.gated_turn_index,
                      OPTIONS.get('warm_turns',2),OPTIONS.get('max_target_turns',3),OPTIONS.get('pressure_max_main_turns'))
    due=release_due(OPTIONS,ctl,root,group,main,pending.gated_turn_index) if allowed else None
    if due is not None and time.monotonic_ns()<due['scheduled_due_monotonic_ns']:
        allowed=False
    if ctl['phase']!='stop' and not allowed:
        scheduler=getattr(self,'_scheduler',None)
        if scheduler is None:raise RuntimeError('experimental join parking requires the native tracked scheduler')
        emit('join_phase_park',root=root,group=group,conversation_id=conversation,
             turn_index=pending.gated_turn_index,phase=ctl['phase'])
        scheduler.schedule_later(0.0,old_release_join(self,pending),
            group_id=pending.parent_root_correlation_id or pending.parent_x_correlation_id)
        return
    return await old_release_join(self,pending)
BranchOrchestrator._release_blocked_join=release_join


# Native return handling decrements the in-flight counter before awaiting
# child spawn/join callbacks. Track that interval so zero credits cannot
# prematurely close a tree whose final return is still creating descendants.
old_credit_return=CreditCallbackHandler.on_credit_return
async def credit_return(self,*args,**kwargs):
    self._osdi_active_return_callbacks=getattr(self,'_osdi_active_return_callbacks',0)+1
    try:
        return await old_credit_return(self,*args,**kwargs)
    finally:
        self._osdi_active_return_callbacks-=1
CreditCallbackHandler.on_credit_return=credit_return


def finite_drain_state(runner):
    """Native accounting, rather than an idle HTTP sample, proves tree drain."""
    orchestrator=runner._branch_orchestrator
    pending=runner._credit_issuer.replay_gate.pending_turns_by_root()
    pending_children=sum(getattr(turn,'agent_depth',0)>0 for turns in pending.values() for turn in turns)
    delayed=getattr(orchestrator,'_delayed_dispatch_tasks',()) if orchestrator is not None else ()
    return {'in_flight_credits':runner._progress.in_flight,
            'active_return_callbacks':getattr(runner._callback_handler,'_osdi_active_return_callbacks',0),
            'pending_branch_work':bool(orchestrator and orchestrator.has_pending_branch_work()),
            'pending_child_replay_turns':pending_children,
            'delayed_child_tasks':sum(not task.done() for task in delayed),
            'native_was_cancelled':runner._was_cancelled}


def finite_drain_ready(state):
    return (state['in_flight_credits']==0 and state['active_return_callbacks']==0 and state['pending_branch_work'] is False
            and state['pending_child_replay_turns']==0 and state['delayed_child_tasks']==0
            and state['native_was_cancelled'] is False)


async def finish_fixed_cohort_when_drained(runner):
    stable=0
    try:
        while True:
            ctl=get_control()
            if ctl['phase']=='stop':return
            if ctl['phase']!='finish_children':
                stable=0
            else:
                state=finite_drain_state(runner)
                stable=stable+1 if finite_drain_ready(state) else 0
                if stable>=2:
                    # These are the native finite-count completion APIs. No
                    # lifecycle cancellation, fake return or fake session end.
                    emit('finite_cohort_native_drain_ready',**state,stable_samples=stable)
                    runner._credit_issuer.stop_issuing()
                    runner._credit_issuer.signal_sending_complete()
                    emit('finite_cohort_native_finish_signalled',**state)
                    return
            await asyncio.sleep(.1)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        emit('observer_error',where='finite_cohort_native_finish',error=repr(exc))
        raise


old_wait_sending=PhaseRunner._wait_for_sending_complete
async def wait_sending(self,strategy):
    if OPTIONS.get('stop_after_fixed_targets') is not True:
        return await old_wait_sending(self,strategy)
    watcher=asyncio.create_task(finish_fixed_cohort_when_drained(self))
    try:
        return await old_wait_sending(self,strategy)
    finally:
        watcher.cancel()
        await asyncio.gather(watcher,return_exceptions=True)
PhaseRunner._wait_for_sending_complete=wait_sending

# Gate only after the native replay dependency frontier is ready. Public
# issue_credit/dispatch_child_turn must retain native deferred-child semantics.
old_issue=CreditIssuer._issue_credit_ready;old_try=CreditIssuer.try_issue_credit;old_child=CreditIssuer._dispatch_child_turn_ready
async def issue(self,turn):
    if not await wait_permit(self,turn,'issue'):return False
    result=await old_issue(self,turn);root,group,main=group_of(turn)
    emit('credit_returned_from_issuer',root=root,group=group,main=main,turn_index=turn.turn_index,ret=str(result))
    return result
async def try_issue(self,turn):
    if not await wait_permit(self,turn,'try'):return False
    return await old_try(self,turn)
async def child(self,turn):
    if not await wait_permit(self,turn,'child'):return ChildDispatchResult.REJECTED
    return await old_child(self,turn)
CreditIssuer._issue_credit_ready=issue;CreditIssuer.try_issue_credit=try_issue;CreditIssuer._dispatch_child_turn_ready=child


def response_summary(record):
    ids=set();uses=[];tiers=[];finishes=[];done=False;content_times=[]
    for response in getattr(record,'responses',[]):
        for packet in getattr(response,'packets',[]):
            if getattr(packet,'name',None)!='data':continue
            data=getattr(packet,'value',None)
            if data=='[DONE]':done=True;continue
            try:value=json.loads(data)
            except (ValueError,TypeError):raise ValueError('malformed SSE JSON')
            if not isinstance(value,dict):raise ValueError('non-object SSE')
            if value.get('id'):ids.add(value['id'])
            if isinstance(value.get('usage'),dict):uses.append(value['usage'])
            extension=value.get('sglext') or {}
            if isinstance(extension.get('cached_tokens_details'),dict):tiers.append(extension['cached_tokens_details'])
            for choice in value.get('choices',[]):
                if choice.get('finish_reason'):finishes.append(choice['finish_reason'])
                delta=choice.get('delta') or {}
                if delta.get('content') or delta.get('reasoning_content'):content_times.append(response.perf_ns)
    return {'sse_done':done,'server_rid':next(iter(ids)) if len(ids)==1 else None,
            'usage':uses[-1] if uses else None,'cached_tokens_details':tiers[-1] if tiers else None,'finish_reasons':finishes,
            'first_content_perf_ns':min(content_times) if content_times else None,
            'last_content_perf_ns':max(content_times) if content_times else None,
            'content_chunks':len(content_times)}


old_execute=Worker._execute_request
async def execute(self,credit_context,request_info,first_token_callback):
    identity=source_identity(request_info);group=ROOTS[identity['source_trace_id']]['group']
    rid=stable_rid(identity);credit=credit_context.credit
    _,ready=LEDGER.ready(identity['conversation_id'],identity['turn_index'])
    acquired=False
    try:
        while not acquired:
            ctl=get_control()
            if ctl['phase']=='stop':
                emit('request_censored_before_dispatch',**identity,group=group,expected_rid=rid,
                     ready_wall_ns=ready['wall_ns'],reason='predeclared_measurement_cutoff')
                raise asyncio.CancelledError('measurement cutoff before HTTP admission')
            acquired,occupancy=LEDGER.acquire(rid,ctl['inflight_cap'])
            if not acquired:await asyncio.sleep(.05)
        dispatch_ns=time.time_ns()
        emit('request_dispatch',**identity,group=group,expected_rid=rid,credit_id=credit.id,
             ready_wall_ns=ready['wall_ns'],client_wait_ns=dispatch_ns-ready['wall_ns'],
             eligible_ready_wall_ns=ready.get('eligible_wall_ns'),phase_gate_wait_ns=ready.get('eligible_wall_ns',ready['wall_ns'])-ready['wall_ns'],
             admission_cap=ctl['inflight_cap'],admission_occupancy=occupancy,phase=ctl['phase'],phase_label=ctl.get('phase_label',ctl['phase']),
             cache_bust_marker=getattr(credit,'cache_bust_marker',None))
        record=await old_execute(self,credit_context,request_info,first_token_callback)
    except BaseException as exc:
        emit('request_exception',**identity,group=group,expected_rid=rid,credit_id=credit.id,error=repr(exc));raise
    finally:
        if acquired:LEDGER.release(rid)
    try:
        wire=getattr(request_info,'payload_bytes',None)
        if not isinstance(wire,bytes):raise ValueError('wire payload bytes not available')
        payload=json.loads(wire);canonical=json.dumps(payload,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
        if payload.get('rid')!=rid:raise ValueError('wire rid mismatch')
        info=response_summary(record);count=(info['usage'] or {}).get('completion_tokens');budget=payload.get('max_tokens')
        reasons=set(info['finish_reasons']);finished=(reasons=={'stop'} or reasons=={'length'} and count==budget)
        success=(getattr(record,'status',None)==200 and getattr(record,'error',None) is None and not record.was_cancelled
                 and info['sse_done'] and info['server_rid']==rid and type(budget) is int and type(count) is int
                 and 0<count<=budget and finished)
        start_wall=getattr(record,'timestamp_ns',None);start_perf=getattr(record,'start_perf_ns',None);end_perf=getattr(record,'end_perf_ns',None)
        end_wall=start_wall+end_perf-start_perf if all(type(x) is int for x in (start_wall,start_perf,end_perf)) else None
        emit('request_terminal',**identity,group=group,credit_id=credit.id,expected_rid=rid,
             status='success' if success else 'failed',http_status=getattr(record,'status',None),
             cancelled=record.was_cancelled,error=str(record.error) if record.error else None,
             output_budget=budget,wire_sha256=hashlib.sha256(wire).hexdigest(),
             payload_sha256=hashlib.sha256(canonical).hexdigest(),cache_bust_marker=getattr(credit,'cache_bust_marker',None),
             request_start_ns=start_wall,request_start_perf_ns=start_perf,request_end_perf_ns=end_perf,request_end_ns=end_wall,
             ready_wall_ns=ready['wall_ns'],dispatch_wall_ns=dispatch_ns,client_wait_ns=dispatch_ns-ready['wall_ns'],
             eligible_ready_wall_ns=ready.get('eligible_wall_ns'),phase_gate_wait_ns=ready.get('eligible_wall_ns',ready['wall_ns'])-ready['wall_ns'],
             ready_to_first_token_ns=(start_wall+info['first_content_perf_ns']-start_perf-ready['wall_ns']) if all(type(v) is int for v in (start_wall,start_perf,info['first_content_perf_ns'])) else None,**info)
    except Exception as exc:
        emit('observer_error',**identity,group=group,credit_id=credit.id,error=repr(exc));raise
    return record
Worker._execute_request=execute
emit('hooks_installed',root_count=len(ROOTS),format_signature=str(inspect.signature(old_execute)))
