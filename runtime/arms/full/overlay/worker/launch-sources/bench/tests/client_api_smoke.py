#!/usr/bin/env python3
"""CPU-only compatibility check inside the pinned AgentX runtime/container."""
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    with tempfile.TemporaryDirectory(prefix='osdi-client-api-') as td:
        d=Path(td)
        control=d/'control.json';manifest=d/'manifest.json';events=d/'events.jsonl'
        manifest.write_text(json.dumps({'roots':[{'id':'a','group':'target'},{'id':'b','group':'pressure'}],
                                        'client_options':{'warm_turns':2,'max_target_turns':3}}))
        def phase(name,epoch=0):
            control.write_text(json.dumps({'phase':name,'phase_label':name,'epoch':epoch,'inflight_cap':2}))
        phase('warm')
        os.environ.update(OSDI_CONTROL=str(control),OSDI_MANIFEST=str(manifest),OSDI_EVENTS=str(events))
        import client_runtime as runtime
        from aiperf.credit.issuer import CreditIssuer
        assert CreditIssuer.issue_credit.__module__=='aiperf.credit.issuer', 'public replay dependency gate was replaced'
        assert CreditIssuer.dispatch_child_turn.__module__=='aiperf.credit.issuer', 'native deferred-child API was replaced'
        assert CreditIssuer._issue_credit_ready.__module__=='client_runtime'
        async def check():
            owner=SimpleNamespace()
            warm=SimpleNamespace(conversation_id='a',agent_depth=0,turn_index=1,is_session_start=False)
            assert await runtime.wait_permit(owner,warm,'test')
            revisit=SimpleNamespace(conversation_id='a',agent_depth=0,turn_index=2,is_session_start=False)
            task=asyncio.create_task(runtime.wait_permit(owner,revisit,'test'))
            await asyncio.sleep(.15)
            assert not task.done(), 'revisit escaped the warm phase'
            phase('target',1)
            assert await asyncio.wait_for(task,1)
            # The native child-return path awaits _release_blocked_join.
            # Its experimental park must return before another warm completion.
            phase('warm',2)
            class Scheduler:
                def __init__(self):self.tasks=[]
                def schedule_later(self,delay,coro,group_id):
                    assert delay==0 and group_id=='root-correlation'
                    self.tasks.append(asyncio.create_task(coro))
            class Issuer:
                async def dispatch_join_turn(self,pending):
                    turn=SimpleNamespace(conversation_id='a',agent_depth=0,turn_index=2,is_session_start=False)
                    return await runtime.wait_permit(self,turn,'join-test')
            scheduler=Scheduler()
            orchestrator=SimpleNamespace(_scheduler=scheduler,_issuer=Issuer(),stats=SimpleNamespace(parents_resumed=0,joins_suppressed=0))
            joined=SimpleNamespace(parent_conversation_id='a',parent_agent_depth=0,gated_turn_index=2,
                                   parent_root_correlation_id='root-correlation',parent_x_correlation_id='parent-correlation')
            await asyncio.wait_for(runtime.release_join(orchestrator,joined),.1)
            assert len(scheduler.tasks)==1 and orchestrator.stats.parents_resumed==0
            assert await asyncio.wait_for(runtime.wait_permit(owner,warm,'independent-warm-test'),.1)
            phase('target',3)
            await asyncio.wait_for(scheduler.tasks[0],1)
            assert orchestrator.stats.parents_resumed==1 and orchestrator.stats.joins_suppressed==0
            pending=SimpleNamespace(conversation_id='a',agent_depth=0,turn_index=3,is_session_start=False)
            task=asyncio.create_task(runtime.wait_permit(owner,pending,'test'))
            await asyncio.sleep(.15)
            assert not task.done()
            phase('stop',2)
            assert await asyncio.wait_for(task,1) is False
            # Fixed-cohort completion permits real children to finish; only
            # then does it call the native issuer completion API.
            phase('finish_children',4)
            child=SimpleNamespace(conversation_id='a::child',agent_depth=1,turn_index=0,is_session_start=True)
            assert await runtime.wait_permit(owner,child,'finite-child-test')
            assert await runtime.wait_permit(owner,pending,'finite-main-test') is False
            progress=SimpleNamespace(in_flight=1,freezes=0,all_credits_sent_event=asyncio.Event())
            def freeze():progress.freezes+=1
            progress.freeze_sent_counts=freeze
            issuer=object.__new__(CreditIssuer)
            issuer._progress=progress
            replay_pending={'root':[SimpleNamespace(agent_depth=1)]}
            issuer.replay_gate=SimpleNamespace(pending_turns_by_root=lambda:replay_pending)
            branch=SimpleNamespace(pending=True,_delayed_dispatch_tasks=[])
            branch.has_pending_branch_work=lambda:branch.pending
            callbacks=SimpleNamespace(_osdi_active_return_callbacks=1)
            runner=SimpleNamespace(_branch_orchestrator=branch,_credit_issuer=issuer,_progress=progress,_was_cancelled=False,_callback_handler=callbacks)
            watcher=asyncio.create_task(runtime.finish_fixed_cohort_when_drained(runner))
            await asyncio.sleep(.15);assert not watcher.done()
            progress.in_flight=0
            await asyncio.sleep(.15);assert not watcher.done()
            branch.pending=False
            await asyncio.sleep(.15);assert not watcher.done(), 'native deferred child was discarded'
            replay_pending.clear()
            await asyncio.sleep(.15);assert not watcher.done(), 'return callback may still spawn children'
            callbacks._osdi_active_return_callbacks=0
            await asyncio.wait_for(watcher,1)
            assert issuer._issuing_stopped is True and progress.freezes==1
            assert progress.all_credits_sent_event.is_set() and runner._was_cancelled is False
        asyncio.run(check())
        rows=[json.loads(line) for line in events.read_text().splitlines()]
        assert sum(row['event']=='request_ready' for row in rows)==4
        assert sum(row['event']=='request_eligible' for row in rows)==3
        assert sum(row['event']=='request_censored_before_issue' for row in rows)==1
        assert sum(row['event']=='finite_cohort_native_finish_signalled' for row in rows)==1
        print(json.dumps({'status':'PASS','checks':['native_dependency_gate_preserved','warm_revisit_barrier','phase_release','pending_cutoff_recorded','joined_parent_does_not_block_return_callback','finite_cohort_native_finish_waits_for_children_and_credits'],'events':len(rows)}))
    return 0


if __name__=='__main__':raise SystemExit(main())
