"""Common observer entrypoint; a3 may use a reviewed restore-module overlay."""
import os
if os.environ.get("REV15_MODE"):
    try:
        from rev15_install import install as backend
        backend()
        # Ensure the loaded GG/CG/CC module is exactly the frozen read-only
        # overlay; Raw intentionally never imports codec restore machinery.
        from rev15_observability import trace
        import hashlib
        import sys
        expected = os.environ['OSDI_RESTORE_EXPECTED_SHA']
        target = os.environ['OSDI_RESTORE_EXPECTED_TARGET']
        if os.environ['REV15_MODE'] in ('GG','CG','CC'):
            module = sys.modules.get('rev15_restore')
            if module is None or os.path.realpath(module.__file__) != os.path.realpath(target):
                raise RuntimeError('unexpected effective restore module path')
            with open(module.__file__, 'rb') as stream:
                observed = hashlib.sha256(stream.read()).hexdigest()
            if observed != expected:
                raise RuntimeError('effective restore module hash mismatch')
            trace('osdi_restore_module_verified', policy=os.environ['OSDI_RESTORE_POLICY'],
                  module_path=module.__file__, sha256=observed)
        else:
            if 'rev15_restore' in sys.modules:
                raise RuntimeError('raw arm unexpectedly imported restore codec')
            trace('osdi_restore_module_not_applicable', policy=os.environ['OSDI_RESTORE_POLICY'],
                  expected_sha256=expected)
        if os.environ.get('OSDI_CPU_AFFINITY_MANIFEST'):
            import importlib, json
            affinity_spec=json.loads(os.environ['OSDI_CPU_AFFINITY_MANIFEST'])
            affinity_module=importlib.import_module('rev15_observability')
            if os.path.realpath(affinity_module.__file__)!=os.path.realpath(affinity_spec['container_target']):
                raise RuntimeError('CPU affinity module path mismatch')
            with open(affinity_module.__file__,'rb') as stream:
                affinity_sha=hashlib.sha256(stream.read()).hexdigest()
            if affinity_sha!=affinity_spec['effective_sha256']:
                raise RuntimeError('CPU affinity module SHA mismatch')
            trace('osdi_cpu_affinity_module_verified',module_path=affinity_module.__file__,sha256=affinity_sha)
        if os.environ.get('OSDI_CPU_RESTORE_WORKER_MANIFEST') and os.environ['REV15_MODE'] != 'NATIVE_RAW':
            import importlib, json
            worker_spec=json.loads(os.environ['OSDI_CPU_RESTORE_WORKER_MANIFEST'])
            worker_module=importlib.import_module('rev15_cpu_workers')
            if os.path.realpath(worker_module.__file__)!=os.path.realpath(worker_spec['container_target']):
                raise RuntimeError('CPU restore worker path mismatch')
            with open(worker_module.__file__,'rb') as stream:
                worker_sha=hashlib.sha256(stream.read()).hexdigest()
            if worker_sha!=worker_spec['effective_sha256']:
                raise RuntimeError('CPU restore worker SHA mismatch')
            trace('osdi_cpu_restore_worker_verified',module_path=worker_module.__file__,sha256=worker_sha)
        if os.environ.get('OSDI_CPU_CODEC_MANIFEST'):
            import ctypes, importlib, json, threading
            codec_spec=json.loads(os.environ['OSDI_CPU_CODEC_MANIFEST'])
            if os.environ['REV15_MODE']=='NATIVE_RAW':
                trace('osdi_cpu_codec_not_applicable',library_path=codec_spec['library_target'],
                      library_sha256=codec_spec['library_sha256'])
            else:
                codec_module=importlib.import_module('rev3_int4_cpu')
                if os.path.realpath(codec_module.__file__)!=os.path.realpath(codec_spec['wrapper_target']):
                    raise RuntimeError('CPU codec wrapper path mismatch')
                with open(codec_module.__file__,'rb') as stream:
                    if hashlib.sha256(stream.read()).hexdigest()!=codec_spec['wrapper_sha256']:
                        raise RuntimeError('CPU codec wrapper SHA mismatch')
                original_codec_init=codec_module.BatchCodec4.__init__
                def verified_codec_init(self,*args,**kwargs):
                    original_codec_init(self,*args,**kwargs)
                    target=codec_spec['library_target']
                    if os.path.realpath(self.library_path)!=os.path.realpath(target) or os.path.realpath(self.lib._name)!=os.path.realpath(target):
                        raise RuntimeError('actual CPU codec library path mismatch')
                    with open(target,'rb') as stream:
                        actual=hashlib.sha256(stream.read()).hexdigest()
                    if actual!=codec_spec['library_sha256']:
                        raise RuntimeError('actual CPU codec library SHA mismatch')
                    self.lib.rev3_int4_isa.argtypes=[]
                    self.lib.rev3_int4_isa.restype=ctypes.c_int
                    isa=int(self.lib.rev3_int4_isa())
                    if isa not in (0,2,5):
                        raise RuntimeError('CPU codec ISA selection failed')
                    trace('osdi_cpu_codec_verified',library_path=target,library_sha256=actual,
                          actual_isa=isa,threads=self.threads,affinity=sorted(os.sched_getaffinity(0)),
                          thread_name=threading.current_thread().name,native_tid=threading.get_native_id())
                codec_module.BatchCodec4.__init__=verified_codec_init
        if os.environ.get('OSDI_ENCODE_PLACEMENT_MANIFEST'):
            import importlib, json
            placement_spec=json.loads(os.environ['OSDI_ENCODE_PLACEMENT_MANIFEST'])
            expected_modules={name:(item['target'],item['effective_sha256'])
                              for name,item in placement_spec['modules'].items()}
            expected_modules['placement']=(placement_spec['helper_target'],placement_spec['helper']['sha256'])
            for module_name,(expected_path,expected_sha) in expected_modules.items():
                loaded=importlib.import_module(module_name)
                if os.path.realpath(loaded.__file__)!=os.path.realpath(expected_path):
                    raise RuntimeError('encode placement module path mismatch')
                with open(loaded.__file__,'rb') as stream:
                    loaded_sha=hashlib.sha256(stream.read()).hexdigest()
                if loaded_sha!=expected_sha:
                    raise RuntimeError('encode placement module SHA mismatch')
                trace('osdi_encode_placement_module_verified',module=module_name,
                      module_path=loaded.__file__,sha256=loaded_sha)
        if os.environ.get('OSDI_PLACEMENT_POLICY_MANIFEST'):
            import importlib, json
            research_spec=json.loads(os.environ['OSDI_PLACEMENT_POLICY_MANIFEST'])
            expected_modules={name:(item['target'],item['effective_sha256'])
                              for name,item in research_spec['modules'].items()}
            expected_modules.update({name:(research_spec['helper_targets'][name],item['sha256'])
                                     for name,item in research_spec['helpers'].items()})
            for module_name,(expected_path,expected_sha) in expected_modules.items():
                loaded=importlib.import_module(module_name)
                if os.path.realpath(loaded.__file__)!=os.path.realpath(expected_path):
                    raise RuntimeError('placement research module path mismatch')
                with open(loaded.__file__,'rb') as stream:
                    loaded_sha=hashlib.sha256(stream.read()).hexdigest()
                if loaded_sha!=expected_sha:
                    raise RuntimeError('placement research module SHA mismatch')
                trace('osdi_placement_policy_module_verified',module=module_name,
                      module_path=loaded.__file__,sha256=loaded_sha)
        if os.environ.get('OSDI_GG_SCRATCH_MANIFEST'):
            import json
            scratch=json.loads(os.environ['OSDI_GG_SCRATCH_MANIFEST'])
            if os.environ.get('REV15_MODE')!='GG' or os.environ.get('REV15_GG_PACK_SCRATCH')!=scratch['runtime_policy']:
                raise RuntimeError('GG scratch policy/mode mismatch')
            for name,spec in scratch['modules'].items():
                module=sys.modules.get(name)
                if module is None or os.path.realpath(module.__file__)!=os.path.realpath(spec['target']):
                    raise RuntimeError('GG scratch module path mismatch: '+name)
                with open(module.__file__,'rb') as stream:
                    if hashlib.sha256(stream.read()).hexdigest()!=spec['effective_sha256']:
                        raise RuntimeError('GG scratch imported module SHA mismatch: '+name)
            trace('osdi_gg_scratch_verified',scratch=scratch)
        from rev16_metrics import install as metrics
        metrics()
        if os.environ.get("OSDI_WORKLOAD_KIND") == "short":
            from rev17_metrics import install as targets
        else:
            from rev18_target import install as targets
        targets()
        from rev18_ssd import install as ssd
        ssd()
        from rev19_observe import install as scheduler
        scheduler()
        # Shared read-only diagnostics for both guard and strong_legal arms.
        from checkpoint_observe import install as checkpoint_observe
        checkpoint_observe()
        if os.environ.get("OSDI_QA_RESET_TRACE"):
            from qa_reset_observer import install as qa_reset_observe
            qa_reset_observe()
        if os.environ.get("OSDI_POOL_OBSERVER_MANIFEST"):
            # Verify the actual imported cache and helper against the run manifest.
            import importlib, json
            observer=json.loads(os.environ['OSDI_POOL_OBSERVER_MANIFEST'])
            cache=importlib.import_module('sglang.srt.mem_cache.unified_radix_cache')
            pool=importlib.import_module('pool_observe')
            if os.path.realpath(cache.__file__)!=os.path.realpath(observer['container_target']):
                raise RuntimeError('pool observer cache path mismatch')
            if os.path.realpath(pool.__file__)!=os.path.realpath(observer['helper_target']):
                raise RuntimeError('pool observer helper path mismatch')
            for module,key in ((cache,'effective_sha256'),(pool,'helper_sha256')):
                with open(module.__file__,'rb') as stream:
                    if hashlib.sha256(stream.read()).hexdigest()!=observer[key]:
                        raise RuntimeError('pool observer imported module SHA mismatch')
            pool.install()
            trace('osdi_pool_observer_verified',observer=observer)
            hold=json.loads(os.environ['OSDI_READY_HOLD_MANIFEST'])
            modules={'cache':'sglang.srt.mem_cache.unified_radix_cache',
                     'scheduler':'sglang.srt.managers.scheduler',
                     'schedule_policy':'sglang.srt.managers.schedule_policy',
                     'storage_attachment':'sglang.srt.mem_cache.unified_cache.storage_attachment'}
            for key,name in modules.items():
                module=importlib.import_module(name); spec=hold['modules'][key]
                if os.path.realpath(module.__file__)!=os.path.realpath(spec['target']):
                    raise RuntimeError('ready hold module path mismatch: '+name)
                with open(module.__file__,'rb') as stream:
                    if hashlib.sha256(stream.read()).hexdigest()!=spec['effective_sha256']:
                        raise RuntimeError('ready hold module SHA mismatch: '+name)
            ready_hold=importlib.import_module('ready_hold'); spec=hold['modules']['helper']
            if os.path.realpath(ready_hold.__file__)!=os.path.realpath(spec['target']):
                raise RuntimeError('ready hold helper path mismatch')
            with open(ready_hold.__file__,'rb') as stream:
                if hashlib.sha256(stream.read()).hexdigest()!=spec['sha256']:
                    raise RuntimeError('ready hold helper SHA mismatch')
            ready_hold.install_quiescence_observer()
            trace('osdi_ready_hold_verified',hold=hold)
            if os.environ.get('OSDI_PREFETCH_TIMING_MANIFEST'):
                timing=json.loads(os.environ['OSDI_PREFETCH_TIMING_MANIFEST'])
                module=importlib.import_module('prefetch_timing')
                if os.path.realpath(module.__file__)!=os.path.realpath(timing['helper_target']):
                    raise RuntimeError('timing helper path mismatch')
                with open(module.__file__,'rb') as stream:
                    if hashlib.sha256(stream.read()).hexdigest()!=timing['helper_sha256']:
                        raise RuntimeError('timing helper SHA mismatch')
                trace('osdi_prefetch_timing_verified',timing=timing)
        if os.environ.get('OSDI_PROVENANCE_MANIFEST'):
            import importlib, json
            provenance=json.loads(os.environ['OSDI_PROVENANCE_MANIFEST'])
            if not provenance.get('active_overlay') or provenance.get('policy')!='on' or not os.environ.get('OSDI_PROVENANCE_TRACE'):
                raise RuntimeError('invalid provenance observer activation')
            module=importlib.import_module('diagnostic')
            if os.path.realpath(module.__file__)!=os.path.realpath(provenance['helper_target']):
                raise RuntimeError('provenance observer module path mismatch')
            with open(module.__file__,'rb') as stream:
                if hashlib.sha256(stream.read()).hexdigest()!=provenance['helper_sha256']:
                    raise RuntimeError('provenance observer module SHA mismatch')
            module.install()
            trace('osdi_provenance_verified',provenance=provenance)
        if os.environ.get('OSDI_PLACEMENT_POLICY_MANIFEST'):
            from placement_policy_observer import install as placement_observe
            placement_observe()
        if os.environ.get('OSDI_HQ_SERVICE_MANIFEST'):
            import json
            from natural_pressure import entry, service_trace
            hq_spec = json.loads(os.environ['OSDI_HQ_SERVICE_MANIFEST'])
            raw = os.environ['REV15_MODE'] == 'NATIVE_RAW'
            modules = {'service_trace.py': service_trace}
            if not raw:
                import rev9_async_host as v9
                from natural_pressure import hq_service
                modules['hq_service.py'] = hq_service
            hq_lib = entry.verify_imports(hq_spec, modules)
            if not raw:
                hq_service.install(v9, hq_lib)
            if 'OSDI_HOST_KV_PERCENT' in os.environ:
                entry.install_host_split(int(os.environ['OSDI_HOST_KV_PERCENT']), trace)
            service_trace.install(native_clock=raw)
        if os.environ.get("OSDI_PUBLISH_ORDER"):
            from publish_order import install as install_publication_order
            install_publication_order(trace)
        if os.environ.get("OSDI_PUBLISH_FRONTIER"):
            from publish_frontier import install as install_frontier
            install_frontier(trace)
        mirror_reclaim = os.environ.get("OSDI_MAMBA_MIRROR_RECLAIM")
        if mirror_reclaim in ("1", "before_native"):
            from restore_state_credit import install as install_restore_state_credit
            install_restore_state_credit(0, trace, mirror_reclaim=True, prefer_mirror=mirror_reclaim == "before_native")
        if os.environ.get("OSDI_RESTORE_STATE_RING"):
            from recycle_state_credit import install as install_fixed_restore_ring
            install_fixed_restore_ring(int(os.environ["OSDI_RESTORE_STATE_RING"]), trace)
        if os.environ.get("OSDI_RESTORE_ADMISSION_COMMIT") == "1":
            from restore_admission_commit import install as install_restore_admission_commit
            install_restore_admission_commit(trace)
        if os.environ.get("OSDI_NATIVE_MAMBA_VICTIM_OBSERVER") == "1":
            from prefetch_victim_observer import install as install_native_mamba_victim_observer
            install_native_mamba_victim_observer(
                trace, include_backups=os.environ.get("OSDI_NATIVE_MAMBA_BACKUP_VICTIM_OBSERVER") == "1")
        if os.environ.get("OSDI_RESTORE_STATE_CREDIT"):
            from restore_state_credit import install as install_restore_state_credit
            install_restore_state_credit(int(os.environ["OSDI_RESTORE_STATE_CREDIT"]), trace)
        if os.environ.get("OSDI_READ_ENDPOINT"):
            from read_endpoint import install as read_endpoint
            read_endpoint(os.environ["OSDI_READ_ENDPOINT"], trace)
        if os.environ.get("OSDI_ENDPOINT_HANDOFF"):
            from endpoint_handoff import install as endpoint_handoff
            endpoint_handoff(os.environ["OSDI_ENDPOINT_HANDOFF"], trace)
        if os.environ.get("OSDI_FINISH_CHECKPOINT_BACKUP") == "1":
            from finish_checkpoint_backup import install as finish_checkpoint_backup
            finish_checkpoint_backup(trace)
        if os.environ.get("OSDI_FULL_HISTORY_TP_SIZE") in ("2", "8"):
            from online_cohort import install as install_online_cohort
            install_online_cohort()
            trace("full_tp2_online_cohort_disabled" if os.environ.get("OSDI_ONLINE_COHORT_RULE") == "off"
                  else "full_tp2_online_cohort_installed", policy=os.environ.get("OSDI_ONLINE_COHORT_RULE"))
    except BaseException as exc:
        raise SystemExit("OSDI benchmark installation failed: " + repr(exc)) from exc
