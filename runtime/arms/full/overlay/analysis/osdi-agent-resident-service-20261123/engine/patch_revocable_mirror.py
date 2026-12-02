"""Add mirror lifecycle hooks to private scheduler and runner source copies."""
from patch_engine import replace


def patch_scheduler(source):
    anchor = '        self.tree_cache = result.tree_cache\n'
    return replace(source, anchor, anchor + '''        from revocable_mirror import attach as attach_mirror
        assert not self.enable_unified_memory
        attach_mirror(self.tree_cache, self.token_to_kv_pool_allocator)
''')


def patch_model_runner(source):
    anchor = '''        with (
            canary_ctx,
            step_span_ctx,
'''
    return replace(source, anchor, '''        from revocable_mirror import forward as mirror_forward
        with (
            mirror_forward(forward_batch),
            canary_ctx,
            step_span_ctx,
''')


def patch_schedule_policy(source):
    anchor = '            staged = stage_packed_host(self, req, packed_host)\n'
    return replace(source, anchor, """            from revocable_mirror import PIN_IF_FITS

            def still_fits():
                return not isinstance(
                    self._select_prefill_admission(
                        req, total_tokens=charged, host_hit_length=req.host_hit_length,
                        swa_host_hit_length=req.swa_host_hit_length,
                        truncation_align_size=truncation_align_size, has_chunked_req=has_chunked_req,
                    ),
                    AddReqResult,
                )

            staged = stage_packed_host(self, req, packed_host, mirror_fit=still_fits if PIN_IF_FITS else None)
""")


def patch_host_execution(source):
    signature = 'def stage(adder, req, proposed):'
    source = replace(source, signature, 'def stage(adder, req, proposed, *, mirror_fit=None):')
    anchor = '        former_node = req.last_node\n'
    source = replace(source, anchor, """        from revocable_mirror import capture as capture_mirror
        capture_mirror(checkpoint, adder.tree_cache, req, fits=mirror_fit)
""" + anchor)
    anchor = '    except Exception:\n        checkpoint["release"]()\n'
    source = replace(source, anchor, """    except Exception:
        from revocable_mirror import inactive as retire_mirror
        retire_mirror(checkpoint)
        checkpoint["release"]()
""")
    anchor = '    descriptor["release"]()\n    descriptor["frames"] = None\n'
    source = replace(source, anchor, """    from revocable_mirror import inactive as retire_mirror
    retire_mirror(descriptor)
""" + anchor)
    anchor = '    evictable = int(cache.evictable_size())\n'
    source = replace(source, anchor, anchor + """    from revocable_mirror import before_promotion as release_mirror_pin
    evictable = release_mirror_pin(obj, before, evictable, n + followup, waiting or chunked)
""")
    anchor = '    obj["status"] = "promoted"\n'
    return replace(source, anchor, """    from revocable_mirror import inactive as retire_mirror
    retire_mirror(obj)
""" + anchor)



def patch_candidate_source(source):
    anchor = '    banks, state_entry, state_values = layout\n'
    return replace(source, anchor, anchor + """    from revocable_mirror import record_source as record_mirror_source
    record_mirror_source(req, prop.anchor, banks, state_values)
""")
