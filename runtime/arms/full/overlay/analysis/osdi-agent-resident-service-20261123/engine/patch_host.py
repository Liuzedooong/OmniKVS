"""Create isolated private-HICHQ4 Host overlays without changing Rust tree ownership."""
from pathlib import Path
import sys

from patch_engine import replace


def policy(source):
    stock = """        with self._lock_node(req.last_node):
            admission = self._select_prefill_admission(
                req,
                total_tokens=total_tokens,
                host_hit_length=req.host_hit_length,"""
    private = """        from host_execution import FORCE_QUALIFICATION, propose as propose_packed_host
        packed_host = propose_packed_host(self, req)
        packed_delayer_approved = False
        if packed_host is not None and not FORCE_QUALIFICATION:
            with self._lock_node(req.last_node):
                native_fit = self._select_prefill_admission(
                    req,
                    total_tokens=total_tokens,
                    host_hit_length=req.host_hit_length,
                    swa_host_hit_length=req.swa_host_hit_length,
                    truncation_align_size=truncation_align_size,
                    has_chunked_req=has_chunked_req,
                )
            if native_fit != AddReqResult.NO_TOKEN:
                packed_host = None
        if packed_host is not None:
            # total_tokens was already reduced by the normal Device prefix.
            # Remove only the portion which would still require physical slots.
            charged = total_tokens - req.host_hit_length
            admission = self._select_prefill_admission(
                req,
                total_tokens=charged,
                host_hit_length=req.host_hit_length,
                swa_host_hit_length=req.swa_host_hit_length,
                truncation_align_size=truncation_align_size,
                has_chunked_req=has_chunked_req,
            )
            if isinstance(admission, AddReqResult):
                return admission
            if self.prefill_delayer_single_pass is not None:
                packed_delayer_approved = self.prefill_delayer_single_pass.negotiate_should_allow_prefill(
                    local_prefillable=True,
                    running_batch=self.running_batch.batch_size(),
                    max_prefill_bs=self.max_prefill_bs,
                    max_running_requests=self.max_running_requests,
                    waiting_queue_len=self.waiting_queue_len,
                )
                if not packed_delayer_approved:
                    return AddReqResult.OTHER
            from host_execution import stage as stage_packed_host
            staged = stage_packed_host(self, req, packed_host)
            if staged is None:
                return AddReqResult.OTHER
            if staged:
                if not self._kv_shard_reserve_scratch(
                    prefix_len=admission.prefix_len, extend_len=admission.extend_len
                ):
                    raise RuntimeError("static packed Host route unexpectedly needed sharded scratch")
                self._commit_prefill_admission(req, admission, mamba_gap_reserve)
                return self.budget_state()

"""
    source = replace(source, stock, private + stock)
    condition = """            if (self.prefill_delayer_single_pass is not None) and (
                not self.prefill_delayer_single_pass.negotiate_should_allow_prefill("""
    return replace(source, condition,
                   """            if (not packed_delayer_approved and self.prefill_delayer_single_pass is not None) and (
                not self.prefill_delayer_single_pass.negotiate_should_allow_prefill(""")


def schedule_batch(source):
    before = '''        out_cache_loc, req_pool_indices_tensor, req_pool_indices_cpu = alloc_for_extend(
            self
        )
'''
    return replace(source, before, before + '''        from host_execution import bind as bind_packed_host
        bind_packed_host(self)
''')


def cache(source):
    before = '''    def claim_kv_row(self, req: Req) -> bool:
'''
    source = replace(source, before, before + '''        from host_execution import packed as packed_host
        if packed_host(req):
            return False
''')
    before = '''    def on_release(self, req: Req, *, inserted: bool) -> None:
'''
    source = replace(source, before, before + '''        from host_execution import drop as drop_packed_host, packed as packed_host
        if packed_host(req):
            inserted = False
        drop_packed_host(req)
''')
    before = '''    def insert_req(self, req: Req, *, up_to: int, **kwargs) -> None:
'''
    source = replace(source, before, before + '''        from host_execution import leaf_insert_allowed
        if not leaf_insert_allowed(req, up_to):
            return
''')
    before = '''    def cache_unfinished_req(self, req: Req, chunked: bool = False, **kwargs) -> None:
'''
    source = replace(source, before, before + '''        from host_execution import private_unfinished
        if private_unfinished(self, req):
            return
''')
    before = '''        """Back up device KV to the host pool; None when it cannot fit after reclaim."""
        assert req.seqlen > 1'''
    return replace(source, before, '''        """Back up device KV to the host pool; None when it cannot fit after reclaim."""
        from host_execution import packed as packed_host
        if packed_host(req):
            return None
        assert req.seqlen > 1''')


TRANSFORMS = {"schedule_policy": policy, "schedule_batch": schedule_batch, "cache": cache}


def build(kind, src, dst):
    converted = TRANSFORMS[kind](src.read_text())
    compile(converted, str(dst), "exec")
    dst.write_text(converted)


if __name__ == "__main__":
    build(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
