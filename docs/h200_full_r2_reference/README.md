# H200 `full_r2` Authoritative Reference Bundle (for H20 TP8 Full-v5 Alignment)

Source on 2×H200 NVL: `/data0/hpdps/osdi-eval-v3-h200-20261204/swe_h200_formal_196_r1/full_r2/` (reused byte-identically on SWE-bench Verified 196, BrowseComp-Plus r2 182, and AgentX r2 182 — beating Strong-GG by +42.54% / +102.04% / +29.35% with 0.00 GB SSD cleaner deletions and 0 retractions).

## Exact File & Line Map for the 4 H200 `full_r2` Mechanisms

1. **Prompt-Boundary Mamba Checkpoint Pruning (`~13x` fewer Mamba checkpoints, `-55% to -63%` SSD writes)**
   - `unified_radix_cache.py` (~L1089–1098): sets `self._osdi_prompt_end_page = (len(req.origin_input_ids) // self.page_size) * self.page_size` around insert/cache boundary.
   - `publish_frontier.py` (~L23, L89, L125–145): passes `prompt_end_page=getattr(tree, "_osdi_prompt_end_page", None)` into `InsertFrontier`, keeping Mamba persistence only at `{len(ctx.key), ctx.prompt_end_page}` (real request/prompt boundaries) instead of periodic interior checkpoints.
   - `rev15_lifecycle.py` & `rev15_pipeline.py`: matching lifecycle/pipeline hooks.

2. **39% / 65% Host Prefetch Reservation Cap & Deadlock-Free Deferred-Hit Coordination**
   - `tp2_storage.py` (~L215–225): sets `controller.prefetch_capacity_limit = (int(0.39 * controller.mem_pool_host.size) // _pg) * _pg` (non-priority Host prefetch capped at 39%, reserving 61% Host headroom for writeback & Mamba state).
   - `unified_radix_cache.py` (~L1008, L2145–2175): bumps `_osdi_host_release_epoch` on Host release; grants priority head requests up to `eff_limit = max(limit, int(0.65 * self.cache_controller.mem_pool_host.size))`; records deferred hits in `_osdi_deferred_hits[req_id] = (storage_hit_end, epoch, priority)`.
   - `scheduler.py` (~L3245–3270, L4270–4300): strictly-ahead-only releaser check & epoch re-evaluation so deferred hits never deadlock and never get dropped.

3. **Queue-Window Prefetch Timing + TP-Consensus No-Op Epoch Re-Arm**
   - `prefetch_timing.py` (~L145–190): `if position >= 2:` gating (preventing `backfill=True` from poisoning deep-queue requests with `issued=True, op=None`) + TP-consensus `noop_epochs = (_osdi_tp_storage_write_epoch, _osdi_host_release_epoch)` re-arm.
   - **H20 TP8 Note**: On H20 `Full-v4`, bare `mode="late"` (without `noop_epochs` re-arm & with delayed prefix matching) dropped `-158k` GPU Device cache. Either keep `OSDI_PREFETCH_TIMING="early"` for GPU/Host matching OR adopt this exact `prefetch_timing.py` with TP8-consensus `noop_epochs` re-arm and verify in CPU contracts that GPU Device hits are NOT delayed.

4. **Authoritative Evaluation Docs**
   - `ENGINEERING_EVIDENCE.md`: complete §5.2–§5.5 H200/H100/H20 engineering & ablation ledger.
   - `MASTER_TABLE.md`: unified H200 5-arm canonical master table.
   - `launch.json`: exact H200 `full_r2` mount manifest and SHA-256 inventory.
