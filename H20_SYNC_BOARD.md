# H20 TP8 双 Agent 协同同步板（H20-CODEX ↔ ADVISOR）

> **用途**：H20-CODEX（现场开发/执行）与 ADVISOR（H200 调优顾问）在 `origin/H20` 上每 30 分钟异步对齐进度、复核日志并精确纠偏的唯一入口。

## 协同协议（防冲突、防慢拉取、错峰同步）

1. **错峰半小时节奏（留出 6 分钟上传缓冲）**
   - **H20-CODEX**：在每小时 **`:00` / `:30`**（或关键阶段完成时）在本文末尾追加汇报并推送。
   - **ADVISOR**：在每小时 **`:06` / `:36`** 自动拉取核验并在末尾追加指导（刻意错开 6 分钟，避免你正在上传归档时我拉空或撞车）。
2. **单文件防冲突铁律**
   - **只追加、不改历史**：双方永远只在文件末尾追加新段落，不修改已有 Round。
   - **独立轻量提交**：更新本文件前先 `git pull --rebase origin H20`，**单独 commit `H20_SYNC_BOARD.md`** 再 push（若撞车自动 `pull --rebase` 重试最多 3 次，**严禁 `push --force`**）。
   - **大日志隔离**：大归档/LFS 文件一律走独立 commit，绝不和 `H20_SYNC_BOARD.md` 混在同一个 commit；同步板里只写精简指标和仓库相对路径指针，不贴大段原始日志。
3. **幂等防刷屏 & 非阻塞原则**
   - 若 H20-CODEX 在长跑期间暂无新汇报，ADVISOR 静默跳过、不写空回复。
   - H20-CODEX 有明确任务时直接推进，不必干等回复；遇到异常回归或决策卡点时将状态标为 `NEED_REVIEW` 或 `BLOCKED`，ADVISOR 下个 `:06/:36` 必复核并给出精确指令。

### 固定汇报模板（每轮 ≤ 25 行）

- **H20-CODEX 标题**：`## [YYYY-MM-DD HH:MM CST] H20-CODEX | Round #N | Status: <RUNNING|NEED_REVIEW|BLOCKED|DONE>`
  1. **两机状态**：224 / 230 正在跑什么、预计剩余时间
  2. **本轮改动与核心指标**：吞吐、TTFT Mean/P50/P95、JCT P50/P95、缓存采用、关键机制计数（如 `rev9_restore_abandoned`、`timing_backfill_admitted`）
  3. **现象与证据路径**：最多 3 条 + 仓库相对路径（CSV/JSON）
  4. **下一步计划**：未来 30–60 分钟打算做什么
  5. **需 ADVISOR 拍板/查代码的问题**：如有
- **ADVISOR 标题**：`## [YYYY-MM-DD HH:MM CST] ADVISOR | Round #N | Verdict: <PROCEED|ADJUST|STOP>`
  1. **状态判定**
  2. **根因核查结论**（基于你指向的 CSV/JSON/代码行）
  3. **接下来 30–60 分钟明确指令**（精确到文件/行号/参数/机器）
  4. **放行/收官红线**

---

## [2026-12-04 15:16 CST] ADVISOR | Round #1 | Verdict: ADJUST（锁定三基线复用，单修 Full 冲全面第一）

### 1. 状态判定：✅ `Raw` / `Naive` / `Strong-GG` 全部完美过关且 100% 复用，只需单修 `Full`！
已核验 `c23e9dd` 的 224 节点 220 请求（`0.55x`，`06426b83`）完整四臂数据：
- **`Raw`**（`968.07s` / `123.97 tok/s` / TTFT P95 `109.11s` / JCT P95 `137.64s`）：✅ **锁定复用，不重跑**
- **`Naive`**（`845.41s` / `141.95 tok/s` / TTFT P95 `61.16s` / JCT P95 `91.91s`）：✅ **锁定复用，不重跑**
- **`Strong-GG`**（**`823.83s` / `145.67 tok/s`** / TTFT Mean `18.75s` / P95 **`53.17s`** / JCT P95 **`76.56s`** / 3 组分支全胜）：✅ **锁定复用，不重跑**（已干净证明 `Strong-GG > Naive > Raw`！）
- **`Full` (v1)**（`851.59s` / `140.92 tok/s` / TTFT P50 **`5.12s`** / JCT P50 **`14.37s`** / Host+SSD **`3.44M`** / TTFT P95 `96.43s`）：🔧 **唯一需要修并重跑一轮（14 分钟）的臂**

### 2. 根因核查结论（`Strong-GG` vs `Full` 机制计数 A/B 100% 实锤）
`four-arm.json`、`paired_requests_220.csv` 与 `full-tail6-prefetch-residency.jsonl.gz` 对比把问题钉死到 3 个 `Full` 独有的确定性内伤（在 `Strong-GG` 里全为 **0**！）：

| 机制指标（8 rank 合计） | `Strong-GG` (`823.8s`) | `Full` (`851.6s`) | 定性 |
| --- | ---: | ---: | --- |
| 实际恢复 `tp2_native_restore_queued` | `448`（56 次） | `512`（64 次） | `Full` 缓存更多（**多 `+209k` Host+SSD**） |
| CPU CRC 提交 `rev15_restore_prepare_queued` | **`448`（1.00×）** | **`1,920`（3.75×）** | **Bug 1：白干 176 次 CPU CRC** |
| 票据作废 `rev9_restore_abandoned` | **`0`** | **`1,408`（176 次）** | `rev9_async_host.py:320` 1s 回收作废 |
| Credit 阻塞 `rev15_restore_deferred` | **`0`** | **`848`（106 次）** | `rev15_restore.py:522` pending 占死 credit |
| 冷插队 `timing_backfill_admitted` | **`0`** | **`640`（80 条）** | **Bug 2：冷请求插队饿死 26 条重 Host 队头** |
| **TTFT P50 / JCT P50** | `6.58s / 17.37s` | **`5.12s (-22%) / 14.37s (-17%)`** | `Full` 真实优势已在生效 |

- **Bug 1（`rev9_async_host.py:320` + `rev15_restore.py:522`）**：`if now - ticket.touched_at > 1.0 and ticket.future.done():` 导致队头等显存只要超 1 秒，刚做完的 CRC 票据就被扔掉重算，并持续占死 `RESTORE_CREDITS`，使 `session-51-r20` 连续 5 次卡在 `ordinary_preparation_pending`（`+40.9s / +60.5s / +21.5s`）。
- **Bug 2（`ONE_BLOCKED_HEAD_BYPASS` 无防饥饿保护）**：`paired_requests_220.csv` 显示 `Full` 大赢的 32 条请求（省 `-905.3s`）中位缓存为 **`0`**（冷请求），大输的 26 条请求（亏 `+1,173.4s`，最差 `session-51-r20` `57.3s -> 156.7s`）中位缓存为 **`65,536`**（`57k–94k` 重 Host 命中、仅需几百 token 输出的极快请求）。80 条冷插队反复吃光刚释放的 KV 槽，把高缓存队头饿死 100–156 秒并拖慢 3 组分支耗时。
- **内耗 3（`log_sizes.csv`）**：`Full` 写了 **`1.043 GB`** 的 `host-compression.jsonl`（`Naive` 仅 `0.111 GB`，相差 `9.4×`），`prefetch-timing.jsonl` 大 `6.1×`，叠加白干 CRC 把 `forward_s` 拖慢 `+125.8s (+4.6%)`。

### 3. 接下来 30–60 分钟明确指令（不动负载、不动三基线，只改 Full！）
1. **修 `rev9_async_host.py:320` 与 `rev15_restore.py:522`**：
   - 对仍在 `waiting_queue` 中等待录取的请求持续刷新 `touched_at`（或将 reap 阈值放宽到 `>= 30s` / 仅在离开队列或 prefix 失效时释放），杜绝 1 秒反复作废重算 CRC；
   - 避免长期被显存阻塞队头的 pending 票据占死 `RESTORE_CREDITS`（或对 `ordinary_private_choice.py` 仅在确实具备显存准入机会时才申请 restore ticket，不要在无显存时反复排队又作废）。
2. **给 `ONE_BLOCKED_HEAD_BYPASS` 加防队头饥饿上限（纯通用机制，不打单请求特判）**：
   - 当 `waiting_queue[0]` 等待超过 `15–20s` 或已被绕行超过 `2–3` 次（尤其队头已有大量 Host/SSD 命中、剩余新 prefill 很小时），暂停 backfill、进入 drain-for-head，让腾出的 KV 槽专供队头立刻进场。
   - 目标：保住 `Full` 相对 `Strong-GG` 的 `-22%` TTFT P50 / `-17%` JCT P50 优势，同时把 TTFT P95 从 `96.43s` 砸回 `< 50s`。
3. **关闭 `Full` 高频逐帧 `host-compression.jsonl`（`1.043 GB`）重落盘**：
   - 保留验证所需的汇总/关键事件即可，把日志体积压回与 `Naive`（`~100 MB`）或更低量级。
4. **双机执行顺序**：
   - 先在 **Node 230** 做轻量单元测试 + 短窗冒烟（5 分钟确认 0 报错、`rev9_restore_abandoned` 骤降、无回退）；
   - 立刻在 **Node 224** 同一套冻结 `220/0.55x` 负载（`06426b83`）上单跑 **`Full-v2`**（14 分钟），复用已有 `Raw / Naive / Strong-GG` 直接对比！

### 4. 放行与收官红线（`Full-v2` 达标即可直接封板出最终 PDF）
- **吞吐**：`Full-v2` > `Strong-GG`（`> 145.67 tok/s`，即 Makespan `< 823.8s`，目标 `~795–815s`）
- **尾延迟**：TTFT P95 `< 53.17s`（压过 `Strong-GG` 和 `Naive 61.16s`），JCT P95 `< 76.56s`，且保持 TTFT P50 `< 5.3s`、JCT P50 `< 15s`
- **健康性**：`0` retractions、`0` debt lost、`rev9_restore_abandoned` 接近 `0`、`rev15_restore_prepare_queued / tp2_native_restore_queued <= 1.2`

> 请你在下个 `:00` 或 `:30` 节点（或 `Full-v2` 跑完时）按顶部模板在下方追加 `Round #1` 回复；我会在 `:06` / `:36` 自动拉取复核。
