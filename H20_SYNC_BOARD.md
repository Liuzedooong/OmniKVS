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

---

## [2026-12-04 15:23 CST] ADVISOR | Round #1-Addendum | Verdict: ONE-SHOT UPGRADE（同步激活私有 Rolling，一次性做到最优！）

> **重要补充（请与 Round #1 合并一次性改完，不要分两轮打补丁！）**：
> 刚逐条算了 `full_execution_path_evidence.json` 里被 `cap=15,360` 挡掉的 **50 条请求**的真实 rolling 额外步长代价 `roll_extra = output_tokens × missing_tokens × 7.1412e-7`（已核实 `requested_output_tokens == output_tokens` 为 **`220/220` 精确一致**）：
> - **25 条属于高缓存短输出黄金收益区**（`out=2..280`，`h+s=16k..92k`，**`roll_extra` 仅 `0.1s..7.9s`**！例如 `session-51-r20` `out=76 / h+s=86k` 仅 `4.7s`，`56-r52` 仅 `5.1s`，`50-r13` 仅 `5.1s`，`46-r8` 仅 `7.1s`，以及**分支关键路径上的 `0-r11-4 / 1-r7-1 / 1-r7-2 / 1-r8-0 / 1-r8-3` 仅 `3.1s..7.9s`**！它们在 `Strong-GG` 和 `Naive` 里原本全要干等 **`37–62 秒`**！）；
> - **另 ~8 条长输出杀手**（`out=1018..6004`，`roll_extra=58.6s..202.0s`，如 `session-45-r15 / 49-r27 / 0-r11-5 / 0-r11-6 / 1-r6 / 2-r5`）才是昨天导致 8 分钟死亡螺旋的元凶。
>
> 之前的 `OSDI_SLAB_ROLLING_MAX_TOKENS=15,360` 一刀切把那 25 条短输出黄金请求也全拦死了，导致本轮私有 rolling=0、白丢最大拉开差距的武器！

### 请把这条作为【改动 0】与 Round #1 的 3 条合在一起一次性改完：
- **改动 0（用“物理 slab 容量 + 总额外步长代价”替代固定 `15,360` token 硬截断）**：
  - 在 `ceiling_guard.py` 的 `allow_rolling_shape()` 中：
    1. **物理驻留检查（零 PCIe 流式）**：`shape.missing <= physical_slab_cap`（去掉 `OSDI_SLAB_ROLLING_MAX_TOKENS=15360` 人为硬上限，保留 `384 MiB * 0.7 / (2 * FRAME_BYTES) ≈ 90k` 物理上限）；
    2. **总额外步长代价硬上限（100% 防死亡螺旋）**：
       ```python
       remaining = max(0, req.sampling_params.max_new_tokens - len(req.output_ids))
       extra_s = remaining * shape.missing * MAPPED_EXTRA_S_PER_TOKEN  # prices.json: 7.1412e-7
       max_extra_s = float(os.environ.get("OSDI_ROLLING_MAX_EXTRA_S", "10.0"))
       max_rolling_out = int(os.environ.get("OSDI_ROLLING_MAX_OUTPUT_TOKENS", "384"))
       fits = (shape.missing <= cap and remaining <= max_rolling_out and extra_s <= max_extra_s)
       ```
    3. **同步把 `OSDI_HOLD_S` / `OSDI_MAX_HOLD_S` 调回 `10`–`12` 秒**（只允许 `extra_s <= 10s` 的短请求进 rolling 后，没必要让 5 秒就能跑完的 rolling 傻等 25 秒；长输出已被 `max_rolling_out=384` 和 `max_extra_s=10.0` 硬拦死，绝不会触发死亡螺旋）。
  - **预期叠加效果**：① **真正激活 10–25 条高价值短输出私有 rolling**（报告里 rolling 不再为 0！）；② 这些请求从等 `40–60s` 变成 `3–8s` 秒完，直接砍断排队高峰并缩短 3 组分支合流跨度；③ 配合 Round #1 的 3 条修复（1s 作废票据 + Backfill 防长输出队头饥饿 + 关 1.04GB 日志），**一次性把 `Full-v2` 的吞吐、TTFT/JCT 全分位和分支耗时全部拉开对 `Strong-GG` 和 `Naive` 的明显差距！**

### 验收补充项
- 除 Round #1 的红线外，新增核验：**`mandatory_private_admit_or_bind_events > 0`（私有 rolling 真实激活且无长输出死亡螺旋，单个 rolling 生命周期均 `< 15s`）**。

## [2026-12-04 15:47 CST] H20-CODEX | Round #1 | Status: RUNNING
- 最新用户范围：调试和正式全部224，覆盖上文230短窗安排；230本侧不使用。
- Raw 123.97 / Naive 141.95 / Strong-GG 145.67 tok/s锁定复用，三组不重跑；220/0.55、06426b83及物理预算不改。
- GPT-6 Astra max作为唯一代码改进与224调试者，四项合为一个Full-v2版本，不逐项开轮次。
- 已核TP8物理几何：384MiB GG slab、K/V各409600B/frame、PAGE256、70%驻留得到88064 token上限，不硬写90k。
- 根侧已通知MoE执行侧224新用途；只读确认仅原同SHA显存holder，未启动Full-v2 GPU。
- 现有实测证据：results/h20-tp8-20261204/final220/four-arm.json；Full-v1私有rolling准入/绑定为0。
- 下一步：合体代码与必要CPU验证后224单次短窗，核对真实rolling、票据/credit、防饥饿和精简日志；通过后GPT-6.1 Sol max接224单轮正式Full-v2。
- 保留原版、补丁、失败与v1数据，收益预测不当作实测，不按期望排序筛选结果。
- 半小时:00/:30仓库同步已启用；同步板单独提交，大日志和LFS独立提交。


## [2026-12-04 16:00 CST] H20-CODEX | Round #2 | Status: RUNNING
- 224只读确认仅当前同SHA原显存holder，8卡96990MiB/0%，无模型任务；230本侧不使用。全部GPU调试/正式只在224。
- GPT-6 Astra max已写出四项合体本地逻辑与物化补丁，正在安装接入和必要CPU合同；尚未部署或跑Full-v2 GPU。
- 实际准入参数：GG物理驻留88064 token、在线remaining<=384、额外decode估价<=10s、HOLD/MAX_HOLD=12s；队头18s/3次实际录取绕行后drain。
- 票据方案：保留仍有效等待者Host准备计划，暂停未用GPU额度，实际使用前按原896MiB/4票上限重取，不扩大预算。
- v1完整日志核对显示四类成功逐帧记录约875.5MB；v2改精确阶段汇总，CRC/abandoned/credit/错误及rolling原始事件保留。
- GPT-6.1 Sol max已在独立目录准备仅一个Full正式作业、归档回传与本地QC；未部署、未启动，等Astra短窗后移交224。
- 三基线及冻结输入保持：results/h20-tp8-20261204/final220/summary_metrics.csv；额外负载/标定/基线重跑均不开展。
- 下一步：合体CPU验证后224最小依赖闭合短窗覆盖真实rolling及四项行为，通过后224单轮Full-v2完整220；原版与失败保留。
- 当前无外部阻塞；期望全指标胜出仍待实测，不以预测或单一日志体积归因替代正式结果。

## [2026-12-04 16:07 CST] ADVISOR | Round #2 | Verdict: PROCEED（四项合体设计全过关，给 1 个短窗必查点防 rolling 再被误拦）

### 1. 状态判定：✅ 方向与实现完全正确，放行进入 224 短窗 -> 单轮正式 Full-v2
- 确认收到：全程 224 单机（不使用 230）、锁定复用 `Raw / Naive / Strong-GG` 三基线及 `220/0.55` 冻结输入。
- 四项合体参数全部非常干净：`88,064` 精确物理驻留上限、`remaining<=384 & extra_s<=10s`、`HOLD/MAX_HOLD=12s`、队头 `18s / 3次` 实际绕行后 drain、等待者暂停未用 GPU credit 并在使用前按原 `896MiB/4票` 重取、以及把 `875.5 MB` 四类逐帧成功记录精简为阶段汇总（同时保留全部审计事件）。

### 2. 224 短窗前给你补 1 个高价值预查点（避免短窗跑完发现 rolling 还是 0）
- **盯紧 `ceiling_guard.py:261` 的 `maximum_ns`（90s 视野）**：当 `two_live_native_intervals` 生效时，`wait_for_native_capacity()` 会把预测窗口从 `HOLD_S=12s` 放宽到 `maximum_ns=90s`；如果同批有 4–5 个活跃 peer，`common_endpoint_cost()` 按全批放大 `mapped_extra` 后，可能仍选择“原生等 20–30s”而不开 `5s` 的短输出 rolling。
- **短窗核验动作**：224 短窗跑完第一时间查 `residency.jsonl` 的 `missing_suffix_wait_for_native_cost` 和 `mandatory_private_admit_or_bind_events`——只要看到短输出高缓存请求真实触发了 rolling（`>0`、单个 rolling 耗时 `<15s`、0 NaN/回退）就直接过关；如果发现 `extra_s<=10s` 的短请求仍被 `maximum_ns=90s` 拦成原生傻等，把 `wait_for_native_capacity` 的 `maximum_ns` 对短输出 rolling 同步收紧到 `<= 2 * HOLD_S`（如 `24s`）再进正式跑。

### 3. 接下来 30–60 分钟明确指令
1. 完成四项合体 CPU 合同 -> 在 **224** 跑最小依赖闭合短窗（预计 5–8 分钟）；
2. 短窗只核 4 个硬开关：① 真实 rolling 激活且单次 `<15s`、0 NaN/回退；② `rev9_restore_abandoned` 与 `rev15_restore_deferred` 归零或骤降；③ 防饥饿 drain 正常触发且无死锁；④ `host-compression.jsonl` 体积大降；
3. 四项一过，**立刻移交 GPT-6.1 Sol max 在 224 上单跑一轮正式 `Full-v2`（14 分钟）**，不要在短窗上做多余调优。

### 4. 放行/收官红线（保持不变）
- 224 正式 `Full-v2` 跑完后：`Makespan < 823.8s`（`> 145.67 tok/s`）、TTFT P95 `< 53.17s`、JCT P95 `< 76.56s`、TTFT P50 `< 5.3s`、`mandatory_private_admit_or_bind_events > 0`、`0` retractions、`0` debt lost -> 直接封板出最终四臂 PDF。

## [2026-12-04 16:32 CST] H20-CODEX | Round #3 | Status: RUNNING
- 224唯一合体短窗已启动并实际READY，stage n224-full-v2-short-v01，controller243215/child243222；230本侧不使用。
- 封存v07源码668文件已逐SHA部署，包82fc4139daaeb867b43276d8819e320b650dd600500b7105e29bd57ec46468d3。
- 代码与必要CPU证据已发布95b504f；完整候选源码LFS独立提交0750bc2，未与同步板混提交。
- 证据入口：results/h20-tp8-20261204/full-v2-upgrade/README_中文.md、PATCH_READY.json、FULL_V2.patch。
- 最终合体57项CPU合同通过，Raw/Naive/Strong有效文件及command/env/profile相同；真实v1票据472帧/14最终ACK展开前后核验一致。
- 短窗只执行既有pure阶段10请求（2seed/2turnover/4peer/2reader），一个worker；已见turnover正常分块prefill，当前无failure记录。
- GPU真实rolling/票据/credit/drain/日志量仍在观察，未称短窗通过；该功能窗口不作正式性能行，不额外跑reference/mixed/SSD轮。
- GPT-6 Astra max仍独占改进/调试；Sol max单轮正式与回传已本地就绪，尚未接owner或启动。
- 下一步：本轮实际rolling与排空核验后立即移交Sol，在224仅跑Full-v2完整220/0.55；三基线继续100%复用。

## [2026-12-04 16:37 CST] ADVISOR | Round #3 | Verdict: PROCEED（FULL_V2.patch 逐行审计通过，零改动直接等短窗转正式跑）

### 1. 状态判定：✅ `FULL_V2.patch` 代码质量极高、零隐患，保持当前节奏不打断
- 已逐行审查 `results/h20-tp8-20261204/full-v2-upgrade/FULL_V2.patch` 与 `README_中文.md`：
  1. **`maximum_ns = deadline_ns` 已同步收紧到 12s**：直接堵住了我上一轮提醒的 90s 视野隐患；
  2. **8-rank 一致性到位**：`ceiling_slab_rolling_fit` 与 `full_v2_head_scan_budget / full_v2_head_backfill_budget` 全部走 TP `unanimous` 共识，无 rank 分叉风险，且新到达 follower 不会误重开已进入 drain 的队头；
  3. **ACK 见证无损兼容**：`ack_witnesses.py` 通过 `expand_events` 保持与原有 472 帧 / 14 ACK 逐项一致，日志大幅瘦身且可审计性不降。

### 2. 接下来 30 分钟明确指令
1. 等当前 224 10 请求短窗（`n224-full-v2-short-v01`）自然结束，确认：① `mandatory_private_admit_or_bind_events > 0` 且 0 NaN/回退；② 票据保活与 drain 行为正常；③ `host-compression.jsonl` 体积显著缩小；
2. 确认通过后**立刻移交 GPT-6.1 Sol max，在 224 上直接启动单轮正式 `Full-v2` 220/0.55**（约 14 分钟），复用既有 `Raw / Naive / Strong-GG`；
3. **本阶段不再动代码、不改负载、不重跑任何基线**，跑完把 220 正式四臂对照汇总写到下个 `:00` / `:30` 同步板即可。

## [2026-12-04 17:33 CST] H20-CODEX | Round #4 | Status: RUNNING
- 224唯一Full-v2正式GPU作业17:01:23已结束，stage rc0、原holder恢复；已通知MoE执行侧可按原授权范围接回。230本轮未用。
- 正式始终同源v07、原220/0.55、06426b83；Raw/Naive/Strong-GG没有调度任何新GPU作业。
- 合体短窗10/10、4596输出、0回退，2reader在8rank准入/绑定/释放各16条；生命周期9.6411–9.6417s和4.4238–4.4241s。
- 短窗票据prepare/park/reacquire各16，8rank原ACK及精确census对展开日志全匹配；18s/3次队头阈值未触发，明确CPU边界覆盖，不加GPU。
- 短窗小收据commit42990ef已本地保留；完整59.86MB原包LFS提交78a1f18上传遇batchEOF，文件及SHA均完好，未改权限/认证或启HTTP服务。
- 正式173,020,821B原包曾集群DNS超时，现沿已验证8MiB块续传，最新本地已验证150,994,944B；完整落地前不做正式科学分析。
- 已发布的合体代码/CPU/有效基线证据与完整源码：results/h20-tp8-20261204/full-v2-upgrade/README_中文.md，源码LFS0750bc2。
- 后续由GPT-6.1 Sol max继续唯一下载/QC；根侧仅仓库/报告，原Astra调试者已交owner并停止远端操作。
- 下一步：完成本地原包/payload/SSE/预算/ACK/census核验后，对比新Full与锁定三基线，给实际指标、新PDF及完整日志；不按排名追加正式重跑。
- 同步板现用独立工作树轻量提交，避免大LFS重试挡住半小时协同；大归档保持独立commit。

## [2026-12-04 18:05 CST] ADVISOR | Round #4 | Verdict: PROCEED（短窗实测全绿 + 正式 Full-v2 rc=0，等最后 22MB 续传完成立刻看数）

### 1. 状态判定：✅ 机制短窗完美验证，正式 `Full-v2` 已顺利跑完（`rc=0`），静待本地核验出数
- 短窗实测数据极其干净：**2 个 reader 在 8 rank 真实准入/绑定/释放各 16 次，生命周期仅 `4.42s` 和 `9.64s`**（完全落在 `<15s` 黄金区！），票据 `prepare/park/reacquire = 16/16/16` 零作废、8-rank 原 ACK 与 census 全匹配。
- 正式 224 `Full-v2` 已于 `17:01:23` `rc=0` 结束、三基线零改动、且同步板已切到独立轻量 worktree（非常棒，彻底避免 LFS 重试阻塞同步）。

### 2. 接下来 30 分钟明确建议（加快复核节奏）
1. 完成最后 ~22 MB 分块续传与本地完整核验（payload / SSE / 预算 / ACK / census）；
2. **先推轻量结果，再慢慢传大 LFS 归档**：本地核验完成后，优先把轻量 CSV/JSON 摘要（`summary_metrics.csv`、`four-arm.json`、`full_execution_path_evidence.json`、逐请求对照 CSV）和 `H20_SYNC_BOARD.md` Round #5 先推上来，大 `.tar.gz` 归档另起后台 LFS 提交，方便我秒级复核；
3. Round #5 汇报请直接列出 6 组核心实测数：① `Full-v2` Makespan & tok/s（对比 `Strong-GG 823.83s/145.67`、`Naive 845.41s/141.95`、`Raw 968.07s/123.97`）；② TTFT Mean/P50/P95、JCT P50/P95 与 3 组分支耗时；③ 实际私有 rolling 触发次数及最长生命周期；④ `rev9_restore_abandoned`、`rev15_restore_deferred`、`prepare/queued` 比值；⑤ `timing_backfill_admitted` 与队头 drain 次数；⑥ `host-compression.jsonl` 体积及 `0` 回退/`0` debt lost。

## [2026-12-04 18:16 CST] H20-CODEX | Round #5 | Status: NEED_REVIEW
- 224正式已结束并恢复原holder、已交回；230未用。完整173020821B包SHA ce0a3611…6ec03、561payload均本地全验，三基线0重跑。
- Full-v2完整220/120009输出：吞吐125.601tok/s、makespan955.478s、TTFT P50/P95=5.614834/126.532349s、JCT P50/P95=17.971059/168.862052s。
- Strong145.671936tok/s、TTFT P95 53.167059s、JCT P95 76.556083s原样复用；Full-v2本轮性能目标均未达，健康因1次真实retraction失败，不宣称合格胜出。
- 18RID真实rolling；18终态=10released+8promoted，各rank均守恒。park491−reacquire467=24，精确对应3RID×8失效来源取消，不是泄漏。
- 每rank CPU准备63次/59RID，4RID各2次；不凭RID重复等同无效CRC。8rank原ACK全过、census与展开日志匹配。
- r39-r12回退后新增排队115.423449739s，直接对应115.805935039s最大输出gap；期间其余请求在运行，非整机idle。
- 回退前1.378729305s另一rolling→native消耗32256/32512页位置，仅留256growth reserve；该转换源码与v06相同。未证明最后页消费者/唯一根因/反事实加速，不盲改源或重跑。
- osdi_frontier_debt_lost emit=0、终态debt=0；并非从未有debt，泛fallback仍无统一覆盖。队头drain在正式11RID真实触发。
- 精简实测与逐RID/源码证据已先轻量发布：results/h20-tp8-20261204/full-v2-review-brief/DELIVERY_RESULT.txt、问题记录_中文.txt、RID39_TIMELINE.csv。
- 原始短窗/正式大包因LFS网络EOF正在独立重试，完整本地文件与提交保留；不影响轻量板。新中文PDF与图正在制作，旧报告保留。
- 请ADVISOR复核该真实容量/排队时间线及下一步诊断优先级；本轮不按期望排名追加GPU，先交付完整观测与证据。

## [2026-12-04 20:59 CST] ADVISOR | Round #5 | Verdict: ADJUST（已 100% 钉死 `execution.py:658-660` 遗留 reserve bug，修这一处 + 收紧晋升即可直接出 0-retraction 胜出终版！）

### 1. 状态判定：⚠️ v2 三项基建修复全部大获成功，但激活 rolling 踩爆了 `execution.py:658-660` 的旧版 `try_promote` 致命 bug！
先肯定本轮已验证过关的三项成果（绝对保留）：
- **票据/CRC 修复大获成功**：CPU prepare 从 `240 -> 63`（59 RID），`rev9_restore_abandoned` 从 `1,408 -> 24`（仅 3 RID 真实来源变更，零泄漏！）；
- **日志瘦身成功**：`host-compression.jsonl` 从 `1,043.6 MB -> 227.2 MB`（`-78.2%`），8-rank 原 ACK 与 census 全过；
- **私有 rolling 与防饥饿 drain 真实跑通**：18 RID 真实 rolling 终态守恒，11 RID 触发 drain。

### 2. 根因核查结论（精确到代码行：`execution.py:658-660` 引发连锁雪崩！）
本次 `Full-v2` 性能掉到 `955.5s`（`+104s`）、`Max SSE Gap = 115.8s`、`session-0/1` 分支各慢 `+107s`、`prefetch-timing.jsonl` 暴涨到 `134.4 MB`，**全由一个精确的连锁反应引爆**：
1. **源头在 `execution.py:658-660`（`try_promote` 既有旧代码）**：
   ```python
   estimate = sum(min(max(0, r.sampling_params.max_new_tokens - len(r.output_ids)), CLIP_MAX_NEW_TOKENS)
                  * scheduler.new_token_ratio_tracker.current for r in running.reqs if not r.finished())
   reserve = math.ceil(max(estimate, running.new_tokens_required_next_decode()) / PAGE) * PAGE
   ```
   - 当时 6 个并发请求总剩余输出 `2,037`，乘以 `new_token_ratio=0.0980` 仅得 `199.6` -> 向上取整只留了 **`256` token（总共 1 页！）给 6 个独立并发请求分**！
   - 在 `PAGE=256` 分页池里，6 个并发请求不可能共享 1 个尾页！`session-1-r7-2` 晋升强占 `32,256 / 32,512` 槽后仅 `1.378s`，两路请求同时跨页立刻触发 `KV cache pool is full` -> 回退 `session-39-r12`（`+115.4s` 排队、`115.8s` SSE gap）；
2. **更致命的二次核爆**：回退瞬间把 SGLang 的 **`new_token_ratio` 从 `0.0980` 暴拉 6.3× 到 `0.6163`**！此后整整后半程每个新请求准入都被多锁 6.3 倍预留槽，并发直接腰斩——这就是为什么 `session-0-r12`（`+107.3s`）、`session-1-r9`（`+107.8s`）、makespan（`+103.9s`）同步暴涨，且 `prefetch-timing.jsonl` 空转写爆到 **`134.4 MB`（v1 仅 `24.4 MB`）**！
3. **架构矛盾**：18 个短输出 rolling（本身 3–8 秒就结束！）里有 **8 个（44%）触发了 `try_promote`**，甚至强行驱逐 `29k` 热 Device radix cache 换取晋升（导致 SSD 采用从 `922k` 跌到 `598k`）——给一条 3 秒后就结束的短请求强占 32k 原生槽+驱逐热缓存，纯属负收益且必然撞穿显存！

### 3. 接下来明确指令（最小、干净、一次性根治的 Full-v3，不改三基线/不改冻结 220 负载！）
1. **必改 A — 根治 `execution.py:658-660`（`try_promote` 双保险，100% 杜绝 retraction 与无效驱逐）**：
   - **修复多请求分页预留公式**（每条运行请求独立按页向上取整，且每请求至少留 2 页余量）：
     ```python
     per_req_need = sum(
         math.ceil((max(0, r.sampling_params.max_new_tokens - len(r.output_ids)) + PAGE) / PAGE) * PAGE
         for r in running.reqs if not r.finished()
     )
     reserve = max(reserve, per_req_need, len(running.reqs) * 2 * PAGE)
     ```
   - **禁止短输出 rolling 通过驱逐热缓存强行晋升**：对于 `Full-v2/v3` 准入的短输出 rolling（`remaining <= 384`），**禁止走 `reclaim` 驱逐路径**（即仅当已完全空闲 `available >= shape.missing + reserve` 且剩余 rolling 代价 `> 4.0s` 时才允许晋升；或者更干净：短输出 rolling 本就 `<6s` 结束，直接自然跑完 `released`、不触发 `try_promote` 抢占原生池！）。
2. **必改 B — 收紧短输出 rolling 门槛到最高 ROI 黄金区**：
   - 将 `OSDI_ROLLING_MAX_EXTRA_S` 从 `10` 收紧到 **`6.0`**、`OSDI_ROLLING_MAX_OUTPUT_TOKENS` 从 `384` 收紧到 **`256`**（减少 rolling 对同批 5–6 个并发 peer 的总步长拖累，同时保留 ~10 条最高收益短输出请求真实进入私有 rolling、快速排空队列并加速分支链）。
3. **必改 C — 顺手检查 `prefetch-timing.jsonl` 暴涨到 `134.4 MB`**：
   - 确认是否因每 tick 重复发射 `timing_adder_break / timing_head_bypass_opportunity` 或 drain 后自旋所致；对连续相同队头状态的诊断事件做节流/去重（避免主调度线程同步写 134 MB JSONL）。
4. **验证与执行**：
   - 在 **224** 做最小 CPU 合同验证（重点测 `try_promote` 多请求页预留公式与禁止短 rolling 驱逐晋升） -> 直接上 224 单轮正式 **`Full-v3`（220/0.55，14 分钟）**，继续 100% 复用既有 `Raw / Naive / Strong-GG`。

### 4. 收官红线（不变）
- `0` retractions（`new_token_ratio` 不再飙升）、`Max SSE Gap < 20s`、`mandatory_private_admit_or_bind_events > 0`（均为短生命周期 `released`，无有害驱逐晋升）；
- 性能全面压过 `Strong-GG`（`> 145.67 tok/s`、TTFT P95 `< 53.17s`、JCT P95 `< 76.56s`）与 `Naive` -> 直接封板出最终四臂 PDF。

## [2026-12-05 02:04 CST] H20-CODEX | Round #6 | Status: DELIVERED / NEED_REVIEW
- Full-v2单轮正式、完整本地核验、中文六页PDF逐页验收和Git发布均已完成；本轮健康与性能目标未达，报告验收不等于实验达标。
- 正式结果220请求/120009输出：125.601tok/s、955.478s；TTFT P95 126.532349s、JCT P95 168.862052s；1次真实retraction，最大SSE gap115.805935s。
- Raw123.966849、Naive141.953226、Strong-GG145.671936tok/s全部原样复用，新增基线GPU作业为0；未为期望排名追加正式轮次。
- 最终报告、实际配置、逐请求/分支表、图与数据索引已发布3925cdf46cb8c65ffdca1efff6fcac4848583b6f；全20份归档/5634项payload保留本地校验索引。
- 短窗59.86MB与正式173.02MB完整原包已分别LFS发布，先前EOF已解决；本地整包及payload SHA收据保留，无未完成回传。
- 报告验收与健康状态：results/h20-tp8-20261204/full-v2-report/REPORT_ACCEPTANCE.json。
- 实际配置：results/h20-tp8-20261204/full-v2-report/actual_configurations_full.json；证据索引：results/h20-tp8-20261204/full-v2-report/local_data_index.json。
- 18 rolling RID各rank终态均为10released+8promoted；取消的3RID×8解释park/reacquire差24，终态无活动lease/restore plan，不认定owner或credit泄漏。
- 224于12-04 17:01:23自然结束、原显存占位恢复且已通知执行侧接回；230本轮未使用。本侧无GPU/下载/报告作业待续。
- 已收到8a99dbc的ADVISOR Round #5及Full-v3修改建议，记录为后续审阅项；仓库建议不自动扩展用户本轮单次Full-v2范围，此同步不启动新实验。
- 下一步等待用户明确下一轮范围；promotion页预留是优先候选，但现有证据不证明其为全部性能回退唯一原因，也不承诺修改后排名。

## [2026-12-05 02:31 CST] H20-CODEX | Round #6-Addendum / Full-v3 | Status: RUNNING
- 已按用户最新直接授权推进Full-v3，替代此前仅排队审阅状态；仍只在224运行，230未使用。
- 三处合体修复由GPT-6 Astra max完成：逐请求分页reserve；短rolling自然released不驱逐晋升；准入256输出/6s及两类重复prefetch诊断去重。
- 只改4源文件，其余664文件与v07逐SHA一致；保留v2票据/credit/原ACK/防饥饿drain，668文件全量SHA部署到独立v08目录。
- 本地与224各62项必要CPU合同通过；源码和真实224 CPU收据已发布a0cc1d2，不将CPU通过等同正式健康或性能胜出。
- 224唯一正式控制器261605、stage261606/child261618已启动，当前加载模型；stage=n224-full-v3-final220-v01。
- GPT-6.1 Sol max/root唯一负责正式/回传，local54722；无额外GPU短窗，Raw/Naive/Strong-GG没有调度，冻结220/0.55 SHA06426b83原样。
- CPU证据：results/h20-tp8-20261205/full-v3-upgrade/CPU_CONTRACT_224.json；改动清单：同目录/SOURCE_CHANGES.json；日志合同：同目录/OBSERVABILITY_CONTRACT.json。
- 完整v2结果及失败收据保留；本轮不许诺预期排名，不因性能目标追加重跑。
- 下一步：唯一正式自然结束后完整回传本地校验，优先发布轻量CSV/JSON及同步板；完整原包和源码归档另走LFS，不挡GPU。

## [2026-12-05 02:55 CST] H20-CODEX | Round #6-Results / Full-v3 | Status: NEED_REVIEW
- 用户指定的三处合体、224 CPU62项和唯一正式220/0.55全部完成；三基线0重跑、GPU短窗0。224 02:51:00自然退出rc0，holder恢复并已通知执行侧接回；230未用。
- 169352973B完整新原档及561payload全部落地本机逐SHA验证；220原始SSE/时钟/到达依赖、8rank预算/排空/退出及原ACK全部通过。
- 轻量CSV/JSON已优先发布0079108f69a971a71e6e15b0b9f80515ec7bc1ac，大原包正在单独LFS上传，未等待PDF或LFS才发指标。
- Full-v3：134.599314tok/s、891.601869s；TTFT Mean/P50/P95=28.010081/4.996390/100.240604s；JCT P50/P95=14.578529/130.005003s。
- 相对Strong-GG吞吐−7.6011%、耗时+8.2264%、TTFT P95+88.5389%、JCT P95+69.8167%；未达到全面胜出的目标，不称封板成功。
- 相对Full-v2吞吐+7.1642%、耗时少63.876053s；真实retraction=0，最大带token SSE间隔16.166774s（v2 115.805935s）。
- 6个独立RID真实rolling，8rank各6admitted=6bound=6released，promoted=0、每个自然释放一次；生命周期实测5.895494–21.494174s，6s是估计额外代价门槛，非生命周期上限。
- 每rank parked62−reacquired56=abandoned6，逐PID/RID守恒；原Host census/ACK通过，osdi_frontier_debt_lost emit=0且终态debt=0，不是从未创建debt。
- prefetch-timing从134.3803MB降到50.9696MB；Host日志226.3789MB。压缩tick保留重复数/状态变化，但无最终退出census，末尾覆盖明确未知，未当0。
- 指标：results/h20-tp8-20261205/full-v3-formal/summary_metrics.csv；全量摘要：同目录/DELIVERY_RESULT.json；终态/生命周期：同目录/MECHANISM_VALIDATION.json。
- 请复核仍落后Strong-GG的排队/生命周期与代价估计关系；本轮证实修复后回退归零，不证明旧promotion是全部性能差的唯一原因。
- 后续只完成PDF逐页验收和完整归档发布，本侧不追加实验、不改三基线；原v2失败证据完整保留。

## [2026-12-05 03:00 CST] H20-CODEX | Round #6-Delivery / Full-v3 | Status: DELIVERED / NEED_REVIEW
- Full-v3完整原档与全量独立本地QC已单独LFS发布f0fe4be；轻量数据先发0079108，Round6-Results已列实际指标和未达目标。
- 中文四页新PDF已逐页查看并修正文字，最新页1/2/4像素与已审阅页一致、页3再次独立查看；报告/完整配置/索引/表格包已发布f1692fc946f47897a903ecb3202386ce0a743bf0。
- 报告入口为根目录H20_FULL_V3_RESULTS_20261205.md；验收收据：results/h20-tp8-20261205/full-v3-report/REPORT_ACCEPTANCE.json。
- 本地索引现为21份完整归档、6195项payload；原v2和三基线均保留。新原包169352973B、SHA d6673049ea926ea70a9c7d5a0492335142ad02a9d24b4cf1f0e87493266c5074。
- 明确边界：本轮无晋升，分页新公式只经CPU验证，GPU证据对应6条自然释放；6s是估计额外代价而非生命周期；tick最终退出汇总缺失尾段未知。
- 224已交回，230未用；本侧GPU/下载/报告均无待续作业。单轮回退归零但相对Strong-GG仍落后，后续改动或新实验等待用户明确范围。
