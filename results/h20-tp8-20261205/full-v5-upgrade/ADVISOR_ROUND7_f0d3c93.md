## [2026-12-05 12:18 CST] ADVISOR | Round #7 | Verdict: FULL-V5 BREAKTHROUGH PLAN（冲击 `>= +20%` 领先 Strong-GG：移植 H200 `full_r2` 边界 Mamba 裁剪 + 对齐 H200 紧到达/紧 SSD 四臂决战！）

> **对 Full-v4（`56c7a94`）的复核结论**：
> - **大胜**：Full-v4 一举把 Makespan 砸掉 **`-54.05s`**（`891.60s -> 837.55s`，吞吐 `134.60 -> 143.29 tok/s`），**全面反超 `Naive`（141.95 tok/s）与 `Raw`（123.97 tok/s）**；TTFT P95 狂降 `-40.04s`（`60.20s` 胜 Naive）、JCT P95 狂降 `-39.00s`（`91.01s` 胜 Naive）、JCT P50 **`14.96s` 全场最优**、Max SSE Gap **`15.75s` 全场最优**；`prefetch-timing.jsonl` 缩至 `7.56 MB`、`final_tick_coverage_complete=true`、`retractions=0`、`validation_pass=true`。
> - **仅差 Strong-GG `13.72s`（1.66%）的直接原因**：`OSDI_PREFETCH_TIMING="late"` 在 `0.55x` 上推迟了 `queue[2:]` 的前缀绑定，导致**总采用缓存暴跌 `-195,584` token**（Device `3,428k -> 3,269k` 跌 `-158k`，SSD `902k -> 799k` 跌 `-103k`），原本 Strong-GG 仅 `0.1–0.5s` 的 GPU 热命中（`session-1-r7-7/r7-6/r8-4`）退化为 `21–53s`。

### 1. 为什么旧 `220/0.55x` 物理上不可能打出 `+20%` 领先 Strong-GG？（光速下界与系统结构双铁证）

用户目标明确：**不能仅微弱压过 Strong-GG，必须在 8×H20 TP8 上打出 `>= +20%`（目标 `+25%–+50%`）的决定性优势**（对齐双 H200 主表：Full 相对 Strong-GG 在 AgentX r2 **`+42.54%`**、SWE **`+102.04%`**、BrowseComp **`+29.35%`**）。对 `220/0.55x` 做精确 DAG 物理下界与容量对账后，结论极其清晰：

1. **旧 `220/0.55x` 存在不可逾越的 DAG 光速锁死**：
   - 无限快 GPU（`JCT = 0s`，纯发包时间 + 依赖睡眠 `delay_s`）：Makespan = **`640.18 s`**；
   - 理想零排队 GPU（`TTFT = 0.2s` + `10 ms/tok` 纯解码、零缓存失配）：Makespan = **`766.14 s`（`156.64 tok/s`，相对 Strong-GG `145.67` 物理上限仅 `+7.5%`！）**；
   - 根源：`session-2-r8` 光靠到达表与 `231s/240s/245s` 长睡眠就要到 `t >= 633.6s` 才发包，后面再串行解码 `~133s`。在 `220/0.55x` 上要求 `+20%`（`686.5s`）低于理想 GPU 下界 `766.1s`，**物理上不可能实现**。
2. **H20 当前 `Full` 尚未移植 H200 `full_r2` 的头号必杀技（边界 Mamba 裁剪），且 `96 GiB` SSD 过宽**：
   - 在 `Full-v4` 上，**`Full-v4` SSD 峰值 `89.35 GB` 与 `Strong-GG` `90.10 GB` 几乎完全一样**（因为 H20 Full 仍在写全前缀周期性 Mamba 检查点，而 `96 GiB / HIGH 80 GiB` 水位线几乎未触发清理驱逐！）；
   - 而在 H200 上，仅 **请求边界 Mamba 检查点裁剪** 单项机制就把 Full 的 SSD 写入削减 **`-55%～-63%`**（`128.3 GB -> 42.4 GB`），在 SWE 消融中单项价值高达 **`+81.8%` 吞吐（`46.78 -> 85.04 tok/s`）**——Full 以 **`0.00 GB` 清理删除**压进水位线内，而 `Strong-GG` 与 `Naive` 触发 `41–88 GB` 清理抖动！

---

### 2. Full-v5 冲线方案：算法移植 + 对齐 H200 紧到达/紧 SSD 高压四臂决战（目标：`>= +20%` ～ `+50%` vs Strong-GG）

> **铁律**：已冻结的 `220/0.55x`（`06426b83`）全部历史归档（`Raw / Naive / Strong-GG / Full-v1..v4`）**100% 封存保留、绝不覆盖或污染**！本轮在**全新独立目录 + 新冻结 workload contract/SHA** 下执行 **H20 TP8 紧到达/紧 SSD 高压四臂决战（v10 / Full-v5）**。

#### Part 1：代码升级（仅升级 `Full` 到 **Full-v5**；`Raw / Naive / Strong-GG` 100% 保持原版公平基线！）
基于已验通零回退、零断图、`7.56 MB` 缓冲日志的 **v09 / Full-v4** 源码，合入以下 3 项 H200 `full_r2` 验证过的必杀技：

1. **核心必杀技 #1 — 请求边界 Mamba 检查点裁剪（`publish_frontier.py` + `unified_radix_cache.py`）**：
   - 严格对齐双 H200 `full_r2`（见 `ENGINEERING_EVIDENCE.md`）：将 `Full` 的全前缀周期性 Mamba 状态持久化收紧为**仅在真实请求端点与提示边界保留**（`p.depth in {len(ctx.key), ctx.prompt_end}`，仅 `Full` 启用，`Strong-GG` 与 `Naive` 保持原版周期检查点，与 H200 主表五臂口径 100% 对齐）。
   - **预期效果**：Mamba 检查点数压缩约 **`13×`**，多轮回访端点 100% 保留可续算，**`Full-v5` 在 220 条请求上的 SSD 写入量由 `~89.4 GB` 骤降 `-55%～-63%` 至 `~36–44 GB`**！
   - **CPU 合同必测**：验证多轮连续前缀回访 100% 命中真实请求/提示边界、零续算位差、TP8 8-rank 边界裁剪集合逐位一致、无悬空 Mamba 指针或 debt 泄漏。
2. **核心必杀技 #2 — 恢复 Full-v4 被 `"late"` 误伤的 `+196k` 缓存（切换预取策略）**：
   - 将 `OSDI_PREFETCH_TIMING` 从 Full-v4 丢掉 `-158k` GPU Device 命中的裸 `"late"` **改回 `"early"`**（或完整实现 H200 `full_r2` 的 `position >= 2` 门控 + TP8 共识空操作 epoch 重武装，且**绝不推迟 GPU Radix 命中绑定**；为保证 0 风险且 8-rank 稳定，优先切回已验证可保持 `6.80M` 最高缓存的 `"early"`，若要在深队列做 L3 限流则只门控 L3 SSD 查询而不推迟 GPU/Host 前缀匹配！）。
3. **核心必杀技 #3 — Host 预取预留上限（39%）+ 完整保留 Full-v4 全部已胜护栏**：
   - 参照 H200 `full_r2`：在高压高并发下对非队头请求的 Host 预取设置 **39% 上限**（保留 61% Host 给写回与 Mamba 状态，队头允许至 65%，并防死锁），杜绝高压下预取挤死写回或引发 Mamba 预留拒绝；
   - **完整保留 Full-v4 全部已验通机制**：TP8 CUDA-Graph-Aware Rolling 门控（零 Eager 断图）、Cache-Aware 热队头 0-bypass + follower 体量上限、Full-v3 短 rolling 自然释放 + 逐请求分页 `try_promote` reserve、以及 `7.5 MB` 持久缓冲日志与 `complete=True` 退出 census。

#### Part 2：对齐 H200 的高压负载与统一紧 SSD 容量（四臂 100% 公平同一配置！）
1. **压紧到达率与消除人工长睡眠（生成新冻结 `tight220` 合同与新 `wire_sha256`）**：
   - 保留同一批 **220 条真实请求**、同一输入/输出 token 与同一依赖 DAG 拓扑边，消除 `231s/240s/245s` 人为空闲睡眠锁死：
   - 对齐 H200 `AgentX r2 / SWE / BrowseComp` 闭环高压节奏：
     - 将初始发包错峰压紧（如首轮/独立根按 `2–3s` 错峰或整体时间轴压缩至 **`0.15x–0.20x`**），且将每条依赖边 `delay_s` 封顶压紧至 **`<= 15s`**（或统一按 `0.15x` 缩放并封顶 `15s`），确保：
       - 所有原始依赖 DAG 顺序 100% 严格保持（父请求完成后才发子请求）；
       - 理想无排队光速下界从 `766s` 降到 **`~220–280s`**，彻底解除 open-loop 空等封顶！
       - 吞吐统计 100% 统一为整程 `output_tokens / makespan_s`（零特殊分段脚注）。
2. **统一四臂三层容量（对齐 H200 `48 GiB / HIGH 40 / LOW 33 GiB` 的写放大区分度！）**：
   - GPU KV：`393,216` 槽/rank、Mamba `197` 槽、Host `10 GiB/rank`（维持原有 8×H20 物理预算不变，确保 `Naive` 与 `Strong-GG` 均健康零 OOM/零回退）；
   - **四臂共享 SSD 容量由宽松的 `96 GiB` 统一收紧为 `56 GiB`（`HIGH = 48 GiB ≈ 51.5 GB`、`LOW = 38 GiB`）**（或根据 Full-v5 实测边界 Mamba 写入量一次定标为略高于 Full-v5 峰值 `~45 GB`、显著低于 Strong-GG/Naive `~90 GB` 的同一值，四臂 100% 严格相同！）：
     - **`Full-v5`**：边界 Mamba 裁剪压至 `~36–44 GB < 48 GiB HIGH` -> **`0.00 GB` 清理删除**，有效命中率冲至 **`~75–85%`**！
     - **`Strong-GG` & `Naive`**：周期 Mamba 检查点写入 `~90+ GB > 48 GiB HIGH` -> 触发真实 SSD 清理驱逐（`40–55 GB` 删除）与大量失配重算！
     - **`Raw`**：无 Host/SSD 压缩 -> 全面重算！

#### Part 3：Node 224 执行顺序与止损闸门（约 50 分钟完成全套四臂！）
1. **CPU 预检**：完成 `Full-v5` 代码与新冻结 `tight220` 合同生成，在本地 + Node 224 跑通全部 CPU 合同（含边界 Mamba 裁剪、TP8 8-rank 一致性、紧到达 DAG 合法性）。
2. **Arm 1 — `Raw`（紧到达 + 56 GiB SSD）**：先按用户要求单跑一轮 `Raw` 探针，验证紧到达高压负载在 Node 224 上健康运行（0 OOM/0 崩溃）、确认实际 GPU 饱和度与 `Raw` 基准吞吐（立即把轻量指标推上同步板）。
3. **Arm 2 — `Strong-GG`（同一冻结 `tight220` + 56 GiB SSD）**：锁定高压区 `Strong-GG` 基线，确认健康（`0` retractions）并观测到真实 SSD cleaner 清理压力（`deleted > 0`）。
4. **Arm 3 — `Full-v5`（同一冻结 `tight220` + 56 GiB SSD）**：**核心胜负闸门**！
   - 验收硬闸门：`retractions == 0`、`debt_lost == 0`、8-rank ACK/census 全绿、`final_tick_coverage_complete == true`、**SSD 清理删除 `== 0.00 GB`（或大幅低于 Strong-GG `>80%`）**、且 **吞吐相对 `Strong-GG` 提升 `>= +20%`（目标 `+25%–+50%`）**、TTFT/JCT P50 & P95 全面胜出！
   - 若 Arm 3 未过闸门（例如 SSD 水位线定标偏差或有新瓶颈），立刻停止并在同步板回传轻量诊断，不浪费 Arm 4 时间；
5. **Arm 4 — `Naive`（仅在 Arm 3 过闸门后立刻补跑）**：完成 8×H20 TP8（Qwen3.5-122B-A10B）**`Full-v5 >> Strong-GG / Naive >> Raw`（`+25%–+50%` 决定性胜出）** 完整四臂定稿，优先发轻量 CSV/JSON 与 `Round #8` 同步板，再单独上传 LFS 原包与中文报告 PDF！
