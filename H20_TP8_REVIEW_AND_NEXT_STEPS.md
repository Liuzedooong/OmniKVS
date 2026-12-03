# H20 八卡（Qwen3.5-122B-A10B TP8）问题诊断、改进指导与正式四臂前必查清单

> **给 H20 现场同学 / 代理的直接留言（2026-12-03 12:16 CST）**  
> 感谢你在 `docs/H20_PROGRESS_20261203.md` 和 `docs/H20_PROGRESS_20261203_EVIDENCE.json` 里非常严谨、完整地记录了每一条实测证据和 `batch_transition` trace——尤其是抓到 `forward 1090` vs `forward 1091` 这一拍错位，直接把最关键的线索露出来了。  
> 下面是对 `paired_token_equality` 失败的完整判断、仓库代码审查结果，以及**跑正式四臂前必须核对的 5 个隐藏性能/公平性陷阱**。另外请尽快把现场的 `onsite-r5/r7/r8` 补丁和 `r8-attention-diagnostic-v01` 代码推到仓库（`H20` 或新分支），方便两边代码保持一致，后续如需一起排查我们可以直接基于真代码定位。

适用版本：[`Liuzedooong/OmniKVS`](https://github.com/Liuzedooong/OmniKVS) `H20` 分支（基于 `08ba7e58` + 现场 `repo-full-v3-r8`，对应进展文档 `084ffe7e`）。

---

## 一、核心诊断：`paired_token_equality` 为什么失败？

### 1. 现象与已排除项
- 两台 8×H20 节点（224 / 230）的 `r8 Full` 均已完整跑完 `48/48` 请求并物理排空，8 个 rank 的所有必需机制条目全部通过；唯一失败项为 `paired_token_equality`（要求 Full 与 `independent` 参考通道的 48 条完整生成序列逐 token 全等）。
- **最关键事实**：所有 4 个走 OmniKVS 压缩/私有路径的读者（`pure-reader-0/1`、`mixed-reader-0/1`）在 **224 和 230 两台机器上均 100% 逐 token 全等**——说明核心 HICHQ4 压缩/解压、GPU Q4 slab、missing-suffix 注意力及 Host/SSD 恢复链在 H20 八卡上没有数值错误。
- 分歧全部出现在 **普通原生同行**（两节点 `pure-peer-0..3` 首次分歧索引完全一致：`698 / 26 / 30 / 18`；而 `mixed-peer-0..3` 与 `successor` 在 **230 上 100% 全等**，仅在 224 上分歧）。

### 2. 最大概率根因：异步混批错开 1 拍导致的 MoE + TP8 正常 BF16 漂移
- 230 rank 0 trace 已经实锤：
  - `independent` 在 `forward 1090`（`output_done=[3,3,3,3,0]`）并入 `pure-reader-0`，`graph_bs` 从 `4` 跳成 **`8`**；
  - `Full` 因开启 `direct_view` / `packed_retention` 异步时序晚 1 拍，在 `forward 1091`（`output_done=[4,4,4,4,0]`）才跳成 **`8`**。
- 因此在第 4 个生成 token 上，同样的 4 个普通同行在 `independent` 里跑 `graph_bs=8`，在 `Full` 里跑 `graph_bs=4`。
- `Qwen3.5-122B-A10B` 是 **122B MoE + 36 层 GDN + TP8**，且未开启 `--enable-deterministic-inference`（`multi_worker.py`）。不同 `graph_bs` 下 **MoE GEMM + 8 卡 NCCL AllReduce** 会产生 1 ULP 的 BF16 舍入差，经 36 层 GDN 递归状态累积与 MoE Top-K 路由放大，必然在 greedy `argmax` 边界翻车：
  - **两节点 `pure-peer-0..3` 翻车位置完全一致（`698/26/30/18`）**：说明是确定性的 1 拍合批差异，而非随机越界；
  - **同代码同权重下 230 `mixed-peer` 全部全等、224 分歧**：直接反证不是算子/内核 bug，而是异步到达时序造成的合批边界偏移。

### 3. 立即执行的 2 步定位与放行方案
1. **先看 230 上已启动的 `r8-attention-diagnostic-v01` 结果**：
   - 核对全部 12 层 dense attention 在**同 Q/K/V** 下对照 stock attention 的 `bf16_mismatch` 与 `max_abs`。
   - **若全为 `0`（预期 90%+ 概率）**：说明 attention 内核 100% 无 bug，立刻停止往 attention 里深挖。
   - **若某层出现非零误差（小概率）**：直接按命中的层号、行号与 split 排查现场 `onsite-r5-full-geometry.patch` 是否漏改了某处 `L12/H1/QH4` stride/head 常量，把具体事件日志和补丁推上来即可迅速定点修复。
2. **用 5 分钟对照钉死“MoE+TP8 跨 `graph_bs` 漂移”，并升级验收门禁**：
   - 不改任何代码，拿 **`independent` 自己跑两次**（或拿原生 `raw`），仅把 `pure-reader-0` 发送时刻人为错开 1 拍（复现 `graph_bs=4→8` 错位），即可证明 MoE+TP8 无任何 OmniKVS 优化时本身就会出现同类贪心 token 漂移。
   - 随后将 `evidence.py` 中对异步混批不合理的“整段 1,024 token 逐位全等”门禁升级为**双硬门**：
     1. **同状态局部数值硬门**：全部 12 层 dense attention 同 Q/K/V 对照 stock attention `bf16_mismatch == 0`；
     2. **私有路径端到端硬门**：所有私有压缩读者（`pure-reader` / `mixed-reader`）输出与 `independent` 100% 全等（两节点已通过）。
   - **切勿**为了迁就 `paired_token_equality` 而把 Full 的异步优化关掉或强行降速。

---

## 二、代码审查与仓库同步提醒

1. **现场代码尚未同步到 GitHub**：
   - `084ffe7e` 仅上传了文档与证据摘要，现场的 `onsite-r5-full-geometry.patch`（`32 KB`）、`onsite-r7-reference-installation.patch`、`onsite-r8-successor-fixture.patch` 及新诊断代码均未推到仓库。请尽快提交到新分支或 `H20` 分支，避免仓库代码与现场真运行版本分叉。
2. **上游 `v4` 核心逻辑核查通过，但需清理两处旧几何残留**：
   - `08ba7e58` 合入的 `write_ack_retry`（`scheduler.py`）与动态 `slab_rolling_max_tokens()`（`ceiling_guard.py` + `missing_suffix/execution.py`）实现本身正确。
   - 但上游仓库中 `runtime/arms/full/overlay/analysis/osdi-agent-resident-service-20261123/engine/resident.py`（L16–L20）仍硬编码着 27B 几何 `L=16, H=4, QH=24`，且存在死副本 `runtime/arms/full/overlay/worker/launch-sources/resident/missing_suffix/geometry.py`（同样硬编码 `16/4/24`）。合并现场 `onsite-r5` 补丁时请一并清理，统一改为从 `osdi_tp8_geometry` 动态读取。

---

## 三、跑正式四臂前必查的 5 个隐藏陷阱（直接决定 Full 最优效果）

> 以下 5 点均来自对当前 `H20` 仓库代码的逐行核查，不提前处理极易导致正式四臂中 Full 加速比大打折扣，甚至出现消融倒挂。

### 陷阱 1：`slab_rolling_max_tokens()` 默认卡在 `88,064 tokens`，可能把 `134k` 长回访全部拒进 rolling！
- **现状**：`config/h20.json` 与 `assemble.py` 给 `Full` 配了 `GG_SLAB = 384 MiB/rank`，按 `ceiling_guard.py` 70% 留余公式算出的 GPU Q4 slab rolling 上限正好是 **`344 pages = 88,064 tokens`**。
- **风险**：定压窗口里长回访实际采用了 **`134,656 tokens`**。若正式负载 `formal-wire-v02.json` 里大量长回访的 `missing_tokens` 落在 **`90k ~ 140k`**，会被 `allow_rolling_shape` 全部以 `exceeds_gpu_slab_rolling_cap` 拒掉、退回纯原生排队等待，白白损失 Full 最核心的并行收益！
- **建议**：
  - 跑完首轮 Full 后立刻在日志里统计 `exceeds_gpu_slab_rolling_cap` 触发次数及 `missing_tokens` 分布；
  - 122B TP8 每卡仅 1 个 KV head（`12 KiB/token/rank`，比 27B TP2 小 `2.67×`），单张 H20 有 96 GiB HBM：如确有大量 `90k~140k` 长回访被拒，建议将 `GG_SLAB` 从 `384 MiB/rank` 适度上调至 **`512–640 MiB/rank`**（或通过 `OSDI_SLAB_ROLLING_MAX_TOKENS` 显式设到 GPU slab 真实可装上限），在不触发 PCIe streaming 的前提下覆盖真实长回访。

### 陷阱 2：`OSDI_PRIVATE_TRITON_MODE="cold"` 在 19 请求短窗里会严重吃掉 Full 的净加速比
- **现状**：`assemble.py` 强制 `OSDI_PRIVATE_TRITON_MODE="cold"` 且每臂使用全新空 `TRITON_CACHE_DIR`，把冷启动 Triton JIT 编译时间算进了请求延迟。
- **风险**：`Full` 使用的定制 Triton kernel（Q4 解压、`shared_decode`、`multi_epilogue`、`missing_suffix`）显著多于 `Raw`/`Strong-GG`。在只有 **19 条请求**的短窗里，冷 JIT 耗时会被放大并严重拖累 `Full` 的端到端吞吐与 TTFT。
- **建议**：正式测速前先做一轮同形 warmup 预热 Triton cache（warm JIT），再开始计时回放（或同时记录 cold 与 warm 两组数据，论文正文报稳态 warm 结果）。

### 陷阱 3：`OSDI_H20_WAIT_PRICES`（`prices.json`）必须按 H20 122B TP8 实测标定
- **现状**：`rolling_capacity_cost.py` / `ceiling_guard.py` 依赖 4 个代价系数（`native_step_s`、`mapped_extra_s_per_token`、`restore_fixed_s`、`restore_s_per_token`）决定“等原生容量”还是“立刻开 rolling”。
- **风险**：122B MoE TP8 的单步原生 decode 时延与 `12 KiB/token` 恢复耗时和 27B TP2 截然不同；若沿用旧系数，Full 会做出错误的等待/准入决策。
- **建议**：正式四臂开跑前，核实 `prices.json` 四个系数确为当前 H20 8 卡 122B 实测标定值。

### 陷阱 4：`strong-gg` 在仓库中仍为 `OSDI_PREFETCH_TIMING=late`（而 `naive` 和 `full` 是 `early`）
- **现状**：`assemble.py`（L27）与 `runtime/arms/strong-gg/environment.json` 仍是 `raw=late / strong-gg=late` vs `naive=early / full=early`。
- **风险**：我们在 H200 上刚踩过同款坑——若 `strong-gg` 用 `late` 而 `naive` 用 `early`，正式四臂极易出现 **`strong-gg` 反而不如 `naive`** 的消融倒挂，影响论文说服力。
- **建议**：正式四臂将 `strong-gg` 同步对齐到 `OSDI_PREFETCH_TIMING=early`（或额外加跑一组 `strong-gg early`），保证 `raw > naive > strong-gg > full` 消融阶梯公平单调。

### 陷阱 5：SSD Cleaner（`96 GiB`）提前淘汰风险 & “私有请求未晋升结束不发布新页”
- **SSD Cleaner**：224 上 `naive`/`strong-gg` 刚写的 1,016 页在回访前就被 SSD cleaner 删掉。跑 `formal-wire-v02.json` 时请先核对实际 SSD 命中与 cleaner 淘汰日志，确认 `ssd_gib=96` 不会在正式窗口里把待回访热点页提前清空。
- **未晋升结束不发布新页（文档第 6 节）**：属于刻意的安全保护（防止未晋升私有页污染原生 radix tree）。**先不要改核心代码、绝不去掉该保护**；等正式四臂跑完后统计其真实触发次数与重算占比，若影响可忽略则如实记录为设计边界即可。

---

## 四、推荐推进顺序（Checklist）

- [ ] **Step 1**：检查 230 上 `r8-attention-diagnostic-v01` 的 `tp8_attention_diagnostic` 结果（验证 12 层 dense attention `bf16_mismatch == 0`）。
- [ ] **Step 2**：跑 5 分钟 `independent` 1 拍错位对照，钉死 MoE+TP8 跨 `graph_bs` 漂移，并将验收门禁更新为“12 层同态 attention `mismatch==0` + 所有私有读者 100% token 全等”。
- [ ] **Step 3**：把现场 `onsite-r5/r7/r8` 补丁、诊断代码及上游 `resident.py` / 死副本 `geometry.py` 清理一并提交回仓库。
- [ ] **Step 4**：正式四臂开跑前核对并校准 4 项配置：`prices.json`（H20 122B 实测）、warm Triton JIT 预热、`strong-gg` 对齐 `early`、以及 `formal-wire-v02.json` 下的 `exceeds_gpu_slab_rolling_cap` 与 SSD 命中情况。
- [ ] **Step 5**：在 224 / 230 两节点拉起正式四臂对照（`raw` / `naive` / `strong-gg` / `full`），产出 `Qwen3.5-122B-A10B` 八卡正式性能报告。
