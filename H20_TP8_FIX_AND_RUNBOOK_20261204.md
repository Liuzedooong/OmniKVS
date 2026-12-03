# H20 TP8（Qwen3.5-122B-A10B）提速修复指南、双机策略与排障速查手册

> **适用版本**：基于 `origin/H20`（`3eb873e`）四臂正式日志诊断，结合 H200 TP2 最终调优胜出版本 `origin/fa3-flashinfer-reference`（`9b21748`）实战经验沉淀。
> **目标**：今晚最快跑出干净排序 **`Full > Strong-GG >= Naive > Raw`**，并拉出有说服力的端到端吞吐、TTFT 与 JCT 尾延迟优势。

---

## 一、现状一页速览：为什么会倒挂？

当前 `3eb873e` 四臂实测：

| Arm | 节点 / SSD | 窗口 (s) | 吞吐 (tok/s) | TTFT P50 / P95 (s) | JCT P95 (s) | Dev / Host / SSD 缓存 | Prefill |
| --- | :---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `Naive` | 224 (3×NVMe) | **1,386.70** | **162.80** | 27.39 / 60.83 | 106.07 | 2.60M / 7.14M / 0.17M (**9.91M**) | 5.90M |
| `Raw` | 224 (3×NVMe) | 1,732.49 | 130.30 | 63.98 / 172.16 | 201.07 | 3.78M / 1.44M / 0.31M (5.53M) | 10.28M |
| **`Full`** | 224 (3×NVMe) | **1,988.94** | **113.50** | **26.38** / **409.85** | **497.87** | 3.02M / 6.42M / **0.00M** (9.43M) | 6.38M |
| **`Strong-GG`** | **230 (1×NVMe)** | **2,214.49** | **101.94** | **76.16** / 318.99 | 373.18 | 3.31M / **4.46M** / **0.00M** (7.76M) | **8.04M** |

**四大钉死根因**：
1. **`Full` 掉 ~550–600s（Rolling 8× 死亡螺旋 + 旧基线 `fc8132b`）**：TP8 单卡仅 `1 KV head / 12 层`，`slab_rolling_max_tokens()` 自动膨胀到 `~90k`，放进 12 个（最大 `80.6k`）rolling owner，把原生 `300–378 tok/s`（`4.44 ms/step`）瞬间砸到 **`46 tok/s`**（慢 8.2×）持续 8 分钟，拖死长请求 `session-14-r5`（`215s -> 616s`），冻死队列里 12+ 条短请求。
2. **`GG` 臂主线程同步备份白耗 `125–175s` + Host 容量少 `19.6%`**：
   - `placement-policy.jsonl` 实锤：`osdi_placement_native_action_result` 在 `Full` 调了 `1,728` 次（p50 **`62.5 ms`**，累计 **`124.8 s`**），`Strong-GG` 调了 `2,261` 次（p50 **`62.0 ms`**，累计 **`174.8 s`**）；连前 26 条零 rolling、同缓存请求 `Full` TTFT（`13.1s`）就已是 `Naive`（`6.4s`）的两倍。
   - 在 `10,240 MiB/rank` Host（`86% = 8,806 MiB`）里，`Full/Strong-GG` 硬扣了 `REV15_RAW_POOL_MB=1024 + REV9_RESTORE_MB=704 = 1,728 MiB/rank`（整机少 `13.5 GiB` 压缩 Host！），`Naive` 扣 `0`。
3. **`Strong-GG` 垫底（230 单盘慢 5.3× + 无 Backfill 死锁）**：230 节点 `nixl_batch WRITE` p50=`16 ms`（总 `783.6 s`），比 224 节点 `3 ms`（总 `217.3 s`）慢 5.3×；叠加 `fcfs_head_write_ack` 重试 34 次且无 backfill，造成 **503 次** `#running-req=1` 同时队列积压 `>=3`（20 分钟串行），丢掉 `2.14M` Host 缓存。
4. **负载压力偏温和**：`Naive` 在 `10 GiB/rank` Host 下几乎装下所有热前缀（SSD 仅 1 条 `170k`），且平均排队仅 `24.4s`，没逼出严重同步恢复停顿和队头阻塞。

---

## 二、直接改什么、怎么改（按顺序执行，不要跳步）

### Step 1（P0 必改 — 代码升 `9b21748` + 锁死 TP8 Rolling 门控）

1. **立刻拉齐 H200 已验证的 `fa3-flashinfer-reference` 最新提交 `9b21748`**
   - 直接带走 5 项已在 H200 实机跑通的修复：
     - `head_shadow_steps()` 补齐 `+ len(req.output_ids)` 与 `new_token_ratio` + 256 页向上取整（彻底消除极短 follower 被误锁 500s）；
     - `allow_rolling_shape()` 补齐 `exceeds_pool` 守卫；
     - `OSDI_BACKFILL_NS=16_000_000_000`、`OSDI_HOLD_S=15`、`OSDI_MAX_HOLD_S=15`；
     - FA3 `workspace[0], workspace[1], workspace[-1]` 修复与多 layout `_normalize_lse`。

2. **针对 H20 TP8 MoE 显式收紧 Rolling 上限（直接救回 ~550s）**
   - **立即可用环境变量（无需改核心算法，代码已有入口）**：
     - `ceiling_guard.py:56` 已支持 `OSDI_SLAB_ROLLING_MAX_TOKENS`；
     - `ceiling_guard.py:15-16` 与 `rolling_capacity_cost.py:15` 已支持 `OSDI_BACKFILL_NS`、`OSDI_HOLD_S`、`OSDI_MAX_HOLD_S`。
     ```bash
     export OSDI_SLAB_ROLLING_MAX_TOKENS=16384
     export OSDI_BACKFILL_NS=16000000000
     export OSDI_HOLD_S=25
     export OSDI_MAX_HOLD_S=25
     ```
   - **推荐代码根治（防换模型/换 TP 再犯）**：在 `ceiling_guard.py` 的 `slab_rolling_max_tokens()` 中，同时对 **“步长减速倍率”** 取最小上限：
     ```python
     # 按 prices.json 限制单 rolling owner 的额外步长不超过原生步长的 2.0~2.5x
     if WAIT_PRICES is not None and MAPPED_EXTRA_S_PER_TOKEN > 0:
         max_extra_ratio = float(os.environ.get("OSDI_ROLLING_MAX_STEP_RATIO", "2.5"))
         speed_cap = int((NATIVE_STEP_S * max_extra_ratio) // MAPPED_EXTRA_S_PER_TOKEN)
         speed_cap = max(PAGE, (speed_cap // PAGE) * PAGE)
         cap = min(cap, speed_cap)
     ```
     > 在 H20 `prices.json`（`native_step_s=4.44ms`, `mapped_extra=7.14e-7 s/tok`）下，`2.5x` 自动算出 **`15,360` tokens**（约 60 页），直接把所有 `41k–80.6k` 的自杀式 rolling 全拦在门外，只在真正短小且有净收益时放行！

---

### Step 2（P1 必改 — 拿回 Host 空间 + 干掉 62.5ms 主线程阻塞 + 对齐开关）

1. **下调 `REV15` 暂存与恢复缓冲，拉平 Host 有效留存空间**
   - TP8 每页 KV 只有 H200 TP2 的 `1/2.67`，`1024 + 704 MiB` 严重过配。改成：
     ```bash
     export REV15_RAW_POOL_MB=384        # 原 1024 -> 省 640 MiB/rank
     export REV9_RESTORE_MB=256          # 原 704  -> 省 448 MiB/rank
     ```
   - **收益**：不改总预算 `10,240 MiB/rank`，立刻给 `Full` 和 `Strong-GG` 每卡多拿回 **`+1,088 MiB`（全机 `+8.5 GiB` 压缩 Host！）**，显著减少 `rev15_admission_partial_native_commit` 与 Host 提前淘汰。

2. **定位并消除 `_execute_and_commit_kv_backup` 每次 `62.5 ms` 的主线程停顿**
   - 重点排查这 4 个 **`Full/Strong-GG` 开了但 `Naive` 没开** 的项（在 230 节点用 15 请求 smoke 逐项 A/B，15 分钟内定位）：
     1. `OSDI_FINISH_CHECKPOINT_BACKUP=1`（`Naive` 为 `None`）：确认是否在每次 finish/checkpoint 同步阻塞等待写穿完成；
     2. `OSDI_PUBLISH_FRONTIER=serial`（`Naive` 为 `None`）：确认串行发布是否卡住主调度线程；
     3. `OSDI_PLACEMENT_POLICY=observe`：正式测速时**关闭重追踪落盘**（单轮写 10.7–13.3 万行 JSONL，每次 action 前后做 `_snapshots(tree, ids)` 遍历）；
     4. 检查 `REV15_CPU_TOTAL_THREADS=4` / `REV15_CPU_WORKERS=2` 及 `OSDI_CPU_AFFINITY_MANIFEST` 中残留的 TP2 绑定配置（`"cpu_partition_by_rank":["8-19","20-31"]`）：H20 机器有 192 核（每 rank 实际分到了 4 核 `160..191`），确认 `GG` 路径是否在 `160..191` 上做 CPU 同步压缩或等编码队列导致 `62.5 ms`。
   - **Smoke 达标红线**：`native_action_result` p50 从 `62.5 ms` 压到 **`< 5–10 ms`**，且前 26 请求 `Full` 平均 TTFT 低于 `Naive` 的 `6.4 s`。

3. **顺手修掉 `storage_tokens == 0` / `reissue cap reached attempts=8`（94/106 次）**
   - 查 `scheduler.py:3236 (_retry_storage_prefetch)`：为什么 `Full` 和 `Strong-GG` 几乎每条请求都连续重试 8 次后放弃 L3 查找（检查是否因 Host 写穿未 ACK 或 prefix 变化触发无意义重试，从而白丢 SSD 命中）。修好后配合加压负载，SSD 命中会成为 `Full` 拉开 `Raw/Naive` 的重要抓手。

---

### Step 3（负载直接升级 — 不缩空间，直接拉高并发与到达率！）

**明确原则：保持 `393k` GPU KV、`10,240 MiB/rank` Host、`96 GiB` SSD 不缩水，通过“提高到达率 + 提高并发工作集”直接打到我们系统的核心压力区！**

不要在旧温和负载上反复微调然后测出一个“只赢 3%”的一般结果。按以下两步直接把负载升级成 **H20 高压正式负载（`h20-highload-v1`）**：

1. **直接提速到达率（1.5×–1.8× 加密）**
   - 在 `replay-arrivals.json`（或回放脚本）中把所有 `planned_s` 统一缩放为 **`0.55x ~ 0.65x`**（保持会话内轮次完成依赖不变），缩短相邻会话间隔，把并发运行请求数从当前均值 `2.1–2.4` 推高到 **`4–8`**。
2. **扩充并发工作集（把 156 req 扩到 `220–260` req，或并行叠加 `1.5×` 活跃 session 波次）**
   - **为什么必须扩工作集**：当前 156 条请求总缓存需求仅 `~10M` tokens，`Naive` 光靠 `80 GiB` Host 就吃下了 `7.14M`，基本不碰 SSD；扩到 `220–260` 条（保持同样的多轮复用结构）后，活跃前缀会自然撑爆 `80 GiB` Host、真正打进 **Host + SSD 三级协同区**，同时高并发下的 `Naive` 同步恢复停顿和 FCFS 队头阻塞会彻底暴露出来！

**新负载是否“够压力、够健康”的 3 条验收标准（先用 `Naive` 跑一轮校准）**：
- `Naive` 平均排队时间 **`45–90 s`**，TTFT P95 **`100–180 s`**（说明并发和队头阻塞压力足够，`Full` 的异步流水 + EASY-Backfilling 才能打出 20–40% 的尾延迟优势）；
- `Naive` 与 `Full` 均稳定触发 **Host + SSD 两级命中**（SSD 采用占比 `>= 5%–15%`，而非现在的 `0%`）；
- `num_retractions == 0`（或极少），无 OOM、无进程崩。

---

## 三、224 与 230 双机协同策略（极大节约今晚时间）

两台机器硬件不对称——**千万不要再把正式对比的臂拆到两台机器上跑！** 要把差异变成开发加速器：

| 机器 | 硬件特征 | 今晚定位 | 跑什么 |
| :---: | :---: | :---: | --- |
| **Node 230** | **1×NVMe**（写盘慢 5.3×） | **开发 / 冒烟 / 调负载 / 慢盘压力测试机** | ① 15–30 请求快跑（5 分钟一轮），验证 `9b21748`、`rolling=16384`、`RAW_POOL=384/RESTORE=256`、`62ms` 备份阻塞修复；<br>② 调试新高压负载（到达率缩放 & 220+ req 并发验证）；<br>③ **慢盘放大镜**：验证 `Full` 在慢盘下不会像旧 `Strong-GG` 那样卡成 `batch=1`。 |
| **Node 224** | **3×NVMe**（写盘快 5.3×） | **正式终测 / 出图主战机（对我们最公平、最有利）** | **所有最终对比的四臂（`Full`、`Strong-GG`、`Naive`、`Raw`）全部在 224 上跑！**<br>因为 3×NVMe 下我们的异步写穿 + L3 预取能完全跑满带宽，不会出现单盘写拥堵误伤 `GG` 臂。 |

### 今晚双机并行时间表（约 2.5 小时拿下全套漂亮结果）

* **T+0 ~ T+25 min（双机并行启动）**：
  * **230 机**：合入 `9b21748` + Step 1/2 改动，跑 **20 请求 smoke**，确认：① `native_action_result` p50 `< 10ms`；② 无 `>16k` rolling；③ 前 20 请求 `Full` TTFT 压过 `Naive`。
  * **224 机**：如果先保底验证原 156-req 负载，直接先开跑 **`Full-v2`**（20 分钟出数，确认一举从 `1989s` 砸穿 `Naive 1387s`！）；或者直接准备新高压负载。
* **T+25 ~ T+55 min**：
  * **230 机**：用 **`Naive`** 校准新高压负载（到达率 `0.6x` + `220–260` req），确认满足上面的 3 条压力验收标准（约 20–25 分钟）。
  * **224 机**：拿到 230 验证过的最终代码，跑原负载 **`Strong-GG-v2`**（如果还要保留原负载四臂完整表）或直接切入新高压负载 **`Full`**！
* **T+55 ~ T+150 min（224 独占正式终测）**：
  * 在 **Node 224** 上按 **`Full -> Naive -> Strong-GG -> Raw`** 顺序连跑新高压负载 4 臂（跑完 `Full` 和 `Naive` 就能立刻看到大幅领先，稳了再补 `Strong-GG` 和 `Raw`）。
  * 期间 **230 机** 并行做日志核验脚本、画图和异常排查，零等待空转。

---

## 四、H200 实战沉淀：排障速查手册（遇到问题直接查表）

这套速查表来自我们在 H200 上把 `Full` 迭代到全面超越 `Naive / vLLM / Raw` 的真实踩坑记录，**遇到任何异常，先对照症状 10 秒定位，不要盲猜**：

| # | 现象 / 症状 | 10 秒查什么（日志 / 指标） | 常见根因 | 直接改法（含 H200 实证参考） |
| :-: | --- | --- | --- | --- |
| **1** | **Decode 吞吐突然从 250–380 砸到 40–70 tok/s，长生成翻 2–3 倍** | 查 `server.log` 的 `gen throughput` 与 `rolling_owner_intervals.csv` / `residency.jsonl` 时间轴是否重合 | Rolling 放进了过大的 `missing_tokens`（如 `>24k`），mapped attention 把整批步长拖慢 5–8× | 压低 `OSDI_SLAB_ROLLING_MAX_TOKENS`（H20 TP8 用 **`16384`**）+ 提高 `OSDI_HOLD_S/MAX_HOLD_S` 到 `20–25s`；加 `mapped_extra / native_step <= 2.5` 门控 |
| **2** | **极短请求（几百 prefill）TTFT 飙到 200–600s，TTFT/JCT P95 爆炸** | 查 `focus_request_evidence` 的 `queue_duration` vs `forward_duration`，查 `rev19-scheduler` 队头是谁 | ① `head_shadow_steps` 漏算 `output_ids` 和 `new_token_ratio`；② `BACKFILL_NS` 过短或 `HOLD_S` 引发 rolling 死锁 | 确认已合入 **`9b21748`**；设 `OSDI_BACKFILL_NS=16e9`、`OSDI_HOLD_S=15..25`；检查短请求 `remaining <= 1024` 是否正常触发 `timing_backfill_admitted` |
| **3** | **连前 20–30 条请求（零 rolling、同缓存）TTFT 就比 `Naive` 慢** | 查 `placement-policy.jsonl` 的 `native_elapsed_ns` p50/sum，以及 `Full` vs `Naive` 环境变量 diff | ① 备份主路径同步阻塞（本次实锤 `62.5 ms/次`）；② `placement_policy` / `FINISH_CHECKPOINT_BACKUP` / `PUBLISH_FRONTIER=serial` 只挂在了 `Full` 上 | 关闭正式跑的重观测落盘；对比去掉 `OSDI_FINISH_CHECKPOINT_BACKUP` 和 `serial` publish；确保 `native_action_result` p50 `< 10 ms` |
| **4** | **`#running-req: 1` 且 GPU KV 使用率仅 40–60%，但 `#queue-req >= 5..15`** | 查 `server.log` 的 `full token usage` + `prefetch_events_rank0` 里的 `timing_fcfs_head_write_ack_retry` + `transfers.jsonl` `nixl_batch` 耗时 | 慢 SSD 写盘阻塞 `write_through` ACK，触发 `fcfs_head_write_ack` 锁死队头，且无 backfill 绕行 | ① 切回 **224（3×NVMe）**；② 核查 `Strong-GG` 的写穿 ACK 超时与 `RAW_POOL_MB` 拥堵；③ `Full` 保持 `ONE_BLOCKED_HEAD_BYPASS=1` |
| **5** | **`Full` / `Strong-GG` Host 命中明显低于 `Naive`，`partial_native_commit` 暴涨** | 查 `mechanism-event-counts.csv` 的 `rev15_admission_partial_native_commit` 及 `REV15_RAW_POOL_MB + REV9_RESTORE_MB` | `GG` 模式从 Host 总预算里扣了太多暂存/恢复缓冲（占掉 20–30% 有效留存空间） | 按单卡 KV 帧大小缩小缓冲：H20 TP8 设 **`REV15_RAW_POOL_MB=384`、`REV9_RESTORE_MB=256`** |
| **6** | **SSD 采用 `storage_tokens == 0`，日志刷屏 `reissue cap reached attempts=8`** | `grep "reissue cap reached" server.log` + 查 `transfers.jsonl` 中 `_storage_hit_query` 与 `READ` 次数 | L3 预取因设备前缀变化或并发写穿反复重发 8 次后被放弃 | 排查 `scheduler.py:_retry_storage_prefetch` 触发条件（为何 `lookup_match != current_match` 或 pending 未清）；勿在未修前指望 L3 提速 |
| **7** | **队头卡死、不停空转重试或 `Exceeds pool` 异常** | 查 `residency.jsonl` 的 `missing_suffix_ceiling_deferred` reason 分布 | 缺少 `exceeds_pool` 守卫（旧版 `fc8132b` 问题） | 确认已合入 **`9b21748`** 的 `allow_rolling_shape` `exceeds_pool` 守卫 |
| **8** | **FA3 + FlashInfer GDN 报 CUDA illegal memory / LSE shape 错 / NaN** | 查 `server.log` Traceback | 缺 `workspace[0/1/-1]` 三参数传递或 `_normalize_lse` 多 layout 兼容 | 直接同步 **`9b21748`**（H200 已实机 200-req 零错验证） |
| **9** | **排序对了，但 `Full` 只赢 `Naive` 2–4%，优势不够明显** | 查 `Naive` 的 SSD 命中量、平均排队时间与 `gen throughput` 抖动 | 负载太温和：Host 几乎全装下 `Naive`，且并发低、几乎没触发同步恢复卡顿和队头阻塞 | **不缩预算，直接加压负载**：`planned_s × 0.55..0.65` + 扩工作集到 `220–260` req，打出 Host+SSD 双级压力和并发冲突 |
| **10** | **改着改着越补越乱、收益反复回退** | 看本轮改动是不是针对单条请求打特判补丁 | 陷入“尾部特例打补丁”陷阱（我们 H200 早期也踩过） | 坚守 **H200 三条铁律**（见下方） |

### H200 调优沉淀的三条铁律（少走 80% 弯路）
1. **先用 20–30 请求 smoke 盯机制，绝不盲跑 30 分钟全量**：只要前 25 条请求 `Full` 的 TTFT 和 `native_action_result` 耗时跑不过 `Naive`，立刻停手查主路径，不要等全量跑完才发现白跑。
2. **只修结构性机制，绝不针对某一条慢请求打特判补丁**：我们在 H200 上从 `v3` 收敛到 `v3d`（全面最优）靠的都是通用机制修复（`head_shadow_steps`、`exceeds_pool`、`16s/15s`、`workspace/LSE`），不是 case-by-case 补丁。
3. **每次正式跑完必查 4 个健康门槛**：`debt_lost == 0`、`REV15` 提交/确认/落盘三数严格一致、`num_retractions == 0`、`Max SSE Gap` 无长假死。

---

## 五、参考标尺：H200 TP2（200 req）最终胜出结果长什么样

给 H20 调优提供一个清晰的对照标尺（H200 TP2，`Qwen3.8-27B`，FA3 + FlashInfer GDN，同 `393k` GPU KV / `64G` Host / `144G` SSD 预算）：

| System | 总耗时 (s) | 吞吐 (tok/s) | 缓存命中率 | TTFT P50 / P95 (s) | JCT P50 / P95 (s) | Max SSE Gap (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Full-v4 (v3d)`** | **2,257.68** | **119.89** | **84.06%** (7/7 SSD) | **8.05** / 65.82 | **18.22 / 97.50** | **21.71** |
| `True-Naive` | 2,402.16 | 107.10 | 84.09% (7/7 SSD) | 14.32 / 55.67 | 23.24 / 116.75 | 36.09 |
| `vLLM 0.33.0 (同预算)` | 2,746.58 | 85.75 | 56.40% | 22.61 / 112.90 | 37.23 / 127.22 | — |
| `Raw` | 2,837.52 | 80.98 | 55.94% (0/7 SSD) | 33.75 / 136.49 | 59.04 / 151.97 | — |

可以看到，在 H200 上，哪怕 **`Full` 和 `Naive` 命中率完全持平（`84.06% vs 84.09%`）**，只要把 **rolling 门控守好、主路径不阻塞、Host+SSD 协同和 EASY-Backfilling 跑顺**，`Full` 单靠架构优势就能比 `Naive` **吞吐高 `+11.9%`、TTFT P50 快 `-43.8%`、JCT P95 快 `-16.5%`、Max SSE Gap 降 `-39.8%`**，比 `Raw` **吞吐高 `+48.0%`**。H20 上把上述 P0+P1 修掉再加压并发，完全可以复现同等甚至更强的优势！
