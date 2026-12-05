## [2026-12-05 11:00 CST] ADVISOR | Round #6 | Verdict: FULL-V4 FOUR-IN-ONE PERFORMANCE OVERHAUL（已定位全部 4 大性能根因，一次性合体翻盘！）

> **总评**：Full-v3 交付质量极高，已彻底清除 v2 的健康与回退风险（`retractions: 1 -> 0`、`Max SSE Gap: 115.81s -> 16.17s`、8-rank ACK/census 全绿、TTFT P50 **`5.00s` 全场第一**、JCT P50 **`14.58s` 全场第一**、总采用缓存 **`6.804M` 比 Strong-GG 多 `+171k`**）。
> 我们对 `per_request_metrics.csv`、`MECHANISM_VALIDATION.json`、`full-v3-replay.json.gz`、`mechanism-and-log-counters.json.gz`、`actual_configurations_full.json` 及 `Full-v1 (0 rolling)` 做了全量逐条对账，**已经把 Full-v3 落后 Strong-GG `+67.77s`（以及 Full-v1 落后 `+27.76s`）的全部 4 大大头性能瓶颈全部抓出——而且每一项都有精确到秒/毫秒的实测铁证**。
> 请按用户最新授权，**一次性合体实施 Full-v4（4 项大性能修复）**，经 224 CPU 合同验通后，在 Node 224 冻结 `220/0.55x`（`06426b83`）上跑唯一一轮 **Full-v4**（三基线 `Raw / Naive / Strong-GG` 继续 100% 锁定复用，0 重跑）。

### 1. 完整定量诊断：为什么 Full-v3 落后 Strong-GG `+67.77s`（`891.60s` vs `823.83s`）？

#### 瓶颈 #1（头号杀手，独占 `~+68.6s` 全局墙钟停滞！）：8×H20 TP8 上 `mixed_page_decode_step` 破坏全 Batch 的 CUDA Graph
- **机制事实**：`actual_configurations_full.json` 显示 `OSDI_NATIVE_DECODE_PAGE_BATCHES = "1,2"`，即 mixed/private 解码 CUDA Graph **仅对 `batch_size ∈ {1, 2}` 捕获**。
- **实测代价模型严重失真**：
  - `prices.json` 仅拟合了线性斜率 `mapped_extra_s_per_token = 7.1412e-7`，**完全缺失了 122B-A10B MoE 48 层在 TP8 下失去 CUDA Graph 退回 Python Eager 模式的巨大固定步长开销（实测 `+75–100 ms/step`）**。
  - H20 TP8 正常 CUDA-Graph 解码步长为 **`10.5–11.1 ms/step`**（`Full-v3` 在无 rolling 的 `[0,200)` 和 `[500,600)` 窗口已验证与 Strong-GG 持平甚至更快）。
  - 但 `Full-v3` 中 6 条 rolling 请求（总计 `189+124+76+120+97+145 = 751` 步，精确等于 rank0 `mixed_page_decode_step = 751`）全部撞在高峰并发（`batch_size = 6–20 > 2`）上，触发整批退回 Eager：

| Rolling RID | `input / cached` | `out` | `prices.json` 预测 | 实测生命周期 (s) | 实测均步长 (ms/tok) | 相对 CUDA Graph (10.8ms) 净增墙钟 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `session-1-r7-1` | 37,120 / 32,768 | 189 | 4.42 s | **21.49 s** | **108.9 ms** (p50 83.0) | **+19.45 s** |
| `session-50-r13` | 58,240 / 57,088 | 124 | 5.05 s | **5.90 s** | **46.6 ms** (p50 44.4) | **+4.56 s** |
| `session-51-r20` | 89,792 / 86,016 | 76 | 4.67 s | **8.92 s** | **114.3 ms** (p50 116.9) | **+8.10 s** |
| `session-63-r15` | 74,240 / 69,632 | 120 | 5.97 s | **10.61 s** | **85.6 ms** (p50 84.5) | **+9.31 s** |
| `session-55-r22` | 74,688 / 73,728 | 97 | 5.11 s | **9.62 s** | **98.1 ms** (p50 83.0) | **+8.57 s** |
| `session-68-r15` | 55,744 / 53,248 | 145 | 5.51 s | **20.16 s** | **138.0 ms** (p50 89.8) | **+18.59 s** |
| **合计 (6 条)** | — | **751 步** | ~30.7 s | **76.70 s** | **102.1 ms/step** | **`+68.58 s`（≈ `+67.77s` 总差距！）** |

- **惨烈的同批附带伤害（214 条非 rolling 同伴累计多耗 `+396.21s` 解码时间）**：
  - `session-0-r11-4`（非 rolling）：decode **p50** `11.2 ms -> 76.2 ms`（6.8× 变慢）；`session-1-r7-4`：`11.2 -> 86.8 ms`（7.7×）；`session-1-r8-1`：`10.9 -> 78.4 ms`（7.2×）；`session-57-r7`：`11.0 -> 88.1 ms`（8.0×）；
  - `session-0-r11-6`（非 rolling, 2,681 tok）：decode 净慢 **`+47.84 s`**；`session-36-r6` 净慢 **`+37.57 s`**；`session-0-r10-2` 净慢 **`+31.50 s`**；`session-1-r6` 净慢 **`+28.61 s`**；
  - `chunk_gap_p95 > 50ms` 的请求数从 Strong-GG 的 `20` 条飙升到 Full-v3 的 **`58` 条（2.9×）**；全批 76.7 秒卡死直接把 KV 槽释放推迟近 70 秒，导致 `[300, 500s)` 队列瞬间积压 `+45–55s`（`queue_s p95 = 99.93s`，`TTFT P95 = 100.24s`）。
- **分时段反证（0 rolling 窗口 Full-v3 已赢 Strong-GG）**：
  - `[0, 100s)`（18 reqs, `rolls=0`）：`F3 - SG` 均 TTFT **`-0.23s`**；
  - `[100, 200s)`（28 reqs, `rolls=0`）：`F3 - SG` 均 TTFT **`-1.95s`**、均 JCT **`-3.00s`**、均 decode gap **`-2.6ms`**；
  - `[500, 600s)`（33 reqs, `rolls=0`）：decode gap 立刻回归 `11.9 ms vs 11.6 ms`（持平）！

#### 瓶颈 #2（即使 0 rolling 仍亏 `+27.76s` 的核心原因！）：`ONE_BLOCKED_HEAD_BYPASS` 引发的 `+1,311s` 热队头饥饿（SJF 倒挂）
- **铁证（0 rolling 的 Full-v1 vs 0 rolling 的 Strong-GG 按冷/热分组）**：
  - **98 条冷请求（`cached == 0`）**：Full-v1 赢了 **`-260.7 s` TTFT**（均 `-2.66s`），因为冷请求靠 bypass 插队提前进场；
  - **122 条热缓存请求（`cached > 0`）**：Full-v1 狂输 **`+1,311.4 s` TTFT**（均 `+10.75s`，最差 `session-51-r20` `+107.1s`、`session-62-r3` `+93.6s`、`session-56-r52` `+87.0s`、`session-49-r27` `+83.3s`）！
- **为什么 v2/v3 的 `18s / 3 bypasses` 没兜住？**
  - `Full-v3` 仍放行了 **`52` 次插队**、触发了 **`13` 次 `full_v2_drain_for_head`**（这 13 个 RID 几乎精准重合 Top-20 尾延迟恶化榜单：`session-54-r14`、`session-62-r3`、`session-45-r15`、`session-53-r11`、`session-69-r142`、`session-56-r51/52`、`session-1-r6`）！
  - 根源在于：**在等待 18s 或放行 3 次绕行期间，3 个 `65k–96k` 输入 / `600–1,800` 输出的冷巨无霸已经冲进 GPU 占死 `200k–280k / 393k` KV 槽长达 40–80 秒**！等 18s 后 `drain_for_head` 再启动已经太晚，而原本 `90k` 缓存、仅需 `2 秒` 就能跑完并立刻释放 `90k` KV 槽的热队头却被活活饿死 60–115 秒！这是典型的 **逆 SJF 负和调度**。

#### 瓶颈 #3（H200 `full_r2` 已验证的 `+36.1%` 杀手锏，H20 尚未开启！）：`OSDI_PREFETCH_TIMING = "early"` 导致 `99.7%` SSD 预取废单与 Host Pin 抖动
- **铁证（`assemble.py:29` + `mechanism-and-log-counters.json.gz`）**：
  - `assemble.py:29` 仍配置 `PREFETCH["full"] = "early"`，导致排在 waiting queue 队尾（`position = 5..25`）的请求提前 30–60 秒狂发预取：
  - 每 rank **`rev15_ssd_prefetch_attempt = 910`**（8 rank 合计 7,280 次），**`rev15_ssd_prefetch_removed = 907`（99.7% 废单被撤销！）**，真正完成的仅 **`14` 次**；
  - 连带引发 **`rev15_storage_write_deferred = 1,692`**、**`osdi_backup_mamba_pressure = 1,449`**、**`tp2_native_restore_attempt = 123 vs queued = 53`（2.3× 抖动）**、以及 **`62` 张长时 parked Host-pin 票据**占压 10 GiB/rank Host 池。
  - **关键利好**：`prefetch_timing.py:135` **已原生完整实现了 TP8 同步版的 `mode == "late"`**（含 `tp_storage.unanimous(..., 'prefetch_timing_budget', ...)`、`tp_storage.uniform(..., 'prefetch_timing_inherited', ...)`，且第 229 行 `if position >= 2 and not backfill: return False` 已兼容 backfill）——无需发明新 collective，零 TP8 失步风险！

#### 瓶颈 #4（主线程热路径 Syscall 阻塞 + 尾段 census 缺失）：`prefetch_timing.py` 逐行 `open/write/close` 与高频日志
- **铁证**：
  - `prefetch_timing.py:34`（`_write_trace`）每写一条事件都在调度器热线程上执行一次同步 `os.open -> os.write -> os.close`，8 rank 写盘 `51.0 MB`（Naive 仅 `4.0 MB`，差 `12.7×`）；且仅靠 `atexit` 导致子进程退出时 `timing_tick_census` 未写最终汇总（形成尾段未知盲区）。
  - `host-compression.jsonl` 仍达 **`226.4 MB`**（Naive `111.2 MB` 的 `2.0×`），`backup_action` 均耗时 **`20.87 ms`**（`2,079` 次，累计 `43.39 s`）。

---

### 2. Full-v4 四合一精确修改方案（全通用机制、零单请求特判、不动三基线）

请将以下 **4 项改动一次性合体为 Full-v4**，先在 224 跑完 CPU 合同（含新增断言），再执行唯一一轮 Node 224 正式 220/0.55x 跑测：

#### 改动 1（P0 — 核心）：TP8 CUDA-Graph-Aware Rolling 代价门控（`full_v2_runtime.py:rolling_fit()` + 调用点 + `assemble.py`）
- 将当前各 rank lockstep 一致的 `running_bs = sum(not r.finished() for r in scheduler.running_batch.reqs)` 传入 `rolling_fit()`（若调用点尚未传 `running_bs`，直接从 `scheduler.running_batch` 读取并在 CPU 合同验证多 rank 一致性）。
- 解析 `OSDI_NATIVE_DECODE_PAGE_BATCHES`（默认 `{1, 2}`）：
  - **若 `(running_bs + 1) in graph_batches`（CUDA Graph 完好）**：沿用快路径门槛 `shape.missing <= cap and remaining <= 256 and (remaining * shape.missing * price) <= 6.0`；
  - **若 `(running_bs + 1) not in graph_batches`（会打回 Eager 破坏全批 CUDA Graph）**：
    - 计入 TP8 实测无图固定步长代价 `eager_fixed_s = float(os.environ.get("OSDI_ROLLING_EAGER_FIXED_S", "0.075"))`；
    - 计算单请求额外墙钟 `wall_extra = remaining * (eager_fixed_s + shape.missing * price)` 与**同批放大总代价** `batch_extra = wall_extra * max(1, running_bs + 1)`；
    - 仅当 `wall_extra <= OSDI_ROLLING_MAX_EAGER_WALL_S (1.5)` **且** `batch_extra <= OSDI_ROLLING_MAX_BATCH_EXTRA_S (2.5)` 时才允许 Eager Rolling；否则返回 `reason="eager_graph_break_cost"`，走原生 CUDA-Graph 恢复路径！
- **完整保留 Full-v3 保护**：短 rolling 自然释放不驱逐晋升 + 逐请求分页 `try_promote` reserve（零回退）。

#### 改动 2（P0 — 核心）：Cache-Aware 热队头零饿死保护 + Bypass Follower 体量上限（`full_v2_runtime.py` + bypass 调用点 + `assemble.py`）
- **热队头立即 Drain（消灭 `+1,311s` 热队头饥饿）**：
  - 在 `head_allows_backfill(scheduler, head, ...)` 中，如果队头 `head` 已命中显著缓存（`head_cached_tokens >= int(os.environ.get("OSDI_HEAD_HOT_CACHE_TOKENS", "16384"))`，例如 `len(head.prefix_indices) + getattr(head, "host_hit_length", 0) >= 16384` 或已持有就绪/parked 的 Host restore ticket）**且**队头不是在等慢速异步 SSD/CPU prepare I/O（即阻塞原因是等待 GPU KV 槽），**立即返回 `False` 并进入 `drain_for_head`（允许绕行次数 = 0）**！让 2 秒热请求立刻恢复、跑完、释放 `80k–94k` KV 槽！
- **收紧合法 I/O 气泡绕行参数 + 限制 Follower 体量**：
  - 将默认阈值从 `18s / 3 bypasses` 收紧为 **`OSDI_HEAD_MAX_WAIT_S = 6`**、**`OSDI_HEAD_MAX_BYPASSES = 1`**（同步放宽 `full_v2_runtime.py:122` 的硬编码范围检查为 `1 <= wait_s <= 20` 与 `0 <= bypasses <= 3`）；
  - 增加 **Follower 体量上限**：仅允许中小型快速请求绕行（`follower_uncached_tokens <= 32768`、`follower_total_input_tokens <= 49152` 且 `follower_remaining_output <= 512`，可通过 env `OSDI_BYPASS_MAX_UNCACHED_TOKENS=32768`、`OSDI_BYPASS_MAX_INPUT_TOKENS=49152`、`OSDI_BYPASS_MAX_OUTPUT_TOKENS=512` 配置），**严禁 `65k–96k` 冷巨无霸插队占满 KV 池**！

#### 改动 3（P1 — H200 `full_r2` 同款加速）：开启队列前沿窗口预取门控（`OSDI_PREFETCH_TIMING = "late"`）
- 在 `assemble.py:29` 将 `PREFETCH["full"]` 与 `runtime/arms/full/environment.json` 中的 `OSDI_PREFETCH_TIMING` 从 `"early"` 改为 **`"late"`**（仅对 `waiting_queue[0..1]` 或允许 backfill 的请求触发预取，直接复用 `prefetch_timing.py` 已内置的 TP8 `unanimous / uniform` 同步逻辑）。
- 将 `prefetch_timing.py` 的 `late` 模式行为及 `backfill=True` 兼容路径加入 224 CPU 合同验证（确认不会破坏 `park/reacquire` 票据守恒与 8-rank 一致性）。

#### 改动 4（P1 — 热路径减负与观测闭环）：消除 `prefetch_timing.py` 逐行 `open/close` + 显式退出 Flush + 核查 Full 独有热路径日志
- **`prefetch_timing.py`**：
  - 将 `_write_trace()` 改为**进程内持久缓冲 fd**（不再每次 `os.open / os.write / os.close`），重复心跳间隔从 `1.0s` 放宽到 `5.0s`（把 `prefetch-timing.jsonl` 从 `51 MB` 压回 `< 10 MB`）；
  - 在 clean drain / scheduler shutdown 路径（不只是 `atexit`）显式调用 `flush_tick_trace(final=True, reason='shutdown')`，确保 `timing_tick_census` 的 `complete=True`，彻底消除 Full-v3 报告中的“尾段覆盖未知”缺陷。
- **核查 `host-compression.jsonl`（`226.4 MB`）与 `backup_action`（`20.87 ms`）**：
  - 在不动任何 QC/四件套 ACK/机制校验所需事件的前提下，检查 Full 相对 Strong-GG 是否存在独有的热路径逐行 `open/close` 或非必要调试写盘（如 `OSDI_NATIVE_AFFINE_TRACE` / `host-compression.jsonl` 冗余帧事件），若有则一并改为缓冲或关闭非必须高频明细（保留 100% 原始 ACK 与全量计数守恒）。

---

### 3. 执行边界与封板验收线（Full-v4 单轮达标即封板！）

- **实验边界（严格锁定）**：
  - 仅在 **Node 224** 运行 **唯一一轮** `Full-v4` 正式 `220/0.55x`（`06426b83`），不碰 Node 230；
  - `Raw (123.97) / Naive (141.95) / Strong-GG (145.67)` 三基线 **0 重跑、原样复用**；
  - 先跑通 224 CPU 合同（含新增 Eager-graph-break 门控、热队头 0-bypass drain、Follower 体量上限、`late` 预取 TP8 同步、最终 `timing_tick_census complete=True` 测试），全绿后再启动唯一 GPU 正式 run；
  - 交付顺序同 Full-v3：GPU 结束本地校验后，**先发轻量 CSV/JSON + 同步板**，再单独 LFS 归档大原包与出最终 PDF。
- **封板验收红线（目标：全面压过 Strong-GG）**：
  - **健康性**：`retractions == 0`、`Max SSE Gap < 20s`、`debt_lost == 0`、8-rank ACK & census 全通过、`timing_tick_census complete == True`、高峰并发下无 Eager 断图（`mixed_page_decode_step` 仅在低并发或极短输出发生）；
  - **吞吐**：`Full-v4` > `Strong-GG`（**`> 145.67 tok/s`**，即 Makespan **`< 823.83s`**，预期 **`~795–815s` / `147–151 tok/s`**）；
  - **尾延迟与中位数**：TTFT P95 **`< 53.17s`**、JCT P95 **`< 76.56s`**，同时保持 TTFT P50 **`< 5.3s`**、JCT P50 **`< 15.0s`**，3 组 branch-join span 全部优于或持平 Strong-GG！

> 达标后我会在 Round #7 给出 `DONE` 封板裁决，直接锁定 H20 TP8 四臂最终报告。
