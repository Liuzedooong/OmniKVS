# H20 TP8 四组正式结果与性能问题记录

四组实验、两次指定节点快测、全部本地原日志核验已完成。结果与机器实况位于 [正式结果目录](results/h20-tp8-fa3-20261203/README.md)，中文 PDF 和逐请求表均在该目录。完整原始日志已发布到独立的 [h20-tp8-logs-20261203 数据分支](https://github.com/Liuzedooong/OmniKVS/tree/h20-tp8-logs-20261203)，提交 `f1ab040753f83ce9edda5f11d85b16dbcd030a4a`，28 个 Git LFS 原归档合计 4,458,556,797 字节。

## 这轮实际测到了什么

Qwen3.5-122B-A10B BF16，单副本 TP8 / 8×H20；四组统一 FA3 + FlashInfer、冻结因果输入及物理预算。Raw / Naive / Full 在 224，Strong-GG 在 230。每组 156/156 请求、225,750 输出 token，正常完成并排空。

| 方法 | 输出 token/s | 完成窗口 s | TTFT P50 s | TTFT P95 s | JCT P95 s |
|---|---:|---:|---:|---:|---:|
| Raw | 130.30 | 1,732.49 | 63.98 | 172.16 | 201.07 |
| Naive | 162.80 | 1,386.70 | 27.39 | 60.83 | 106.07 |
| Strong-GG | 101.94 | 2,214.49 | 76.16 | 318.99 | 373.18 |
| Full | 113.50 | 1,988.94 | 26.38 | 409.85 | 497.87 |

Naive 本轮最快。Full 吞吐相对 Strong-GG 高 11.3%，但低于 Naive 30.3%，高分位长尾也更差。这里记录当前实现与实际配置的结果，不能据此宣称 Full 已优于朴素压缩，也不能将性能问题未经定位就解释成方法本身无效。

## Full 与 Strong-GG 的详细排查材料

- [性能问题与逐请求证据](results/h20-tp8-fa3-20261203/performance-diagnostic/)：接收、首次计算、prefill 完成、首响应、完成，缓存去向、实际提交量、资源/rolling 事件及源码锚点；已证实、共时关联和未定位项分别注明。
- [原始日志详细入口](results/h20-tp8-fa3-20261203/detailed-logs/README.md)：两份原归档的全部 544 个文件成员、SHA、用途，以及 13 份完整无损 gzip 日志的快速入口。大体积 telemetry、Host 压缩、prefetch、SSD、SSE 等仍在完整数据分支，未删减。
- [四组逐请求表](results/h20-tp8-fa3-20261203/per_request_metrics.csv)、[分支汇合表](results/h20-tp8-fa3-20261203/branch_join_metrics.csv)、[实际配置](results/h20-tp8-fa3-20261203/actual_configurations_full.json)、[本地与数据分支索引](results/h20-tp8-fa3-20261203/local_data_index.json)。

已确认 Full 同时存在两类慢：部分请求在首次 forward 之前等数百秒；部分已经出首字的长生成窗口也明显变慢。例：`session-17-r61` 报告排队 629.85 秒，但 forward 到 prefill 结束仅 0.462 秒、只提交 896 token；`session-14-r5` 的首字后窗口为 615.72 秒，而 Strong-GG 是 278.21 秒。Strong-GG 实际提交的 prefill 比 Naive 多 2,144,768 个 token 位置（36.4%）。这些数字定位了额外工作和等待的位置，尚不构成某个单一算子或策略的因果耗时分摊。

**已证实 Full 配对价格未接入。** 正式 `OSDI_H20_WAIT_PRICES` 的四系数确实用于等待/rolling成本，但联合准入需要另两组配对价格路径及 SHA，未配置。唯一联合请求 `session-7-r2-1` 全部8 rank的候选bounds均为空、`price_status=no_tp2_price`，最后执行默认native。这限制了本轮联合优化的结论，尚不能单独解释全部变慢；详查记录包含实际有效源码及原事件行号。

## 机器实际情况

实验结束后北京时间 22:21 的 [两机只读实况](results/h20-tp8-fa3-20261203/machine-state/机器当前状态说明.txt) 已保留原安全输出及 SHA：两台均 8×H20，每卡 97,871 MiB、驱动 550.127.08、两两 NVLink NV18。224 当时已恢复原显存占位，230 当时没有 GPU 计算进程。224 的实验盘为三 NVMe 组成的 vgdata-data，230 为单块 nvme3n1p1；不能把相同 GPU 型号理解为全部服务路径相同。

当前 shell 的 Torch 2.9.1+cu128 / SGLang 0.5.8.post1 与实验隔离服务的 Torch 2.13.0 / SGLang 0.5.21 分列，不混作实际实验版本。Pod API 未提供当前租约到期时间，保留未知。该状态仅对应收据时刻，未改动 MoE 环境、占位或租约。

## 复查与保留边界

参考后端提交 `fc8132b`，现场实际补丁分支 `h20-fa3-fi-onsite-20261203` / `1e3c382`；实验补丁随结果目录保留，未把大日志分支合并进 H20。Strong 首轮客户端 300 秒超时、Full 价格探针与恢复测量的无效尝试均保留并排除，不拼接到有效正式结果。

冻结输入保留会话依赖、工具等待和分支汇合；实际提交随前序完成变化，因此缓存/并发轨迹并非完全相同。计时包含窗内冷编译及真实停顿。固定输出长度仅用于服务性能，不是内容一致性或自然语言质量结论。现有日志不能恢复所有纯 GPU 分阶段耗时；缺项明确标注，未补造数据。未运行十六卡正式实验。
