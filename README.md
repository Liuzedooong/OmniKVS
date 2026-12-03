# OmniKVS

> **重要更新（2026-12-03 12:16）**：针对 `084ffe7e` 报告的八卡 `paired_token_equality` 失败与正式四臂前 5 项性能/公平性必查隐患，已发布完整排查与改进指南，请先阅读：**[H20 八卡问题诊断、改进指导与正式四臂前必查清单](H20_TP8_REVIEW_AND_NEXT_STEPS.md)**。

Document timestamp: 2026-12-02 Asia/Shanghai  
Status: Release candidate · On-device qualification pending  
Scope: H20 分支。八卡 TP8 / EP1 运行包，以及八卡和十六卡的 AgentX 负载构造。

研究长上下文 Agent 服务如何在 GPU、Host 和 SSD 之间保存和使用推理历史。四个运行臂用同一模型和物理预算，覆盖从原生 HiCache 到完整分层压缩系统的整套对照。

| 臂 | 对外名称 | 固定行为 |
| --- | --- | --- |
| `raw` | 无压缩 | 原生 HiCache 和原生模型缓存，沿用冻结 Raw 的预取设置。 |
| `naive` | 朴素压缩 | 原生 HiCache 接 HICHQ4，入队预取、严格 FCFS、标准 PyTorch allocator。 |
| `strong-gg` | 强压缩基线 | 冻结的 200 请求实测来源，晚预取、严格 FCFS、分波和批量解压直写。 |
| `full` | 完整系统 | Full v3，驱逐安全写回、单滚动读者与普通行混批、原生页直读与压缩帧留存、有界回填和运行中转回原生。 |

**首次接手请从[八卡现场步骤](docs/H20.md)开始。** 同一份指南从克隆和填路径讲到出报告。先用 Strong-GG 跑按单副本实际容量选出的 AgentX 因果短窗。资源限制、跨层回访和并行推进得到验证后，再用完整输入做四臂对照。目标是测出规模扩大后，整套系统对吞吐、首字延迟和分支汇合时间的影响。

选择公开轨迹、保留并行子代理和普通同行，或准备十六卡负载时，见[AgentX 负载构造](docs/REPLAY.md)。定位瓶颈、修复或改造实现时，见[系统设计与排查](docs/DESIGN.md)。

本包已通过 CPU 源码、参数、八 rank 协议和回放收据检查。八卡 CUDA、NCCL、真实模型输出、显存峰值、机制采用和性能以现场收据为准。源码来源及第三方许可见[第三方说明](THIRD_PARTY.md)。
