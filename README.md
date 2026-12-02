# OmniKVS

Document timestamp: 2026-12-02 Asia/Shanghai  
Status: Release candidate · On-device qualification pending  
Scope: H20 分支。八卡 TP8 / EP1 运行包，以及八卡和十六卡的 AgentX 负载构造。

研究长上下文 Agent 服务如何在 GPU、Host 和 SSD 之间保存和使用推理历史。四个运行臂用同一模型和物理预算，覆盖从原生 HiCache 到完整分层压缩系统的整套对照。

| 臂 | 对外名称 | 固定行为 |
| --- | --- | --- |
| `raw` | 无压缩 | 原生 HiCache 和原生模型缓存，沿用冻结 Raw 的预取设置。 |
| `naive` | 朴素压缩 | 原生 HiCache 接 HICHQ4，入队预取、严格 FCFS、标准 PyTorch allocator。 |
| `strong-gg` | 强压缩基线 | 冻结的 200 请求实测来源，晚预取、严格 FCFS、分波和批量解压直写。 |
| `full` | 完整系统 | early 上限版，驱逐安全写回、压缩混批与共读、联合选择、有界回填和转回原生。 |

从[八卡现场步骤](docs/H20.md)开始。首次运行先验模型、容器与设备，再做机制短测，随后冻结 AgentX 输入和预算。[AgentX 负载构造](docs/REPLAY.md) 给出公开轨迹的选窗、八卡与十六卡的定档方法，以及如何保住生产者、并行子代理、普通同行和汇合。[系统设计与排查](docs/DESIGN.md) 解释四步优化和故障定位。

```bash
docker build -t osdi-qwen35-122b-runtime:20261202 .
python3 run.py preflight --model "$MODEL" --out "$OUT" --ssd "$SSD"
python3 run.py smoke --model "$MODEL" --out "$OUT" --ssd "$SSD"
python3 run.py audit --out "$OUT"
```

`MODEL` 是本地 BF16 snapshot，`OUT` 是本次独立结果目录，`SSD` 是已挂载的 NVMe 目录。默认 `config/smoke.json` 只用于资格。正式运行时全程使用同一个现场确认的 profile。默认依次验四臂，局部复测可传一个 `--arm`。正常运行无需设置 `OSDI_*` 环境变量。

本包已通过 CPU 源码、参数、八 rank 协议和回放收据检查。八卡 CUDA、NCCL、真实模型输出、显存峰值、机制采用和性能以现场收据为准。源码来源及第三方许可见[第三方说明](THIRD_PARTY.md)。
