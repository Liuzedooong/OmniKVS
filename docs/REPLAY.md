# AgentX 轨迹与回放

Document timestamp: 2026-12-02 Asia/Shanghai  
Status: Replay guide  
Scope: 四臂使用相同输入、事件依赖和发包口径。

## 使用冻结的 AgentX 200 条

将团队提供的 `agentx-mixed200-12g-v2` 导出放在数据目录。目录内需要 `contract.json`、`transport-input-proof.json`、`source-endpoints.json` 和 `wire/*.json.gz`。源合同 SHA-256 为 `7d50d0bc311ddd709b2781e9a4aa07e62473b4e2397915b7c2f545708827a53f`。原始请求体由数据持有人单独交接。

```bash
python3 import_agentx.py "$AGENTX_EXPORT" "$WIRE"
```

转换器校验每个请求体和 token 哈希，保留 200 条请求、14 个有界会话片段、七个长回访、A/B 两个汇合和 145,479 个指定输出 token。父请求发放事件变成实际请求开始依赖，父请求 SSE 结束、工具等待和汇合依赖保留。正式 profile 至少需要 243,602 的上下文以容纳这份输入。将同一转换结果给四臂使用，`run.py` 会校验并保存文件指纹。〔[四臂运行命令](H20.md#4-回放和报告)〕

## 从公开 AgentX 开始

公开数据由 SemiAnalysis 提供。可用官方 `agentx-harness` 对 `run.py serve --arm ...` 起的服务发流。若要走本仓库的一键四臂审计，预先冻结选中的请求和依赖，用下文的 token 回放格式。保存源数据 revision、子集、tokenizer、输出长度和导出器签名。把公开数据上的新子集作为新的 workload，特别核实它保留长回访、已生产前缀和并行分支。〔[AgentX Harness](https://github.com/SemiAnalysisAI/agentx-harness) · [AgentX 公开 256K 数据](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k)〕

## 回放文件

仓库只附一份很小的[合成示例](../examples/causal.json)。文件是按依赖拓扑顺序排列的 JSON 数组。字段 `arrival_s` 是从回放开始算的发包下界。每个依赖指定父请求、事件及其后的等待时间，所有依赖都满足才发。一个根被延迟时，其他到时的根继续发。

| 字段 | 含义 |
| --- | --- |
| `id`、`input_ids`、`max_new_tokens` | 这次请求的唯一 ID、冻结模型 token IDs 和固定输出预算。 |
| `after` | 可选事件列表。每项包含 `id`、`at` 和 `delay_s`。事件用 `start`、`first_token` 或 `end`。 |
| `salt` | 可选的缓存隔离 key。同一根和有意共享前缀的请求保持一致。 |
| `segment`、`join` | 可选的段身份和汇合标记，用于回放报告。 |

定档时先改独立根的预约下界，保留根内事件和延迟如何接上。生成的 wire、模型权重、服务 SSE 和测量产物存放在仓库外。重跑使用新输出目录，保留失败目录便于检查第一处异常。
