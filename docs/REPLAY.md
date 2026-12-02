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

已有导出也可以只跑一个短窗。先按上面的命令离线导入全量 wire。对照 `source-endpoints.json` 和 `contract.json` 选择一组真实 ID：共享历史的生产者、两个并行分支、同窗独立普通请求、汇合、长回访的原生产请求与回访。选择较近的完整边界。下面的命令会补齐选中请求的全部祖先，保留输入、输出预算、相对预约和工具等待，只移除窗口前的共同空闲。默认闭包预算为 24 条。优先换短窗；若更大的副本需要更多同时活跃的根，可用 `--include ID [ID ...]` 补入独立流量及其必要祖先，并用 `--max-requests N` 显式给出该窗请求预算。墙钟上限仍生效。公开 AgentX 生成的正式 wire 也支持同样的裁片。将生成的 `PILOT` 交给现场指南的 `launch pressure`。

```bash
python3 pressure.py slice "$WIRE" --producer "$PRODUCER" --readers "$LEFT" "$RIGHT" \
  --peer "$PEER" --join "$JOIN" --return-seed "$SEED" --revisit "$RETURN" --out "$PILOT"
```

## 从公开 AgentX 选段并生成负载

从 SemiAnalysis 的公开 Weka 256K 数据开始。原始 `traces.jsonl` 约 543 MiB，同一节点下载一次即可。沿用[现场指南](H20.md#2-选-agentx-并用-strong-gg-定压力)设置的 `BASE`、`DATA`、`WIRE`、`CONTEXT` 和 `SLOTS`。定压输出用 `PILOT`，正式输入用 `WIRE`。在独立的数据准备机上，`BASE` 指向缓存目录，`DATA` 指向本次选段目录，`CONTEXT` 用最终 profile 的上下文长度，`SLOTS` 用单副本实测槽数。[AgentX Harness](https://github.com/SemiAnalysisAI/agentx-harness) · [固定的 Weka 256K 版本](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k/tree/8fecd2fc56694469f758f0afbbb6335ad3043740)

```bash
TRACE="$BASE/weka-8fecd2f-traces.jsonl"
PLAN="$DATA/agentx-plan.json"
if [[ ! -f "$TRACE" ]]; then
  curl -fL 'https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k/resolve/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl' -o "$TRACE.part" && mv "$TRACE.part" "$TRACE"
fi
python3 agentx_plan.py scan "$TRACE" --context "$CONTEXT" --out "$PLAN"
```

选段以外层请求下标 `begin` 和 `end` 标识，含两个端点。查看清单的 `suggested_plan` 和候选表，可复用建议或把候选条目替换进去。每个条目另填 `offset_ms`，表示该独立片段第一次预约相对回放起点的时间。短验先选少量短片段。正式回放保留多个完整窗口，以便在一组特别慢的源会话之外仍有有效样本。

| 角色 | 怎样筛选 | 要保留的关系 |
| --- | --- | --- |
| `fork` | 同一源会话里至少两个不同子代理有正重叠，二者与已完成的生产者有至少 16 Ki tokens 的同前缀。取完整的连续片段。 | 生产者和父调用、两条及以上子代理序列、工具等待、首个真实汇合。源中子代理在父完成前启动时，以父实际启动和原间隔发放。汇合等父与所有子代理末次 SSE，再加原汇合间隔。 |
| `return` | 同根相邻普通调用有至少 16 Ki tokens 的共同前缀，生产者结束到回访至少 60 秒。 | 保留生产与回访，之间安排其他根的真实请求推进缓存。用投影的间隔和居间不同页数筛选，实机再核 Host/SSD 的完整端点采用。 |
| `peer` | 取另一根的一对普通调用。建议把第二条排到 `fork` 两读者重叠处。 | 普通同行保持自己的根、输入、原始等待和调度资格。只移动整个独立片段的预约。 |

原始 Weka 只提供匿名块、输入输出长度和源时间戳。builder 把同会话同模型的块稳定映射成相同合法 token IDs，保留长前缀与长度。末块及未记录尾部按请求独立生成。由此得到的是 AgentX 的结构、时钟与长度回放，源码中的 producer 关系属于投影。真实的 Host/SSD 历史、GPU 同批和复用都由现场收据确认。

## 八卡和十六卡怎样定压力

选段先用拟部署 profile 的单副本逻辑槽数，起服时核对 rank readiness、GDN 槽数和 Host 实际 backing。TP 各卡承载同一批逻辑 token，按副本计一次。先用 `--pilot` 从选定的计划取一个有实际源时间重叠的 fork、peer 和长回访。生成器优先保留回访间有其他流量完成的组合，再选源时间跨度短的完整窗口。输入、输出预算、根内等待和分支汇合都保留。检查投影时可省略 `--out`。

```bash
python3 agentx_plan.py build "$TRACE" --plan "$PLAN" --native-slots "$SLOTS" --pilot --out "$PILOT" > "$DATA/pilot-projection.json"
```

1. **八卡 TP8。** 看短窗的 `source_span_s`、`pair_with_ordinary_above_pool_s`、峰值去重页和 `return_windows`。若工作集明显装得下，优先在 CPU 上改独立根或候选池再试算。生成的 pilot 只供[现场定压](H20.md#2-选-agentx-并用-strong-gg-定压力)。正式 wire 在定档后用同一计划去掉 `--pilot` 生成。

2. **十六卡两套 TP8。** 每套各用本副本实测槽数和压力计划。完整会话、其生产者、并行子代理和汇合固定在同一副本。优先给两个副本分配不同源会话。每套用不同的 `--gpus`、`--port`、`--out` 和 CPU affinity，分别预算 Host 和 SSD；共享 SSD 时同时核整盘峰值。强度按每副本定，结果同时报告单副本和整机。
3. **十六卡单个 TP16。** 先在目标 runtime 重新验分片、后端、共享执行与 all-rank 提交。本分支的服务启动器固定 TP8；负载 builder 可接受 TP16 实测槽数。如果原候选在更大的池上不再超池，先增加不同会话的完整 fork、return 和 peer 片段，或缩短独立根预约间距。各 fork 的普通同行应重新对齐。保留父子和汇合依赖，选少量具有完整证据的切片做定档。

`--root-spacing-scale` 只乘计划中的外层预约。例如 `0.8` 可以试更高密度。每变一次先比投影，确认两位同源读者和普通同行仍有共同窗口；需要时编辑对应条目的 `offset_ms`。生成器要求投影有该重叠，超池时长为零的计划可用于低压参照。要测高压，最终还应看到普通压缩臂的真实可分配页不足、等待及 Host/SSD 长回访。锁定 GPU 拓扑、profile、输入与源 revision 后才开始同卡四臂比较。发包重叠、实际 GPU 同一 forward、同版共读与首次跨层采用分开核验。

一个离线例子。用上述 revision 开头 47 MiB 的完整 JSONL 行构造了 61 条请求，保留两个 fork、两个长回访和三组普通同行。相同预约下，将假设池从 393,216 槽调到 786,432 槽，三类请求的源重叠均为 14.659 秒，超池的部分由 14.659 秒缩到 1.446 秒。这组数字只描述选段器的源时间投影。

## 回放文件

仓库只附一份很小的[合成示例](../examples/causal.json)。文件是按依赖拓扑顺序排列的 JSON 数组。字段 `arrival_s` 是从回放开始算的发包下界。每个依赖指定父请求、事件及其后的等待时间，所有依赖都满足才发。一个根被延迟时，其他到时的根继续发。

| 字段 | 含义 |
| --- | --- |
| `id`、`input_ids`、`max_new_tokens` | 这次请求的唯一 ID、冻结模型 token IDs 和固定输出预算。 |
| `after` | 可选事件列表。每项包含 `id`、`at` 和 `delay_s`。事件用 `start`、`first_token` 或 `end`。 |
| `salt` | 可选的缓存隔离 key。同一根和有意共享前缀的请求保持一致。 |
| `segment`、`join` | 可选的段身份和汇合标记，用于回放报告。 |

生成的 wire、模型权重、服务 SSE 和测量产物存放在仓库外。重跑使用新输出目录，保留失败目录便于检查第一处异常。
