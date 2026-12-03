# Full / Strong-GG 原始日志详细入口

两组均为有效完整的156请求正式轮。本目录提供逐文件目录、原始SHA，以及可单独下载的无损gzip日志，方便先看问题而不必一次下载全部4.46GB数据。

- `FULL_STRONG_FILE_CATALOG.csv`列出两份原归档的所有成员、字节数、SHA和用途；`is_valid_formal_lane`区分正式服务日志与预检/控制器资料。
- 每组`server.log.gz`包含完整服务日志，`rev19-scheduler.jsonl.gz`包含完整调度观察，`rev16-metrics.jsonl.gz`包含逐rank指标；`placement-policy.jsonl.gz`、`transfers.jsonl.gz`与`metrics/`也全部无损保留。
- 大体积`rev17-telemetry.jsonl`、Host压缩、prefetch、驻留、SSD、quiescence、SSE等没有删除或采样替代，仍完整保存在[独立数据分支](https://github.com/Liuzedooong/OmniKVS/tree/h20-tp8-logs-20261203)。`INDEX.json`给出确切归档和正式服务目录前缀。
- 请求合同、156条请求的完整输出/时间表、到达、启动配置在上级`journals/`；四组逐请求横表在上级`per_request_metrics.csv`。
- 本次Strong早先300秒客户端超时失败独立归档，不拼入这次156请求；Full价格失败、修复和真实价格亦保留在数据分支与上级价格目录。

事件时间需按原记录的wall_ns/time_unix_ns/monotonic_ns分别解释；服务日志显示的小时并非一律北京时间。多rank相同逻辑事件不能直接累加成独立请求。CPU观察到ready的延迟不能当作纯GPU算子时间；活跃decode采样速率不能代替包含停顿的完整请求速率。缺少的精确GPU阶段计时如实记录，不补造。
