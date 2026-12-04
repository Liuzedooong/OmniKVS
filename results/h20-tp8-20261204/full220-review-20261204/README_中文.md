# Full220 性能异常分析交接（2026-12-04）

这次224的Full没有拿到整体优势。两组均为Qwen3.5-122B-A10B、单节点8张H20/TP8、相同220请求、相同到达与会话依赖规则、相同物理预算、FA3 + FlashInfer GDN。Naive复用已完整保存的220/0.55运行。两组完整归档已保存本机并重新计算指标；本快照不等待Strong-GG/Raw，也不把它们未完成的数据补入结果。

| 指标 | Naive | Full | Full变化 |
|---|---:|---:|---:|
| 请求数 / 输出token | 220 / 120009 | 220 / 120009 | 一致 |
| 首请求至末请求完成 | 845.412秒 | 851.593秒 | +0.73% |
| 输出吞吐 | 141.953 tok/s | 140.923 tok/s | -0.73%，单次结果基本持平 |
| 首字均值 | 21.699秒 | 23.530秒 | +8.44% |
| 首字P50 | 5.265秒 | 5.120秒 | -2.76% |
| 首字P95 | 61.161秒 | 96.427秒 | +57.66% |
| JCT P95 | 91.910秒 | 119.897秒 | +30.45% |
| 完整分支组耗时均值（3组） | 445.208秒 | 466.429秒 | +4.77% |
| 合流条件就绪至首字均值（3组） | 5.127秒 | 4.872秒 | -4.98% |
| GPU / Host / SSD采用token | 3425280 / 2384640 / 711168 | 3259904 / 2520320 / 922368 | 不等于实际I/O流量 |
| SSD占全部采用缓存token | 10.906% | 13.761% | 命中更多没有变成整体更快 |
| 请求回撤 / 丢失frontier debt | 0 / 0 | 0 / 0 | 一致 |

吞吐分母是第一条实际请求开始到最后成功DONE，包含原始工具/依赖等待，不包含加载服务。首字从每条实际请求发出计时。完整分支组从分支开始计到合流请求输出结束，三组分别慢4.45%、0.27%、14.17%；不能把“最后依赖就绪到合流首字略快”写成完整分支执行加速。每项只有一次启动、分支组只有3组，不作跨启动显著性或普适加速结论。

## 数据和可复查入口

所有路径相对本目录：

- `comparison/metrics.csv`、`comparison/paired_requests_220.csv`：完整指标与逐请求匹配；后者含输入长度、输出长度、依赖、实际server排队/forward、首字/JCT与缓存token。
- `comparison/worst_ttft_regressions_20.csv`：首字退化最大的20条；`comparison/branch_joins.csv`：3组分支的两种口径。
- `analysis/naive220.json`、`analysis/full220.json`：从完整本地原始日志重算的逐请求/分支数据与限制。
- `configuration/`：实际命令、完整环境白名单、profile、价格、冻结输入和外层正式队列配置；冻结token输入在`inputs/frozen220.json`。
- `comparison/nixl_batches_by_rank_direction.csv`：按rank/pid/读写方向的实际NIXL batch耗时及字节。rank并行、batch区间可能重叠，`elapsed_sum_s`不是全局阻塞时间，不能将8rank相加当端到端停顿。
- `comparison/log_sizes.csv`：日志落盘体积；`evidence/private_route_events.json`：普通私有路径quote/submit/executed的原始行号、完整记录及按RID去重信息。
- `evidence/*-tail6-prefetch-residency.jsonl.gz`：最差6条请求的原始prefetch/residency记录及原文件行号。完整日志仍在归档中，不用摘录替代原始证据。
- `evidence/*-complete-payload-index.json`：完整解压payload逐文件SHA256；`archive_index.json`与`ARCHIVES.sha256`：归档尺寸、哈希和出处。

## 先查的性能现象，尚不是唯一根因

1. **尾部排队明显变长。**平均首字增加1.831秒，平均server排队增加1.938秒；这说明退化主要表现为等待变长，尚不能唯一定位调度/CPU/写盘原因。例：`session-51-r20`首字57.346→156.651秒，`session-56-r52`60.219→143.926秒。最差6条中5条的cached_input_len两臂完全相同，另1条Full反而多2048 token；命中层级和恢复时序仍可能不同，不能把这些退化仅解释为命中token数量不足。server排队指标也不等于CPU调度器独占耗时，须追请求的排队/恢复/写入时间线。
2. **私有路径是否真正发挥作用。**Full的普通私有submit和history-plan executed各有8条rank事件，但对应同一个RID `smoke-session-1-r7-3`；submit的`actual`为`native`、native_loaded_tokens=5376。不能写成8条独立请求，也不能仅凭事件名宣称私有attention路径加速。Full还有异步恢复、backfill等机制，不能据此说所有Full功能均未开启。请结合完整quote、价格和15360/16384上限解释选择与回退。
3. **观测/控制开销仍需核对。**Full单rank备份action整体P50约14.4ms，包含嵌套控制区间；它们不能与native/insert耗时直接相加。Full的host-compression.jsonl约1.043GB，Naive约0.111GB；日志体积差异本身不证明关键路径损失，需要定位序列化和写出位置。
4. **SSD采用更多但未变快。**Full实际采用922368个SSD token，Naive711168；缓存采用量不是链路字节、也不是I/O服务时间。Full的paced_retry_ready为5752条原始rank事件，restore_abandoned/deferred也有记录；先按rank、RID、attempt与时间去重，再判定是否反复准备、等待或回退。
5. **230的25.8%不可直接外推。**230另一套26请求开发短窗Naive均值11.3426秒、Full v06为8.4111秒，SSD采用均为0。Naive测量期有两种inverse内核生成PTX/CUBIN，Full v06没有新增GPU编译产物；无法从产物时间戳量化编译耗时，不扣除臆测时间。26小窗去掉了原负载背景竞争，也不是当前220输入的直接子集；它只记录当次短窗的观测值。

## 实际采用的修改和谱系

基线H20提交`4268c5500775c146ffe688a98ff490e0096bcbfe`，FA3/FlashInfer参考`9b217487fc04cf9a29483b43e504471738a21c23`。Naive使用现场source-v03，Full使用现场source-v06。本交接重新比对v03/v06源码清单，共664个文件，其中7个变更均限于Full/Strong-GG私有文件，Raw/Naive/共享backend字节保持一致，详见source/source_change_audit.json；实际命令和环境差异仍完整保留，不能仅凭分支名声称所有条件完全相同。

- **v03→v04，03-full-strong-endpoint.patch**：减少身份编码/重复序列化成本；具体源码和合同见source-change-evidence/full-backup-latency-repair。
- **v04→v05，04-one-use-endpoint-plan.patch**：在同一动作只读区间内复用刚形成的endpoint身份计划，单次消费并清除，不做跨动作缓存。TP投票、生命周期与校验保留。
- **v05→v06，05-gg-cpu-quota-waves.patch**：解除CPU CRC分批对GPU bounded标记的错误依赖，在原CPU quota内分批验证，不增预算。230实际8rank确认`session-4-r61`恢复120320个Host token，extend由121024降为704，首字13.912→3.211秒。该修复解决一个已证实缺陷，不证明Full整体已经胜出。
- **R4未采用**：`patches/NOT_ADOPTED_R4/`仅用于追溯，未完成行为合同、无GPU验证、未部署。不得当成此次Full运行代码，也不要把草稿算作测得收益。

230全26均值实际为v03 13.3594秒、v04 7.9862秒、v05 9.6177秒、v06 8.4111秒，**不是单调变快**；缓存轨迹和实际到达也会变化。版本表在`short230/full_version_history.csv`，不能用前20条替代全26条。

## 原始归档与读取

`archives/`保存完整224 Full、224 Naive、230 Naive26/Full26以及v03/v06源码归档，采用Git LFS。Full归档包含server.log、transfers.jsonl、host-compression.jsonl、rev17-telemetry.jsonl、rev18-ssd.jsonl、residency.jsonl、rev19-scheduler.jsonl、prefetch-timing.jsonl、h20-timing各pid日志、请求SSE、实际参数、source/context及排空收据；具体成员和逐文件哈希见payload索引。

下载后在本目录执行`git lfs pull --include="results/h20-tp8-20261204/full220-review-20261204/archives/*,results/h20-tp8-20261204/full220-review-20261204/inputs/frozen220.json"`，再依次运行`shasum -a256 -c ARCHIVES.sha256`和`shasum -a256 -c FROZEN_INPUT.sha256`。归档可分别解压到独立目录，保持原成员路径。源码归档是现场快照，不自动覆盖当前H20运行代码。

## 验收边界与当前状态

两组均本地重哈希、逐请求SSE/缓存元数据核对、原始时钟/依赖验证、8rank独立排空通过。两组测量至排空均未观测到新增/改写的Triton PTX/CUBIN。完整profile一致、wire SHA256一致，均220请求/120009输出token。未伪造或重跑已被替代的跨graph逐token相等门禁。

外层任务为正式Full220；公共harness底层仍用`--purpose development`和`DEVELOPMENT_RESULT.json`命名，保留的`formal_qualification_performed:false`也在原始归档中。正式任务身份由冻结输入、READY和formal_arm224.py确定，文件名不构成额外验收证明。本快照是已完成两组的性能异常交接，最终四臂一致性/科学结论仍由完整分析给出。

分析侧请优先利用这批现有日志解释尾部请求与私有路径选择，区分已证实缺陷、相关现象和待验证因果。此次交接没有启动新实验、修改运行环境或改变224/230任务队列。
