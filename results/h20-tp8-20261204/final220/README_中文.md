# OmniKVS：224 上的八卡 220 请求最终对照

四组都在224完成：每组220/220请求、120009输出token、0回退，八rank新鲜排空和物理预算已核验。Full、Strong-GG、Raw依次执行；Naive复用已完成且输入完全匹配的一轮。原始归档先完整回传本地，再进行分析。

|方法|完成整窗(s)|整窗输出(token/s)|首字中位数(s)|首字P95(s)|请求完成P95(s)|
|---|---:|---:|---:|---:|---:|
|Raw|968.07|123.97|6.32|109.11|137.64|
|Naive|845.41|141.95|5.26|61.16|91.91|
|Strong-GG|823.83|145.67|6.58|53.17|76.56|
|Full|851.59|140.92|5.12|96.43|119.90|

本轮Strong-GG整批最快。Full比Strong-GG首字中位数短22.24%，但吞吐低3.26%、首字P95高81.37%，三个分支窗平均跨度也长8.28%。不能据此宣称Full整体优于强压缩，也不能将一个工作点推广到所有负载。

## 为什么Full这一行不代表所有优化都被测到

完整调度日志没有私有rolling准入或绑定事件，所有active_private_rids为空。只有一个独立请求在八rank进入联合选择；价格状态no_tp2_price，最后实际提交native。50个独立请求曾被rolling上限延后。图捕获、预热和模块装载不能冒充正式采用。

H20四系数等待模型确有控制作用，但现有配对联合价格接口仍含旧TP2形状与两设备约束。不能把等待价格文件改名当作完成TP8配对标定；也没有证据表明补齐价格后一定选择rolling或一定更快。下一步若要研究这部分收益，应先明确TP8有效候选与价格接口，核对它是否改变实际选择；本轮没有为制造预期排序增加负载或实验。

## Full和Strong-GG的详细成本与排查边界

正式224逐rank备份action p50：Strong-GG为13.87–13.92ms，Full为14.41–14.43ms；内层native分别12.89–12.93ms和13.40–13.42ms。writing检查分别25.46–26.92ms和10.62–11.39ms，但仅记录≥1ms的调用。它们互相嵌套，不能相加成停顿，也不能把八rank累计值当作整机耗时。

Full实际采用的Host/SSD历史次数为2520320/922368，Strong-GG为2449664/784128；更多历史采用没有在这轮转化为更好的整体完成时间。采用次数包含重复回访，不是唯一token数或物理字节数。

`Full_vs_Strong-GG_per_request.csv`给出全部220条同输入请求的首字、排队、JCT、实际提交时刻、Host/SSD采用量差异，按Full首字退化大小排序。依赖规则相同，但前序耗时会改变后继实际到达时刻；这些逐请求差异是观测对照，不能孤立归因为某个代码段。原始server、transfers、host-compression、rev19-scheduler、residency、prefetch、逐rank计时、SSE和时钟均保留在完整归档。

开发修复已经确认：GG的CPU校验分批被错误绑定GPU额度。source v06按CPU quota触发原有串行CRC waves，不增资源、不跳校验。230的r61恢复从0变为120320 token，extend从121024降到704，首字13.911610s降至3.210664s。身份编码及同动作只读端点复用也保留；Raw、Naive和共享后端文件未改。R4候选未采用，不能用其解释正式成绩。230开发数据不进入本表。

## 输入、公平性与解释范围

- Qwen3.5-122B-A10B，BF16计算，单机8张H20、TP8，隔离SGLang0.5.21。四臂Dense均保留triton外壳并调用FA3；GDN prefill/decode均FlashInfer。
- 同一冻结220输入SHA256：`06426b8374ba3b539aacfb866170ee37f9b1277434e6ee1caf1e3246a9fd2076`。14226624输入位置，70个源闭合窗口、3个分支汇合、24个长回访；到达缩放0.55，依赖与工具等待不缩放。token ID确定性合成，保留源长度、前缀和依赖，不是原始自然语言。
- native393216、recurrent197、max running64、Host上限10240MiB/rank、SSD96GiB；内部缓冲布局因方法不同。Full hard rolling16384、实载15360，hold25s，backfill16s。完整启动命令、环境、逐rank预算在配置文件。
- 服务实际软件为Torch2.13.0/CUDA13.0/Triton3.7.1/NCCL2.29.7，驱动550.127.08。224任务盘是三块NVMe组成的本地LVM/ext4；230是单NVMe，不混入正式排序。未改MoE环境或驱动。
- 请求窗Triton新增/改写文件数：Raw2/0、Naive0/0、Strong-GG8/0、Full0/0。文件数不是编译时间；编译覆盖并未完全一致，全部实际等待保留，不扣估计JIT成本。不把差异全归为纯算法收益。
- 一臂一轮；相同输出数量不证明相同输出内容或模型质量。未给16卡、多负载或压缩训练结论。额外260、旧过载和开发短窗保留为排除记录，不混入正式统计。

## 文件怎么读

先看[七页中文PDF](OmniKVS-H20-220请求正式对照报告-20261204.pdf)。`summary_metrics.csv`是总表；`per_request_metrics.csv`是880行逐请求；`branch_join_metrics.csv`是分支定义与实测；`full_execution_path_evidence.json`记录实际路径；`actual_configurations_full.json`含实际配置；`local_data_index.json`保留18份本地归档及4937个payload的SHA；`REPORT_ACCEPTANCE.json`记录最终核验与全部七页视觉检查。

所有原始结果都保留在本机。Git的`archives_index.json`列出四臂完整原归档：Full/Naive复用上一提交中相同SHA的LFS对象，新增Strong-GG/Raw完整归档，不是截取日志。使用Git LFS拉取后按`ARCHIVES.sha256`复核；仅看到三行LFS指针不等于已获得原数据。执行源码v06与冻结输入沿用仓库已有相同SHA对象，路径和获取方式也列在索引。

GPU任务已结束；224和230恢复原显存占位，并通知MoE执行侧可沿既有占位交接流程接回。230租约只读观测到期为北京时间2026-12-04 20:00:54，本侧未延期。报告和上传仅在本地进行。
