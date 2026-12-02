# 系统设计和故障定位

Document timestamp: 2026-12-02 Asia/Shanghai  
Status: Design guide  
Scope: 长上下文 Agent 服务中的分层历史、恢复和跨请求执行。

## 场景

一个 Agent 请求可以携带长历史，生成相对短的结果，然后等待工具或多个子代理。下一轮会读回先前历史，并继续追加。多个分支能共享长前缀，但各自有不同的私有尾部和循环状态。在高并发时，GPU 放不下所有历史，缓存会流经 Host 和 SSD。真正的成本出现在请求开工、普通同行生成和分支汇合的关键路径上。只看压缩率或 SSD 读量，很难解释这些时间。

这里用 Qwen3.5 的混合模型作为具体场景。dense attention 要 K/V，GDN 要对应端点的 temporal 和 conv。把一段 K/V 读回来还不足以开始运行。四个组件需要对应同一个逻辑端点。TP 各 rank 的实际 tensor、槽位和 SSD key 留在本地，全组对齐版本、采用范围和提交决定。

## 四步做优化

| 阶段 | 设计和代码入口 |
| --- | --- |
| **1. 保存完整历史** | Host/SSD 的 K、V、temporal 使用 HICHQ4，conv 原样保存。写回时先捕获、封存、交换 ACK，再发布完整端点。增量历史接在同版本前缀之后。Full 在 GPU 逐出时保护尚需写回的历史源，完成后才退引用。看 `tp2_storage.py`、`tp2_checkpoint.py` 和 `eviction_safe_spill.py`。 |
| **2. 用有限资源兑现命中** | 强压缩基线先保留恢复独立额度，超量时分波。按层批量解压到最终 KV 页，连同 GDN 状态交付给原生执行。Full 还能保留原生头并用有界工作区从 Host 取缺段，或从零 GPU 头开始。看 `rev15_restore.py`、`native_batch_bounded.py`、`missing_suffix/execution.py`。 |
| **3. 边生成边选择历史表示** | Full v3 允许同批有一个滚动读者，包含普通同行在内最多八行，以便留在已捕获的图里。普通行按自身原生子批的长度和填充重新计算注意力切分。滚动行可以直接读已就绪的原生页，也可以把后续会反复用到的压缩帧留在现有工作区。看 `multi_worker.py`、`partial_native.py` 和 `packed_retention.py`。 |
| **4. 按共同进度选择和重选** | 队首受阻时，比较等原生容量释放与立即滚动对本请求和同行的影响。轻量或高命中后继可在保留队首额度的条件下回填。容量恢复后可归还借页，八 rank 一致提交转回原生。看 `ceiling_guard.py`、`elastic_prefix.py`、`joint_runtime.py` 和 `stock_handoff.py`。 |

`runtime/shared/` 放四臂共用文件，`runtime/arms/<arm>/overlay/` 放各臂的生效差异。环境与参数由 `assemble.py` 展开进运行目录。先看 `mounts.json` 和 `command.json`，从实配路径读代码。用户参数只管理设备、预算、输入和可选现场价目。改策略时作为新版本留证。

### 这个版本的实测边界

H20 的 Full 派生自双 H200 正式 worker。108 个文件挂载已逐一核对，原始指纹在 [Full v3 来源清单](../vendor/full-v3-mounts.json)，本次运行的实际指纹在 `full/mounts.json`。八卡版单独适配 122B 的 tensor 布局、集体提交、工作区和价格。混合图的八行限制仅作用于存在滚动读者的批。AgentX 的并行请求数按现场压力选取。

双 H200 的四请求短窗里，两条长回访的组尾为 Full 46.619 秒、Strong-GG 81.659 秒。两条均恢复完整 SSD 前缀后走原生，四条输出逐 token 一致。压缩帧留存与原生视图的真实使用另在 H100 短窗测到。H20 的性能结论以本机四臂回放为准。

2026-12-02 离线回归通过。四臂使用冻结 SGLang 解析启动参数；122B 合成 tensor 核对 TP8 几何、帧与工作区，另验 27B/TP2 几何。八进程 CPU/Gloo 覆盖提交、单 rank 延迟或拒绝、版本冲突、回滚和排空，也覆盖单 rank 报告图满或已有读者时全组拒绝。合成普通子批验证了切分、填充、行顺序和单个 BF16 错值检出。复测入口为 `python review_test.py` 和 `python offline.py --out /path/to/new-directory`，CPU 依赖见 [requirements-offline.txt](../config/requirements-offline.txt)。CUDA/NCCL、实际显存峰值、真模型输出和每项机制采用仍需在 H20 上验收。

## 根据症状选下一步

| 症状 | 先核对 | 可以尝试的改动 |
| --- | --- | --- |
| SSD 有数据，回访还重算 | 同一请求、attempt 与端点的四组件，逐 rank 对齐读回、插入、取走及首次 GPU 前向。 | 检查写回捕获和 cleaner 保护，修身份或 ACK 顺序，先重跑高周转回访。 |
| 有 Host 命中但一直未开工 | 原生可准入页、GDN 槽、恢复额度、队首年龄及其同行。 | 优先处理信用滞留和缓存逐出。用单 rank 延迟和队首阻塞短例复验共同回滚及 bounded backfill。 |
| 首字提前，同行或整组更慢 | 分开定位发包、首调度、恢复 ACK、首字后步间隔和末分支汇合。 | 用实际同批的相同输出位置测重复解压与复用。记录分组和恢复流量，再决定调 tile、分波、等待或转回条件。 |
| 混批后普通同行出现输出分叉 | 从 `mixed_graph_stock_peer_numerics` 找到同一 forward、读者、普通同行与层。核对普通子批的图桶、填充长度、KV 切分和归约。 | 用原先的一个滚动读者和普通同行重现，查看第一个不同的 BF16 行或输出 token。 |
| 单 rank 掉队或挂起 | 确认 NCCL 与 Gloo 的 group、rank 顺序、逻辑票阶段和各 rank 物理队列。 | 最小例注入未就绪、缺图和版本冲突。分支进入前要共同确认。普通 Full 前向的成员票在进图或 eager 前执行。 |
| 同配置换卡后速度波动 | 同时看 CPU/NUMA、GPU 时钟、PCIe/NVLink、冷编译、临时显存和 SSD IO 尾延迟。 | 先做同规则暖身，交错跑短配对。确认主耗时后改单一环节，记录设备与形状适用范围。 |

保留真实的输出、端点与排空，再谈收益。Host/SSD 命中、可执行候选、实际采用和端到端结果分别记分母。完整系统更早完成也不能单独证明某个选择器的增量。
