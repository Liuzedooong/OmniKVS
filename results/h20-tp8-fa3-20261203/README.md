# H20 TP8 四组正式对照：结果、原始数据与机器现场

四组有效正式运行均已完整完成：每组156请求、225750输出token。全部原始日志在本机通过原整包SHA、逐文件SHA以及原始SSE/DONE/token内容核验；没有把小结果包冒充完整日志。

| 方法 | 输出token/s | TTFT P50秒 | TTFT P95秒 | JCT P95秒 |
|---|---:|---:|---:|---:|
| raw | 130.3 | 64.0 | 172.2 | 201.1 |
| naive | 162.8 | 27.4 | 60.8 | 106.1 |
| strong-gg | 101.9 | 76.2 | 319.0 | 373.2 |
| full | 113.5 | 26.4 | 409.9 | 497.9 |

本轮Naive整体吞吐最高。Full相对Strong-GG吞吐高11.3%、典型首字更快、分支平均跨度短29.6%，但TTFT/JCT高分位尾部回退；相对Naive，Full吞吐低30.3%。因此本轮没有建立完整系统全面优于压缩基线的结论。两次用户指定节点短对照都已8/8完成，不能用截断后不同并发的尾部跨度冒充节点加速。

## 已确认的 Full 接入缺口

本轮标定的四系数经 `OSDI_H20_WAIT_PRICES` 用于有界 native 等待与 rolling 成本计算，并有实际事件数值对应；不是完全未使用。但联合 admission/cohort 另需配对价格及 SHA，正式环境未配置。唯一联合请求 `session-7-r2-1` 在全部8 rank均 `price_status=no_tp2_price`、候选bounds为空，最终执行默认native。因此本报告是当前实际配置的结果，未验证到价格驱动联合计划的收益；该缺口也尚不足以单独解释全部长尾与慢生成。

详细源码快照、正式有效源 SHA、事件行号与边界见 `performance-diagnostic/`。下一步修复需接通正确的配对价格接口，不能将四系数文件简单改名，也不应把本轮全盘解释为方法无效。

## 直接阅读

- `OmniKVS_H20_TP8_四组正式对照报告.pdf`：14页中文报告、6幅图、参数、收益与退步、价格方法与边界、当前机器实测和4页性能问题附录。
- `four-arm.json` / `per_request_metrics.csv` / `branch_join_metrics.csv`：完整性能表和逐请求数据。
- `actual_configurations_full.json`：实际profile、完整启动参数/环境、方法特有预算和后端身份。
- `machine-state/机器当前状态说明.txt`、两份`node*-current-safe.json`：22:21的一次只读机器快照。224已恢复原显存占位，230当时无GPU计算进程。当前shell版本与实验隔离服务版本分列；未把旧租约期限冒充现状。
- `evidence/SYSTEM_EVIDENCE.json`及CSV：真实缓存采纳、实际提交prefill、8rank身份、HBM、SSD、Triton文件变化、Full机制。
- `price-calibration/`、`calibration-source/`、`patches/`：真实价格、补测、失败排除、源代码和补丁。
- `performance-diagnostic/`：Full/Strong的逐请求阶段、同输入prefill/缓存横表、rolling共时区间、唯一联合计划价格缺口、有效源码及已证实/未定位问题。
- `detailed-logs/`：Full与Strong-GG两份原归档的544项成员目录、SHA和用途，以及13份完整无损gzip快速入口（server、scheduler、指标、放置、转移、服务端请求metrics），约12 MB。细粒度大日志仍完整保存在数据分支。

## 完整原始日志

所有28份原始gzip归档（共4,458,556,797字节）通过Git LFS存于同仓库独立数据分支 [h20-tp8-logs-20261203](https://github.com/Liuzedooong/OmniKVS/tree/h20-tp8-logs-20261203)。包括四有效正式组、首轮Strong超时失败、Strong15、两次prefix8、各次控制器/价格修复和后端验证。完整rev17 telemetry保留，没有为了缩小体积省略。H20代码分支不带这些大归档指针，只保留报告与索引。

`local_data_index.json`逐项给出数据分支文件名、源路径、原核验收据、用途/排除、字节数与SHA；独立数据分支另有`ARCHIVE_MANIFEST.json`。源原档仍完整保留在本机和远端。Git发布提交和LFS完成状态以交付收据为准。

## 口径与边界

模型为Qwen3.5-122B-A10B BF16，TP8/EP1/DP1/PP1；四组统一FA3+FlashInfer、冻结输入与物理预算。Raw/Naive/Full在224，Strong在230。客户端实际到达遵循同一固定名义时间与依赖/工具等待规则，实际提交时间随前序完成变化。计时包括窗内JIT；不从文件新增数推算JIT时长、不自行扣除。服务端缓存归因不是唯一token数，也不直接等于免去全部计算。

压缩采用实际HICHQ4：H256 Hadamard旋转后分组INT4，组长256和FP32 scale。卷积状态按实际原生布局保留。没有做自然语言质量基准，也没有把固定输出token数当相同内容。未运行十六卡正式实验。

价格为首用之后的条件近似：24K mapped留出误差4.96/5.85%、restore8.88%，但mapped训练点最大误差51.6%；恢复计时是get到首次观察ready的上界，冷首次0.5157秒独立保留，正式Full冷首用成本仍计入。不能用价格拟合替代真实端到端结论。

`inputs/wire.json.xz`无损保存冻结输入，解压后SHA为`f79837311947187c6b5f42bfa801af5c6da28b79a89cb9611ae1765d92ca8b3a`。`journals/`保存四组完整156结果表、请求合同、到达、配置及排空收据；outputs只作可逆gzip压缩。`analysis-code/`为本机生成分析和PDF的实际代码，原本机源路径保留在索引中。

## 在新目录复算核心指标

运行 `python3 analysis-code/recompute_packaged_results.py`，会核验压缩包和解压内容的SHA、冻结156条输入合同与输出长度，并从原始单调时钟复算吞吐、TTFT和JCT。只需Python标准库，不依赖这台电脑上的原始路径。原分析与制图代码同时保留。
