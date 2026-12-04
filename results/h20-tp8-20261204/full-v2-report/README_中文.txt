Full-v2 中文复测报告（运行健康失败的完整观测；文档复核另记）

主结论：Full-v2未达到本轮目标，1次真实retraction导致健康失败。
唯一正式220/220、120009输出完整保留，三条基线复用；Full-v1仅历史。
本目录只做本地报告，无GPU、算法改动或新实验。

先看中文PDF；summary_metrics.csv为5行总表（含历史）；
per_request_metrics.csv为5×220完整逐请求，branch_join_metrics.csv为15行；
cache_metrics.csv、mechanism_census.csv、log_file_sizes.csv分别对应采用/事件/体积。
actual_configurations_full.json含实际所有命令/env/profile/host、硬件与软件收据；
configuration_index.json给出当前Full-v2原配置绝对路径及SHA。
source_scope_proof.json记录v07的Full有效变化与三基线物化全等证明。
local_data_index.json聚合原18份和新2份归档，核验成功不等于实验通过。
evidence/为独立QC、原ACK、短窗、source范围和Astra只读诊断证据。
所有数据来源于本地完整SHA+逐payload校验原档；详见原始manifest。

本文只研究BF16推理与INT4缓存；没有FP4训练、loss或生成质量比较。
客户端SSE输出包间隔不是GPU逐token时间或全机停顿。
未知项不按零计；CPU同RID重复不自动解释为无效ticket重做。
一次合体运行不能拆各项修改的因果贡献；性能差不触发重跑。
