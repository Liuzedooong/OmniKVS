# H20 TP8 Full-v4 单轮正式结果（2026-12-05）

Full-v4：**143.286 tok/s**，**837.550s**；TTFT P95 **60.203s**，JCT P95 **91.009s**。相对锁定Strong-GG吞吐-1.638%；retraction 0次。

只有Full-v4新跑一次，全部224；三条基线原样复用，未加GPU短窗。CPU132项在本地及224通过；正式健康与各项性能目标以JSON为准，不为排名重跑。

本轮私有rolling准入为0；8rank相同的16个候选请求被无图代价门控拒绝，因此不能宣称已获得私有执行路径收益。最终tick census全部闭合；吞吐仍低于Strong-GG1.638%，三组分支跨度均慢于Strong-GG。

[中文PDF](results/h20-tp8-20261205/full-v4-report/OmniKVS-H20-Full-v4正式复测报告-20261205.pdf) · [指标CSV](results/h20-tp8-20261205/full-v4-formal/summary_metrics.csv) · [完整配置](results/h20-tp8-20261205/full-v4-report/actual_configurations_full.json) · [本地数据索引](results/h20-tp8-20261205/full-v4-report/local_data_index.json)

完整原始归档及全部本地QC已单独发布在results/h20-tp8-20261205/full-v4-formal；Full-v2/v3和三条基线原始收据保留。
