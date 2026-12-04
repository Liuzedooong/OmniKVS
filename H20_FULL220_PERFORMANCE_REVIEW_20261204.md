# Full220正式组性能异常与完整日志交接

本次224的Full没有拿到整体性能优势：吞吐140.923 vs Naive141.953 tok/s；平均首字23.530 vs21.699秒，P95首字96.427 vs61.161秒；3组完整分支耗时均值466.429 vs445.208秒。两组均为同一套220请求/120009输出token，同机同物理预算，完整归档均已在本地重算核对。

请从[中文分析交接与问题说明](results/h20-tp8-20261204/full220-review-20261204/README_中文.md)开始。

- [逐请求对照CSV](results/h20-tp8-20261204/full220-review-20261204/comparison/paired_requests_220.csv)
- [退化最大的20条请求](results/h20-tp8-20261204/full220-review-20261204/comparison/worst_ttft_regressions_20.csv)
- [指标表](results/h20-tp8-20261204/full220-review-20261204/comparison/metrics.csv)与[分支汇合表](results/h20-tp8-20261204/full220-review-20261204/comparison/branch_joins.csv)
- [完整原始归档，Git LFS](results/h20-tp8-20261204/full220-review-20261204/archives/)与[哈希索引](results/h20-tp8-20261204/full220-review-20261204/archive_index.json)
- [实际采用补丁](results/h20-tp8-20261204/full220-review-20261204/patches/adopted/)与[实际运行配置](results/h20-tp8-20261204/full220-review-20261204/configuration/comparison_configuration.json)

本次只追加证据与交接文件，不改当前运行源码或实验队列。230短窗25.8%的数值不能替代这次正式结果；文档已说明负载差异及Naive短窗存在首次编译的限制。
