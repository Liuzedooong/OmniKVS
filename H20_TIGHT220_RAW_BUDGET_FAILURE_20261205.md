# tight220 正式负载：Raw物理SSD容量失败

**Raw已完成220/220，但SSD峰值66.432640GiB超过56GiB（18.63%），不能作为合格同预算基线。Strong-GG / Full-v5 / Naive均未启动，当前没有Full胜负结论。**

963次采样中62次越界；5秒异步清理不能保证写入突发不越界，56GiB当前仅触发记录，没有写前共享预留/背压。配置56/HIGH48/LOW38正确，非全盘计量、PID混合或已删除打开文件误算。

诊断时钟899.746s / 133.381tok/s，1次retraction；不列为合格基线，不为性能排名重跑。161816089B原档及498文件完整本地验SHA，完整原档与两次零请求启动记录已单独LFS上传。原QC失败保留，旧220/0.55与Full-v2/v3/v4未动。

[两页中文PDF](results/h20-tp8-20261205/tight220/raw-budget-failure-report/OmniKVS-H20-tight220-Raw容量失败说明-20261205.pdf) · [轻量CSV/JSON与源码证据](results/h20-tp8-20261205/tight220/raw-budget-failure/) · [实际配置](results/h20-tp8-20261205/tight220/raw-budget-failure-report/actual_configurations_full.json) · [数据索引](results/h20-tp8-20261205/tight220/raw-budget-failure-report/local_data_index.json)

224已恢复原显存占位并独立验证8卡仅原holder、利用率0，已通知执行侧可用；MoE环境未改，230未使用。

建议先确认是否允许四臂共同存储层增加写前容量预留/背压；它会改变基线公共存储行为，与“保持原版”有范围冲突，尚未实施。具体范围与验收见报告附件。
