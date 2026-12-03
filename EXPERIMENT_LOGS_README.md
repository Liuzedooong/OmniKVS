# H20 TP8 四组完整实验日志（2026-12-03）

本数据分支保存28份原始 gzip 归档，合计4,458,556,797字节，通过 Git LFS 保存；未改写日志、未省略高体积 rev17 telemetry。报告、图表、实际配置、机器现场和可复查结果表位于同仓库 H20 分支的 `results/h20-tp8-fa3-20261203/`。

四组有效正式运行各156请求、225750输出token。完整归档及每个payload均已在本机按原SHA验证，每条SSE的DONE、token内容/数目及SHA也已验证。失败轮、价格补测、两次prefix8和后端独立验证分开保留，不混入有效正式性能。

`ARCHIVE_MANIFEST.json`逐项给出文件名、长度、SHA256、用途/排除记录及原本地核验收据。归档内部保留原始MANIFEST。源原档继续完整保留在执行机器和本机。

## 获取原始归档

使用已配置Git LFS的Git客户端检出本数据分支，按需要获取 `raw-logs/` 下的对象。只查看报告不需要下载这些大文件；H20代码分支不包含大日志指针。

```bash
git clone --single-branch --branch h20-tp8-logs-20261203 https://github.com/Liuzedooong/OmniKVS.git OmniKVS-experiment-logs
cd OmniKVS-experiment-logs
git lfs pull
```

四组计时窗口包含实际工具等待与窗内JIT；不删除慢请求、不混用首轮300秒超时失败结果，不把短前缀尾部负载差异解释为节点加速。
