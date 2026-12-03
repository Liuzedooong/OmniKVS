# H20 r8 现场修复与 attention 诊断

根目录运行代码现已整合实际 `repo-full-v3-r8` 的环境适配、ACK 关联、模型几何、reference-off 安装合同和 successor 夹具修改。`INTEGRATION.json` 记录从现场导入文件的 SHA；历史补丁保留原貌，基点各不相同，不应在已整合的代码上再次叠加。

本次还将旧 import 路径的 `resident/missing_suffix/geometry.py` 改为从 `osdi_tp8_geometry` 和实际 slab 配置取值，避免遗留 16/4/24 与固定 448 MiB 常量。主路径实际模型为 L12/H1/QH4。CPU 几何检查通过，包括真实帧大小及错误 layer map 的拒绝；没有把 CPU 检查当作新的 GPU 验收。

## 诊断复现范围

四个 `*.py.patch` 是相对整合后 r8 的独立诊断变更，采用 `git apply -p1`，应在隔离检出中应用。它们保留原资格检查，新增 `OSDI_TP8_ATTENTION_DIAGNOSTIC=1` 时的只读 attention 对照；没有部署到默认生产代码。`candidate/` 保存对应的两个顶层文件以便复查。`test_attention_observer.py <诊断检出目录>` 在安装了 PyTorch 的 CPU 环境测试行序、padding、12 层、边界及故障可见性；`summarize_attention.py` 提供完整本地收据的只读汇总。

实际 `r8-attention-diagnostic-v01` 完成原 13 请求：8 rank 各 732 条记录（61 forward × 12 层），普通同行输出索引覆盖 4–63。同 Q/native K/V 下 BF16 mismatch 和 max_abs 均为 0，实际和 stock split 相同。此次完整输出仍与旧 Full 一致，相对 independent 仍在四条 pure-peer 的 698/26/30/18 位置首次分歧。整包和 92 个 payload 已在本地 SHA 校验，见 `local-verification.json`。

以上只证明观测范围内的局部 attention 对照一致，不证明所有算子、所有输出步或两个运行的完整前状态一致。用户于 2026-12-03 授权下一步做 independent 自身的一拍混批错位对照，并据其证据采用“12 层同态 attention + 全部私有读者输出一致”的新资格标准；当前提交只同步现场代码和诊断，尚未据未经完成的错位对照改写门禁。

## 验证

- `python3 review_test.py`：启动路由、因果释放时钟、Triton 编译记录、收据关联及原审计回归通过。
- `python3 check_resident_geometry.py --package . --resident runtime/arms/full/overlay/analysis/osdi-agent-resident-service-20261123/engine/resident.py --cpu-import-stubs`：通过。
- 历史 CPU attention 诊断测试结果原样保存在 `cpu-test-result.json`；本次没有重复启动 GPU 测试。

raw/naive 中同步的改动是观测 PID/rank 的补全，不改变其缓存、准入或压缩策略。后续 Strong-GG early、warm-cache 测量和新后端实验另行记录，不能混入旧 r8 结果。
