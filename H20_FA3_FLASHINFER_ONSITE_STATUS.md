# H20 TP8 FA3 + FlashInfer 现场接入（尚未放行正式实验）

2026-12-03，Qwen3.5-122B-A10B，224 八卡。此分支是实验候选，不替代 H20 已有稳定收据。

以 H20 7faca01 的现场包为基础，接入 fa3-flashinfer-reference 的 fc8132b288ec69d19f6bf565d4bd1d5bf6311860。四臂均保留 Dense Triton 外壳并启用 FA3、GDN prefill/decode 使用 FlashInfer；Full 同时应用私有路径及三个控制面补丁。保留原物理预算与原 raw 策略，Strong-GG 为 early。

已修复两项现场问题：
- CUTLASS 已安装，但容器通过 PYTHONPATH 接入包目录，未执行其 .pth；显式加入已有 dsl_packages 路径即可，不修改训练环境、不重复安装。
- rank-ready 检查遗留全部后端必须 Triton 的断言。改为明确检查冻结配置，GDN 实际 selector 必须 FlashInfer；Dense 外壳仍必须 TritonAttnBackend，几何和内存核验不变。

实际验收：8 项参考 CPU 单测、八卡 NCCL/HBM、四臂物化检查通过；FA3 真 GPU 小测试及 GDN padding、CUDA Graph 状态保护通过。FA3 对 FP32 SDPA 再舍入 BF16 的最大绝对差 0.0078125，未声称逐位相等。完整模型 v03 已成功进入私有混批请求，但旧验证器仍将普通行 FA3 与 stock Triton 逐位比较并触发失败；v04 改为相同 FA3 内核、独立重建 stock CSR/stock padding 的逐位参考，FP32 共享行标准未变。v04 private/mixed 诊断仍在进行，尚无正式新后端四臂结果。

失败版本 v01/v02 日志已本地归档并逐文件 SHA 校验。230 的旧 Triton 先导四窗口已全部本地备份，449 个 payload、76 条 SSE、四次八 rank 排空记录完整；这些先导数据不能混作新后端正式对照。

待解决：完整模型私有混批走核与数值；同后端普通行参考（旧 verifier 仍用 Triton，正在审查）；新后端 H20 时间成本实测及留出检查；多闭合 AgentX 会话持续压力定档，然后同输入、同物理预算完成四臂。禁止沿用旧 Triton prices 冒充标定。无需再次请求用户许可。


## 16:09 后续修正

v04 的 27 条 private/mixed 请求与八 rank 诊断通过，同 FA3 普通行逐位一致；但走核检查揭示 Full 普通路径仍是 Triton：现场接入只改了 launch-source 副本，漏改实际 import 的 env/sglang 包副本。这是接入遗漏，不能宣称完整 FA3 验证成功。v05 同时修改实际 Dense/graph 包文件和保留副本，overlay 预检新增实际导入源码含 FA3 挂钩的断言。GPU 重新验证进行中；所有旧结果与失败保留。
