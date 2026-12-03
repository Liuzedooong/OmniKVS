# H20 两节点分工与正式测量口径（2026-12-03）

224 顺序收集同一节点上的 raw、naive、Strong-GG，Full 完成新的资格检查后补入；230 只负责 independent 自身混批错位诊断及新后端探索。两个节点不重复采集同一整套正式结果。

## 编译缓存与历史缓存必须分开

各臂先运行完整冻结窗口，保留冷启动记录并产生本臂编译缓存；随后用新模型进程、空 GPU/Host/SSD 历史和相同物理配额重放。`run.py replay --triton-cache-seed <本臂已排空的旧 lane>` 只复制 `triton/` 编译文件，不复制历史、请求结果或模型运行状态。它校验配置、实际部署代码、后端参数和 arm，并记录逐文件 SHA。`OSDI_PRIVATE_TRITON_MODE=cold` 继续关闭发行包自带的异机私有编译种子；本机相同模型/源码产生的普通 Triton cache 命中不受这个开关阻止。

预热后的窗口仍可能遇到新形状编译，须查看 `triton-replay.json` 的 before/after 差分，不能只凭启动选项宣称零 JIT 或稳态。冷、预热结果分别保留，不从时延中事后扣除估计编译耗时。raw 的缓存和调度策略不变，未命中仍是有效观测。

## 五项检查的当前判断

1. **rolling 容量：**384 MiB slab、每侧帧 409,600 B、70% 系数给出 344 页，即 88,064 个 missing token。Host 命中 134,656 个 token 不自动等于 rolling 的 `shape.missing`；正式 Full 必须统计真实 missing 分布和 `exceeds_gpu_slab_rolling_cap`。尚未更改池大小或强行提高上限。若调整 Full 工作区，必须同时交代四臂相同物理预算下的容量取舍。
2. **JIT：**新增上述同臂编译缓存种子，完整保留冷启动对照和实际新编译证据；不混淆缓存历史预热。
3. **价格：**已检查的 r8 启动没有传 `--prices`，`rolling_capacity_cost._prices=None`，所以相关价格驱动的 bounded-wait 分支关闭，并非已证实沿用 27B 系数。尚无通过证据引用核验的 H20 122B 四系数表。Full 正式运行前需完成标定或明确标为未标定版本，不能把零/猜测系数写成实测。
4. **Strong-GG prefetch：**依用户新要求，将 Strong-GG 从 late 改为 early，实际环境和 manifest 策略标签一并更新。raw 仍为 late，naive/Full 仍为 early。旧 late 结果保留。early 不保证性能排序，任何倒挂都应如实报告。
5. **SSD 与私有发布：**保留 96 GiB 配额、80/64 GiB cleaner 水位。统计正式窗口实际写入、淘汰和回访；不为制造命中修改 raw。私有请求未晋升即结束的安全保护保留，统计影响，不把延长发布者夹具视为修复。

## 资格与新后端

用户已授权在独立混批错位对照后采用 12 层同 Q/K/V 数值检查与全部私有读者序列一致的新门禁，旧普通 peer 的完整输出差异仍保留。局部零误差并不能独自证明所有模型算子无问题；对照是否确实改变一拍、是否产生漂移，以实际轨迹为准。

FA3 + FlashInfer GDN 需要核查 Full 私有图的接口适配。当前 H20 实现仍直接使用 Triton metadata/CSR，不能仅修改 CLI 并取消类型检查。230 单独探索 full/naive/raw 的相同后端短窗；两项优势成立后，四臂统一切换并重新固定版本，旧 Triton 结果单列。H200 的收益不能直接作为 H20 的已测结论。
