FA3＋FlashInfer四臂共同持续回放候选 v01（仅本地生成/验证，未运行GPU）

wire.json：156请求，15,808,320输入token，225,750输出token，86,475,964字节。
SHA256 f79837311947187c6b5f42bfa801af5c6da28b79a89cb9611ae1765d92ca8b3a
固定seed20261203。28条不同原始trace：4个闭合fork、8个return窗口、16个ordinary peer链。全部排除此前plan-v01/v02的9条trace；无19请求窗口复制。4个fork按合格候选共享前缀长度四分位取样，合格范围18–35调用且源span<=600s；return gap30–180s，peer span15–90s。记录这些范围以明确覆盖边界，不声称原始全体分布的无偏采样。

plan.json保存原始trace ID、begin/end及独立窗口offset；source-selection.json固定源SHA、builder SHA、选择过程；projection.json为源时钟投影；VERIFICATION.json为实际CPU检查收据。build_candidate.py＋frozen-builder保存生成逻辑（目标wire已存在时拒绝覆盖）。verify_candidate.py可复核源SHA、完整调用长度、全部因果边/工具等待及生产validate_replay合同。全局仅平移最早起点到0，不缩放内部边/输出。不同原始会话使用不同salt，避免伪造跨会话前缀共享。

源时钟跨度1161.892s，最后计划到达1145.803s；投影峰活跃6请求，唯一token压力峰984832，为原生393216池的2.505倍；超过原生池176.479s，fork双reader与ordinary重叠78.480s，其中51.951s超池。8个return的间隔37.132–110.086s，间隔内不同请求累计占用为原生池0.917–1.943倍。窗口按四个独立到达episode持续滚入，不在每个episode重启服务或清空缓存。

这些是source_clock_projection，不是实际吞吐、并发或持续超池的证明。相较单19请求先导，输出量7.627倍，不能按19.36分钟源时钟假定实际可在该时间完成，也不能据此使用剩余230租约开启长窗。实际运行需报告offered/actual arrivals、队列/全长完成/最终排空；四臂共用同wire和物理预算，FA3＋FlashInfer后端统一，冷/同臂编译缓存条件单列。

验证结果：156请求、28独立窗口、140因果边、4join，全原始输入输出长度与工具等待保留；生产wire validator通过；尚未GPU运行。
匿名block哈希转换为确定性合法token，保留结构/共享/长度，不是自然语言任务质量评测。
