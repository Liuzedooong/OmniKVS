# 224 合体机制短窗：实际结果

Full-v2 v07只跑了一次仓库既有pure阶段：2 seed、2 turnover、4 incumbent、2 reader，同一worker共10请求。2026-12-04 16:31:02北京时间结束，10/10、4596输出token、0 retraction，8rank预算和物理排空通过，原holder恢复。它是功能覆盖，不是220请求吞吐行。

两条reader在全部8rank真实发生`missing_suffix_admitted/bound/released`，每类16条，代表2个请求而非16个请求。按同PID/RID的准入到释放记录计算：reader0为9.6411–9.6417秒，reader1为4.4238–4.4241秒；这是CPU观察到的完整私有生命周期，包含等待与执行，不是GPU内核计时。

`rev15_restore_prepare_queued`、GPU额度park和reacquire各16条；重用已准备的票据而未增加CRC准备。8rank原ACK核验均通过；精确census与完整Host日志展开后的逐事件计数一致。事件census和原始行数是不同口径，不能相加或以行数变小宣称工作减少。

18秒/3次绕行的队头阈值在此窗没有触发，只有已记录CPU边界合同覆盖，不虚构GPU触发，也没有因此再加窗口。继承短窗控制器没有逐PID OS退出码查询；实际stage返回0、8rank新鲜物理排空、5次无GPU上下文观察及holder恢复均保留。此缺口不被写成“每rank退出码均0”。正式使用其自身运行收据。

完整原归档136文件、59,856,481字节，SHA256 `cccec6e7616908fa432f2ee5f741762f628169b8b06b2444c0d51181bdf95560`，已完整下载到本地并逐payload核验。`archives/224-Full-v2-short-v01.tar.gz`通过Git LFS保存，原始清单见`manifest.json`和`verified.json`。候选源包仍为82fc4139…68d3，与GPU实测相同，没有为分析改版。

`SHORT_VERIFIED.json`是本轮验收；`SHORT_WITNESSES.json`为实际事件及行号；`SHORT_ROLLING_LIFETIMES.json`为逐rank生命周期；`SHORT_ACK_AUDIT.json`和`SHORT_CENSUS.json`保留完整核验。Astra max已经停止224操作并将所有权明确交给既有Sol max，只在224单跑一轮Full-v2完整220/0.55，三基线复用。
