# Full-v2 四项合体改进

本目录保留用户授权的合体补丁、完整候选源码和针对性CPU核验。原Raw、Naive、Strong-GG的220请求结果锁定复用，见`../final220/`，不重跑。所有GPU调试和正式实验只用224，230不参与。

代码改进与短窗调试由GPT-6 Astra max负责；短窗通过后，GPT-6.1 Sol max接管224单轮正式Full-v2及回传。当前PATCH_READY是CPU就绪收据，不宣称GPU或正式性能已通过。实际短窗阶段为`n224-full-v2-short-v01`，同一worker只跑仓库既有pure窗口10请求；它是机制覆盖，不进入220请求吞吐对照。

四项改动作为一个版本实施：

1. 私有rolling按实际物理驻留及总额外decode代价准入。384MiB GG slab、K/V各409600B/frame、256 token/page、70%驻留得到88064 token物理上限；在线remaining不超过384、`remaining × missing × 已载mapped_extra <= 10s`。HOLD/MAX_HOLD为12秒，原90秒等待扩展同步使用12秒deadline。未用事后输出长度或RID特判。
2. 仍有效等待者保留Host准备计划；尚未使用的GPU额度暂存释放，真正使用前按原896MiB/4票额度重新申请。离队、前缀变化、CRC失败和DMA完成的所有权释放保持真实语义。
3. 队头等待18秒或被实际录取绕行3次后进入drain-for-head，停止继续backfill；更换真实队头时重置预算。
4. 成功逐帧重复日志采用精确阶段计数及按ticket批量紧凑记录。保留原ACK所需的身份与时间，读取时展开并交原ACK判断；abandoned、CRC、credit、错误和rolling准入/绑定事件仍可审计。

57项CPU合同通过，包含真实v1票据的472帧、14个最终ACK：原记录与紧凑展开后的ACK结论一致。CPU证据不替代GPU短窗结果。Raw/Naive/Strong-GG的物化有效文件分别5180/5182/5150个，逐文件SHA及完整启动命令、环境和profile均与v06相同；新共享接线仅改变Full有效运行。

`FULL_V2.patch`相对冻结v06；完整候选为`archives/source-h20-v07-full-v2.tar.gz`，由Git LFS保存，SHA256为`82fc4139daaeb867b43276d8819e320b650dd600500b7105e29bd57ec46468d3`。拉取LFS后先核验`SOURCE_V07_FULL_V2_MANIFEST.json`；只见LFS指针不代表完整源码已落地。原v06源码及Full-v1数据保留在`../full220-review-20261204/`及`../final220/`。

正式输入仍为原220/0.55，SHA256 `06426b8374ba3b539aacfb866170ee37f9b1277434e6ee1caf1e3246a9fd2076`，模型、FA3+FlashInfer和物理预算保持。四项是合体改进，性能变化不能拆成四个独立因果收益；新性能行只在完整原始归档本地核验后形成。
