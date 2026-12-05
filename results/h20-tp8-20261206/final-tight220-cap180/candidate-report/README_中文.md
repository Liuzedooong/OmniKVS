# H20 TP8 tight220 / CAP180 四组报告

状态：候审：等待分析侧明确Verdict: DONE。

[中文PDF](OmniKVS-H20-tight220-CAP180-Full-v9-最终报告（候审）.pdf) · [全部实际配置](actual_configurations_full.json) · [本地原档索引](local_data_index.json) · [方法相对变化](method_comparisons.csv)

|方法|吞吐 tok/s|总耗时 s|TTFT P50 / P95 s|JCT P50 / P95 s|回退|
|---|---:|---:|---:|---:|---:|
|raw|117.449561|1021.791812|134.983430 / 353.468498|158.857550 / 383.234609|0|
|naive|136.103539|881.747827|118.960278 / 294.712259|133.499953 / 324.453617|0|
|strong-gg|138.928462|863.818673|114.852525 / 290.914293|130.898381 / 322.645625|0|
|full-v9|162.669824|737.745927|89.008819 / 260.632196|105.252954 / 277.222561|0|

统一Node224八张H20、Qwen3.5-122B-A10B、FA3+FlashInfer、冻结220请求/120009输出token；wire=f39d9ccec0ac1ad47dd8b6eb06d3af0255d0a5db206820f08fdf3f594ba856bd。GPU KV393216/rank、Mamba197/rank、Host10240MiB/rank（hicache实参8）、SSD180/140/96GiB。

Raw/Naive/Strong-GG保持原版源码；Full-v9内部AGED-SPF alpha2048，CLI仍为fcfs，不能宣称四臂内部调度相同。Full-v9 rolling本轮精确准入0，不能将组合收益归因rolling。原Full Gate14/16，SSD两项false原样保留；分析侧Round18锁定Full，不等于原目标全部完成。

每方法一轮组合实现，没有独立因果消融、重复显著性或留出负载验证；固定输出token重放不验证文本质量。客户端SSE chunk间隔不是逐token/kernel时间。cleaner删除量是删除文件逻辑大小，不是物理写入量。

Full-v5至v8、CAP56/CAP76/旧0.55和230数据仅作历史，不混入四臂主表。COUNTER_SCOPE_NOTE解释正式220与队列221；SOURCE_METADATA_NOTE记录历史决策JSON的陈旧展示字段，实际源码以READY和SHA为准。

全部原包已先落地Mac并核整包/payload SHA，再独立QC；完整原档及全部分析已各自LFS发布，准确Git commit/本地路径见local_data_index.json。本目录包含逐页渲染和人工视觉验收记录。
