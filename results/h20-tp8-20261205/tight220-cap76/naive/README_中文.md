# tight220：naive

吞吐135.354385 tok/s；总耗时886.628088s；TTFT P50/P95 122.251879/301.440386s；JCT P50/P95 136.044906/329.436532s。

retractions=0；SSD实测峰值51.856846 GiB；cleaner删除19批/593168条文件记录，删除文件逻辑大小合计279194763264 B（279.194763 GB）。删除字节是原生os.stat.st_size之和，不是累计实际写入量；峰值是专属缓存目录du已分配块。本阶段现行继续条件：True；原始QC见GATE_RESULT.json，存在ANALYSIS_GATE_RESULT.json时以分析侧附加条件控制后续。

完整原档已在本地逐块/整包及payload验SHA，原始SSE、时钟、DAG、物理排空与8rank退出独立核验。本次只发轻量结果与本臂实采机器情况；完整本地MECHANISM_VALIDATION保持不变，删除明细的本地SHA、原日志SHA和大档LFS状态见SSD_deletion_records_detail。当前原包状态：pending_LFS_upload。Strong-GG提供新cap76高压基线，后续按实际gate依次Full、Naive、同cap76 Raw；均为完整220条正式负载，不追加相同基线测量。全部同一f39d9cce输入、76/48/38GiB SSD、GPU/Host预算；不混入旧0.55指标。
