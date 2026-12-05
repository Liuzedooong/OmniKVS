# tight220：full-v5

吞吐147.275107 tok/s；总耗时814.862758s；TTFT P50/P95 93.546703/286.637542s；JCT P50/P95 114.744164/308.929464s。

retractions=0；SSD实测峰值140.049965 GiB；cleaner删除1批/124160条文件记录，删除文件逻辑大小合计52571668480 B（52.571668 GB）。删除字节是原生os.stat.st_size之和，不是累计实际写入量；峰值是专属缓存目录du已分配块。本阶段现行继续条件：False；原始QC见GATE_RESULT.json，存在ANALYSIS_GATE_RESULT.json时以分析侧附加条件控制后续。

完整原档已在本地逐块/整包及payload验SHA，原始SSE、时钟、DAG、物理排空与8rank退出独立核验。本次只发轻量结果与本臂实采机器情况；完整本地MECHANISM_VALIDATION保持不变，删除明细的本地SHA、原日志SHA和大档LFS状态见SSD_deletion_records_detail。当前原包状态：pending_LFS_upload。Strong-GG提供新cap180高压基线，后续按实际gate依次Full、Naive、同cap180 Raw；均为完整220条正式负载，不追加相同基线测量。全部同一f39d9cce输入、180/140/96GiB SSD、GPU/Host预算；不混入旧0.55指标。
