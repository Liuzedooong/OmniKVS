# tight220：strong-gg

吞吐135.223364 tok/s；总耗时887.487168s；TTFT P50/P95 120.320795/307.083071s；JCT P50/P95 134.749189/335.555686s。

retractions=0；SSD实测峰值51.317986 GiB；cleaner删除19批/608560条文件记录，删除文件逻辑大小合计286466375680 B（286.466376 GB）。删除字节是原生os.stat.st_size之和，不是累计实际写入量；峰值是专属缓存目录du已分配块。本阶段继续条件：True，逐项见GATE_RESULT.json。

完整原档已在本地逐块/整包及payload验SHA，原始SSE、时钟、DAG、物理排空与8rank退出独立核验。本次只发轻量结果与本臂实采机器情况；完整本地MECHANISM_VALIDATION保持不变，删除明细的本地SHA、原日志SHA和大档LFS状态见SSD_deletion_records_detail。当前原包状态：pending_LFS_upload。Strong-GG提供新cap76高压基线，后续按实际gate依次Full、Naive、同cap76 Raw；均为完整220条正式负载，不追加相同基线测量。全部同一f39d9cce输入、76/48/38GiB SSD、GPU/Host预算；不混入旧0.55指标。
