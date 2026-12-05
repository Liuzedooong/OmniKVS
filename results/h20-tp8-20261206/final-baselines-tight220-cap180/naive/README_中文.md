# 原版naive：同预算最终对照

h20-20261206-final-baselines-tight220-cap180-naive-v01：220请求/120009输出；136.103539tok/s，881.747827s。

f39d9cce冻结输入；Host10240MiB/rank、pool_arg8、SSD180/140/96GiB、KV393216/Mamba197；原版v09运行时代码未改、每臂冷编译、ReadyHold off。

本地原档与payload SHA、SSE/原时钟/DAG、预算与8rank退出按原协议核验；cache命中/请求回退保留真实结果，不据排名优化或重跑基线。本次先发布轻量结果，原包LFS状态见MECHANISM_VALIDATION.json。Round18顺序Naive->Raw，每臂QC/轻量/完整LFS完成后自动接续。Full-v9和Strong-GG锁定复用，原Full Gate不改。
