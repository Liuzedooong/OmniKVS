# FA3 + FlashInfer GDN 完整参考实现（含 Full 私有混批旧 Triton 核修复）

本目录提供我们在 H200 上跑通并验证的 **FlashAttention-3 (FA3) + FlashInfer GDN (Prefill + SM90 Indexed Decode)** 参考实现，并且**已补齐 Full-v4 里遗漏的旧 Triton 核（`mixed_page_decode` / `multi_worker` / `rolling_private`）**，同时将所有几何与层映射参数化，直接兼容 **H200 TP2 (`Qwen3.8-27B`)** 与 **H20 TP8 (`Qwen3.5-122B-A10B`, SM90)**。

---

## 1. 为什么原版 H200 `Full-v4 (FA3+FI)` 在混批里被拖慢？（以及本提交修掉了什么）

我们在 H200 (`agentx-mixed200-12g-v2`, 相同 `393,216` GPU KV + `197` Mamba + `64G` Host + `144G` SSD) 上对比了旧 Triton 与新 `FA3 + FlashInfer GDN`：

| 系统 / 后端 | `final_sse_s` | Post-1050 吞吐 | All TTFT P50 / P95 | All JCT P50 / P95 | 7-Long-Ret TTFT P50 | 最长 SSE 停顿 | 状态 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Raw` (旧 Triton) | `8,489.65 s` | `19.48 tok/s` | `153.74 / 778.22 s` | `212.76 / 873.72 s` | `830.73 s` | — | 已实测 |
| `True-Naive` (旧 Triton) | `6,327.25 s` | `27.46 tok/s` | `90.52 / 307.10 s` | `128.85 / 375.45 s` | `205.60 s` | — | 已实测 |
| `Full-v4` (旧 Triton) | `4,739.76 s` | `39.27 tok/s` | `58.12 / 248.01 s` | `88.93 / 308.12 s` | `207.01 s` | — | 已实测 |
| `Raw` (FA3+FI) | `2,837.52 s` | `80.98 tok/s` | `33.75 / 136.49 s` | `59.04 / 151.97 s` | `111.81 s` | `25.75 s` | 已实测 |
| `True-Naive` (FA3+FI) | `2,402.16 s` | `107.10 tok/s` | `14.32 / 55.67 s` | `23.24 / 116.75 s` | `17.03 s` | `36.09 s` | 已实测 |
| `Full-v4` (仅普通路换 FA3+FI，旧控面) | `2,448.24 s` | `103.58 tok/s` | `9.79 / 88.60 s` | `18.12 / 120.38 s` | `88.60 s` | `21.71 s` | 已实测 |
| **`Full-v4` (本目录完整版：全 FA3 + 控面修复)** | **`2,257.68 s`** | **`119.89 tok/s`** | **`8.05 / 65.82 s`** | **`18.22 / 97.50 s`** | `58.16 s` | **`21.71 s`** | **H200 200-req 全量实测通过** |

原版 H200 试验只换了原生路径，在 `Full-v4` 里遗漏了 **3 处旧 Triton 回退**：
1. **`multi_worker.py::decode()`（`mixed_page_decode` 路径，实测触发 1,708 步）仍在跑旧 Triton 核**：一旦有私有读者活跃，混批里的普通同行和私有读者全部跌到 **`5.6–6.0 tok/s`**（比 FA3 慢 **15×**），导致 `Full-v4` 虽在 Prefill 赢了 `True-Naive` `191 s`（`335 s` vs `526 s`）、TTFT P50 赢了 `32%`，却在 Decode 多花 `+459 s`。
2. **`multi_worker.py::extend()` 与 `rolling_private.py` 仍在跑旧 Triton 核**。
3. **`triton_backend.py` 原先用全局 `bool(resident.ACTIVE)` 一刀切拦掉了普通批次**：即使当前批次里**没有任何私有行**，只要服务器上还有别的请求挂在 `resident.ACTIVE` 里，普通 decode / prefill 也会误退回 Triton。

### 本目录的完整修复（100% 消除上述旧 Triton 核）
- **`backend_study_fa3.py`**：
  - `decode()`：支持 CUDA Graph 普通 decode **+ Eager 普通 decode**，不再因全局 `resident.ACTIVE` 误杀普通批次（仅精确检查当前 batch 是否含私有行）。
  - `prefill()`：支持普通 prefill（含 BCG replay），同样不再被全局 `resident.ACTIVE` 误杀。
  - **`mixed_decode()`**：完整接管 `multi_worker.py::decode()`——
    1. 一次 batched `flash_attn_with_kvcache(..., return_softmax_lse=True, ver=3)` 跑完全部 `n` 行的原生段（所有普通同行 + 所有私有读者的原生 prefix/tail + sponsor borrowed pages）；
    2. 对多读者共享的 Host 展开 Q4 块（`attend_partial_rows`）用**单次 batched FA3** 并行服务所有共享读者，读一次 HBM 块；
    3. 对独立私有读者的 direct native view 块和 rolling Host 展开块（原生就是 `[count, 256, kv_heads, 256]` 4D BF16 布局！）逐块走 FA3（`causal=False, return_softmax_lse=True`），在 FP32 中用自然对数 `merge_state_triton` 精确归约；
    4. 每批次首层用零同步 `torch._assert_async` 校验所有原生槽位 256-page 连续对齐后缓存 2D `page_table` 复用到全部 dense 层。
  - **`mixed_extend()`**：完整接管 `multi_worker.py::extend()`（普通同行 `causal=True`；私有读者原生段 `causal=True` + 历史展开块 `causal=False` + FP32 LSE 归约）。
  - **`rolling_private_forward_fa3()`**：补齐单读者回退路径 `rolling_private.py`。
  - **动态几何**：从 `backend.num_head / num_kv_head / v_head_dim` 与 `full_attention_layer_id_mapping` 动态发现，**同时适配 H200 TP2 (`12Q/2KV/D256`, 16 层) 与 H20 TP8 (`4Q/1KV/D256`, 12 层)**。
- **`backend_study_gdn_decode.py`**：
  - 修复上游 SGLang 在 SM90（H200 与 **H20 同属 SM90 Hopper**）上 `use_state_pool = sm_major >= 10` 导致走 `ssm_states[cache_indices]` gather/scatter 时，CUDA Graph padding `-1` 误改写最后一个有效 Mamba 状态槽的问题；直接调用 FlashInfer FP32 `T=1` indexed pool API，并把 capture dummy slot `0` 映射为 `-1` 跳过。
  - **动态几何**：自动校验 `(q/k: [B,1,HK,128], v: [B,1,HV,128], pool: [S,HV,128,128])`，无硬编码（TP2 `8K/24V/48层` 与 H20 TP8 `2K/8V/36层` 均可直接用）。
- **`backend_study_gdn_prefill.py`**：
  - 配合 `--linear-attn-prefill-backend flashinfer` 保留 `extra_buffer` 中段状态跟踪与稀疏走核见证（动态 GDN 层数）。
- **`patch_worker.py`**：
  - 对本仓库 `runtime/arms/full/overlay/...` 与 `vendor/sglang-runtime.tar.gz` 全部 **12 个文件**锚点校验的 patcher，覆盖：
    - **数据面（9 文件）**：`full` 臂的 `triton_backend.py`、`multi_worker.py`、`rolling_private.py`、`decode_cuda_graph_runner.py`，stock 臂（`raw`/`naive`/`strong-gg`）的 `triton_backend.py`、`decode_cuda_graph_runner.py`，以及共享的 `prefill_cuda_graph_runner.py`、`gdn_backend.py`、`gdn_flashinfer.py`。
    - **控制面（3 文件，`full` 臂必打）**：
      - `patch_full_ceiling_guard`：修复 `allow_rolling_shape` 仅查 `running_batch.is_empty()` 导致原生装得下的大请求（如 `235k <= 393k`）在异步释放空窗期误进 `5.1 tok/s` PCIe 流式 decode 的 bug（新增 `exceeds_pool and running_batch.is_empty() and not adder.can_run_list` 守卫）；将旧 Triton 的 `BACKFILL_NS=25s / HOLD_S=30s` 调整为 H200 实测最优的 FA3 默认 `16s / 15s`（支持 `OSDI_BACKFILL_NS` / `OSDI_HOLD_S` 覆盖）；新增与 SGLang `PrefillAdder` 对齐的 EASY-Backfilling 影子时间函数 `head_shadow_steps(head, running_batch, allocator, new_token_ratio=0.7)`（同时计入 `len(output_ids)`、`new_token_ratio` 预留与 256-token page 对齐）。
      - `patch_full_rolling_capacity_cost`：将 `MAX_HOLD_S` 从 `30.0s` 调整为 FA3 默认 `15.0s`（支持 `OSDI_MAX_HOLD_S` 覆盖，其余 4 个步耗参数仍从 `OSDI_H20_WAIT_PRICES` 动态读取）。
      - `patch_full_scheduler`：在 `hard_sweep_changed` 与 `get_new_batch_prefill` 接入双卡/多卡 `tp2_unanimous` 一致性保护的 EASY-Backfilling 影子时间守卫（传入 `self.new_token_ratio_tracker.current`，当运行中长请求物理阻塞队头时，允许 `req_left <= 0.8 * shadow_steps` 的短后继继续利用空闲原生 KV 槽，彻底消除队列空转且保证零饥饿）。

---

## 2. H20 TP8 (`Qwen3.5-122B-A10B`) 接入要点

1. **环境变量与启动参数**：
   - **保留** `--attention-backend triton --prefill-attention-backend triton --decode-attention-backend triton`（切全局 `fa3` 会丢掉 Full 的私有分流与 missing-suffix 图入口！FA3 是在 `triton_backend.py` + `multi_worker.py` 内部接管的）。
   - **设置** `SGLANG_USE_SGL_FA3_KERNEL=1`（强制使用镜像内 `sgl-kernel` FA3，避免外网拉 HuggingFace `kernels-community`）。
   - **修改** `--linear-attn-prefill-backend flashinfer` 与 `--linear-attn-decode-backend flashinfer`。
   - 将本目录（`backend_study_fa3.py`、`backend_study_gdn_decode.py`、`backend_study_gdn_prefill.py`）放入 worker 可导入路径（`PYTHONPATH`）。
2. **必须重标定 `prices.json`（非常关键！）**：
   - 换成 FA3+FI 后原生 decode 步耗时从 Triton 时代大幅缩短，旧 Triton 标定的 `OSDI_HISTORY_PLAN_PRICE` / `OSDI_ORDINARY_PRIVATE_PRICE` 会过度延迟长回归（H200 上表现为 7 条长回归 TTFT P50 偏高）。换完后端后先在 H20 上用小样本标定一次新代价表。
3. **GPU 验证状态与 H20 上线前短窗门槛**：
   - **H200 GPU 200-req 全量实测已全部通过**：包括普通路径 FA3 prefill/decode、**Full `mixed_decode` / `mixed_extend` FA3**、FlashInfer GDN prefill + SM90 indexed GDN decode，以及全部 3 处控制面修复（`Raw` `2,837.52 s`、`True-Naive` `2,402.16 s`、**`Full-v4` `2,257.68 s` / `119.89 tok/s` / `debt_lost=0` / `7/7` SSD 精确采纳 `26.35 GB` / 零超标 PCIe 流 / 零 Triton 回退**）。
   - **H20 TP8 (`Qwen3.5-122B-A10B`, SM90) 接入前短窗验收**：本目录已通过全部 12 文件锚点校验与 TP8 几何 CPU 数值单测；H20 接入后先跑短窗确认：
     1. `residency.jsonl` 出现 `backend_study_fa3_private_decode_enqueued` / `backend_study_fa3_decode_enqueued` / `backend_study_gdn_decode_enqueued` / `backend_study_gdn_prefill_enqueued` 且层数全齐（12 dense + 36 GDN）；
     2. 混批私有读者输出与 Triton 对照数值合理、零 NaN / 零崩溃、显存峰值可控；
     3. 确认 `Full vs Naive` 与 `Naive vs Raw` 优势仍在后，再全量切换 4 臂。

---

## 3. 本地自检命令

```bash
python3 -B backend-study/fa3-flashinfer/patch_worker.py --verify-repo
python3 -B -m unittest -v backend-study/fa3-flashinfer/test_fa3_flashinfer_reference.py
```
