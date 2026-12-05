# OmniKVS evaluation master table

## §5.2 End-to-end serving

2×H200 NVL (TP2), Qwen3.8-27B. SGLang uses FA3 + FlashInfer 0.6.18 GDN. All workloads use 262,144 GPU KV slots/rank and 16 GiB Host/rank. SGLang uses 48 GiB shared SSD (40 GiB high / 33 GiB low).

| Workload | Arm | Span (s) | Throughput (tok/s) and Full Δ vs Strong-GG / True-Naive / vLLM / Raw | Avg / P50 TTFT (s) | Avg / P50 JCT (s) | H_eff (%) | SSD write / cleaner deleted (GB) | Restore ACK P50 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AgentX (182) | Raw (SGLang No Comp.) | 1295.69 | 41.10 | 134.61 / 144.90 | 150.56 / 160.12 | 0.38 | 391.85 / 346.63 | 173.73 |
|  | vLLM 0.33.0 | 1148.28 | 46.38 | 115.98 / 123.10 | 128.96 / 138.20 | 0.00† | — / — | — |
|  | True-Naive | 719.05 | 74.06 | 61.73 / 63.10 | 70.98 / 71.28 | 56.96 | 133.98 / 88.18 | 400.36 |
|  | Strong-GG | 667.54 | 79.78 | 61.69 / 60.36 | 70.40 / 67.97 | 66.51 | 103.56 / 60.17 | 135.42 |
|  | **OmniKVS (Full)** | **468.31** | **113.72 (+42.54% / +53.54% / +145.20% / +176.67%)** | **36.44 / 26.72** | **43.21 / 31.75** | **84.50** | **42.41 / 0.00** | **136.24** |
| SWE-bench Verified (196) | Raw (SGLang No Comp.) | 1307.30 | 26.63 | 138.79 / 151.42 | 152.44 / 159.77 | 4.77 | 332.82 / 264.93 | 106.95 |
|  | vLLM 0.33.0 | 1138.60 | 30.58 | 118.53 / 132.21 | 129.17 / 138.96 | 3.89† | — / — | — |
|  | True-Naive | 619.27 | 56.22 | 54.31 / 54.27 | 61.27 / 59.28 | 66.50 | 116.11 / 72.96 | 363.76 |
|  | Strong-GG | 827.21 | 42.09 | 81.82 / 81.76 | 90.43 / 90.15 | 54.97 | 150.97 / 94.88 | 137.62 |
|  | **OmniKVS (Full)** | **409.42** | **85.04 (+102.04% / +51.25% / +178.10% / +219.30%)** | **29.79 / 14.46** | **34.59 / 18.19** | **86.08** | **42.44 / 0.00** | **131.01** |
| BrowseComp-Plus (182) | Raw (SGLang No Comp.) | 1138.58 | 30.31 | 103.18 / 110.83 | 116.70 / 118.91 | 1.65 | 394.46 / 351.99 | 157.86 |
|  | vLLM 0.33.0 | 1009.44 | 34.18 | 89.40 / 98.45 | 100.25 / 105.19 | 0.55† | — / — | — |
|  | True-Naive | 559.11 | 61.72 | 32.50 / 31.25 | 39.26 / 36.91 | 69.22 | 88.16 / 41.21 | 408.20 |
|  | Strong-GG | 568.77 | 60.67 | 33.17 / 26.54 | 39.88 / 37.53 | 69.88 | 84.87 / 40.68 | 162.54 |
|  | **OmniKVS (Full)** | **439.73** | **78.47 (+29.35% / +27.15% / +129.56% / +158.93%)** | **22.61 / 16.62** | **28.24 / 22.95** | **83.82** | **40.33 / 0.00** | **167.15** |

- Throughput is output tokens divided by the whole replay span for every arm.
- AgentX uses SemiAnalysis block-hash-preserving token reconstruction. SWE-bench Verified and BrowseComp-Plus replay literal Exgentic v2 prompts.
- Strong-GG uses optimized GPU direct-batch HQ4 compression, periodic Mamba checkpoints, and legacy late prefetch with FA3 and GDN at the shared SGLang capacity.
- Strong-GG recorded 0 retractions, 0 refusals, 0 shortfalls, and 0 fallback events. L3 reissue caps affected 15 / 12 / 4 requests on AgentX / SWE-bench / BrowseComp-Plus.
- SSD traffic uses decimal GB. Capacity uses GiB.
- H_eff measures adopted cache tokens over input tokens where reported. † denotes an engine-reported vLLM cache statistic with its own accounting. — denotes a missing or inapplicable metric.
- Counts show refusals / shortfalls / retractions, plus L3 reissue-capped requests for Full. AgentX: True-Naive 0/0/0, Full 0/0/0/0. SWE-bench Verified: True-Naive 0/0/0, Full 0/0/0/0. BrowseComp-Plus: True-Naive 0/0/0, Full 0/0/0/0.
- True-Naive completed every request across the three workloads with zero refusals, shortfalls and retractions. Full had zero cleaner deletions on all three workloads.
- vLLM on AgentX, SWE-bench Verified, BrowseComp-Plus reports 262,950 startup GPU KV slots/rank. The usable-equivalent capacity matches SGLang after excluding the permanent null block.
- vLLM on AgentX, SWE-bench Verified, BrowseComp-Plus uses FA3 and FlashInfer 0.7.2.post1 GDN prefill with CPU offload. Effective cache hit rate counts GPU and Host hits.
- BrowseComp-Plus vLLM stored 839.07 GB and loaded 0.00 GB via Host offload.

## §5.3–§5.5 and cross-hardware evidence

| Evidence | Scope | Result |
| --- | --- | --- |
| §5.3 · F4 Codec | H100, 128K K/V and separate H200 service ACKs | 197.4 GB/s encode (9.0× original GPU, 13.9× CPU), 213.0 GB/s full restore (2.09×), 84.2 → 40.3 ms. H200 restore ACK speedups were 2.94× on AgentX, 2.78× on SWE, 2.44× on BrowseComp. |
| §5.4 · F5 Ablations | H200 SWE, 196 requests. H100 TP2, 3 warm + 4 measured requests. | Strong GG → Full avg JCT 48.38 → 28.30 s, avg TTFT 31.23 → 5.07 s on H100. H200 SWE Full achieved 85.04 tok/s. Removing boundary Mamba reduced throughput to 46.78 tok/s and triggered 80.47 GB of cleaner deletions. Legacy prefetch timing delivered 62.48 tok/s. Removing Host coordination delivered 84.71 tok/s. |
| §5.4 · F6 Planning | H100 controlled timing and cohorts | Host-bound return span 83.94 → 20.45 s. 24K 3-reader median step 43.57 → 34.04 ms. 3-waiter cumulative JCT 106.82 → 79.36 s. |
| §5.5 · F7 Generality | H100 TP2 matched window, HQ4 and Groupwise INT8 | Strong GG → Full mean JCT 48.38 → 28.30 s (HQ4), 48.32 → 28.64 s (INT8). |
| §5.5 · T3 Quality | H100 TP2, native / HQ4 / INT8 | Paired LongBench n=3 per task, HotpotQA F1 0.657 in all arms, GovReport ROUGE-L 0.315 / 0.297 / 0.305. Eight held-out SWE next actions, command-token F1 0.677 / 0.677 / 0.677. |
| §5.2 · H100 validation | BrowseComp-Plus r4, 72 requests, 2×H100 PCIe | True-Naive → Full 21.41 → 23.85 tok/s, P50 TTFT 22.56 → 20.97 s, P50 JCT 30.92 → 25.18 s, H_eff 55.09% → 64.95%. |

See [MANIFEST.json](MANIFEST.json) for input receipts and [figure sources](figures/sources.md) for figure-specific measurements and denominators.
