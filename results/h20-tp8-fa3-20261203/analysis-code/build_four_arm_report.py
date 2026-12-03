"""Build Chinese figures and a PDF from the local four-arm analysis only."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parents[1] / "outputs/omnikvs-h20-fa3-four-arm-20261203"
FONT = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
ARMS = ["raw", "naive", "strong-gg", "full"]
LABEL = {"raw": "Raw", "naive": "Naive", "strong-gg": "Strong-GG", "full": "Full"}
PALETTE = {"raw": "#78838e", "naive": "#3978ba", "strong-gg": "#c87b32", "full": "#208778"}


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--draft", action="store_true")
    parser.add_argument("--include-diagnostic", action="store_true")
    args = parser.parse_args()
    result = read(OUT / "four-arm.json")
    system = read(ROOT / "four-arm-valid-fa3-v05-index/SYSTEM_EVIDENCE.json")
    if not args.draft:
        assert result["status"] == "complete_original_logs_verified"
        assert system["all_original_traces_locally_verified"]
    data = result["arms"]
    figures = OUT / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
                         "grid.alpha": .16, "savefig.bbox": "tight"})

    def save(fig, name):
        fig.savefig(figures / (name + ".png"), dpi=180)
        fig.savefig(figures / (name + ".pdf"))
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10, 2.6), constrained_layout=True)
    for ax, key, title in zip(axes, ["throughput", "median", "tail"],
                              ["Output throughput (token/s)", "TTFT P50 (s)", "TTFT P95 (s)"]):
        values = [data[a]["output_tokens_per_s"] if key == "throughput" else
                  data[a]["ttft_s"]["p50" if key == "median" else "p95"] for a in ARMS]
        ax.bar([LABEL[a] for a in ARMS], values, color=[PALETTE[a] for a in ARMS], width=.64)
        ax.set_title(title, fontsize=11)
        ax.tick_params(axis="x", labelrotation=22)
        ax.set_ylim(0, max(values) * 1.24)
        for i, value in enumerate(values):
            ax.text(i, value + max(values) * .035, f"{value:.1f}", ha="center", fontsize=9)
    save(fig, "01-overview")

    rows = list(csv.DictReader((OUT / "per_request_metrics.csv").open()))
    completion = read(OUT / "request_completion_times.json")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3), constrained_layout=True)
    for arm in ARMS:
        values = np.sort([float(r["ttft_s"]) for r in rows if r["arm"] == arm])
        axes[0].step(values, np.arange(1, len(values) + 1) / len(values) * 100, where="post",
                     label=LABEL[arm], color=PALETTE[arm])
        axes[1].step([0, *completion[arm]], list(range(157)), where="post",
                     label=LABEL[arm], color=PALETTE[arm])
    axes[0].set(xlabel="Client TTFT (s)", ylabel="Completed requests (%)", title="TTFT distribution")
    axes[1].set(xlabel="Time from replay start (s)", ylabel="Requests completed", title="Causal workload completion")
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].legend(fontsize=8, frameon=False)
    save(fig, "02-tail-and-completion")

    branches = list(csv.DictReader((OUT / "branch_join_metrics.csv").open()))
    names = sorted([r["segment"] for r in branches if r["arm"] == "raw"], key=lambda n: int(n.rsplit("-", 1)[-1]))
    fig, ax = plt.subplots(figsize=(10, 3), constrained_layout=True)
    x = np.arange(len(names))
    for i, arm in enumerate(ARMS):
        values = {r["segment"]: float(r["parent_start_to_join_complete_s"]) for r in branches if r["arm"] == arm}
        ax.bar(x + (i - 1.5) * .19, [values[n] for n in names], .18, label=LABEL[arm], color=PALETTE[arm])
    ax.set_xticks(x, names)
    ax.set(ylabel="Common parent start to join completion (s)", title="Four fork/join windows")
    ax.set_title("Four fork/join windows", pad=32)
    ax.legend(frameon=False, ncol=4, fontsize=9, loc="upper center", bbox_to_anchor=(.5, 1.10))
    save(fig, "03-branch-join")

    recovery = read(ROOT / "price224-fa3-v01-r5/RECOVERY_CONFIRMED.json")
    coefficients = recovery["local_price_verification"]["coefficients"]
    measured = recovery["gpu_evidence"]["r5_restore_only"]["case_measurements"]
    fig, ax = plt.subplots(figsize=(8, 2.7), constrained_layout=True)
    xx = np.linspace(0, 34000, 100)
    ax.plot(xx / 1024, (coefficients["restore_fixed_s"] + coefficients["restore_s_per_token"] * xx) * 1000,
            color=PALETTE["full"], label="Fitted after-first-use observed-ready model")
    for n in (8192, 16384, 32768, 24576):
        ax.scatter(n / 1024, measured[str(n)]["max_get_to_ready_s"] * 1000,
                   marker="D" if n == 24576 else "o", s=45,
                   color=PALETTE["strong-gg"] if n == 24576 else PALETTE["naive"],
                   label="24K holdout" if n == 24576 else ("8K/16K/32K fitting points" if n == 8192 else None))
    ax.set(xlabel="Restored history (K tokens, 1K=1024)", ylabel="Observed get-to-ready (ms)",
           title="Restore price calibration; cold first use retained separately")
    ax.legend(fontsize=8, frameon=False)
    save(fig, "04-price-calibration")

    pdfmetrics.registerFont(TTFont("Chinese", FONT))
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("CN", fontName="Chinese", fontSize=10.2, leading=16.2, wordWrap="CJK", spaceAfter=8))
    styles.add(ParagraphStyle("CNsmall", parent=styles["CN"], fontSize=8.1, leading=12.4, textColor=colors.HexColor("#56616d")))
    styles.add(ParagraphStyle("CNtitle", parent=styles["CN"], fontSize=23, leading=31, textColor=colors.HexColor("#133b52"), spaceAfter=16))
    styles.add(ParagraphStyle("CNh", parent=styles["CN"], fontSize=16, leading=23, textColor=colors.HexColor("#133b52"), spaceAfter=14))
    styles.add(ParagraphStyle("CNcell", parent=styles["CN"], fontSize=8.4, leading=12, spaceAfter=0))
    story = []
    def p(text, style="CN"):
        story.append(Paragraph(text, styles[style]))
    def heading(text):
        p(text, "CNh")
    def table(items, widths=None):
        rendered = [[Paragraph(str(v), styles["CNcell"]) for v in row] for row in items]
        t = Table(rendered, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8f0f4")),
                               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f9fa")]),
                               ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 7),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 7), ("LINEBELOW", (0, 0), (-1, 0), .5, colors.HexColor("#9fb5bf"))]))
        story.extend([t, Spacer(1, 10)])
    def image(name, height=172):
        from PIL import Image as PILImage
        path = figures / (name + ".png")
        w, h = PILImage.open(path).size
        width = min(499, height * w / h)
        story.extend([Image(str(path), width=width, height=width * h / w), Spacer(1, 8)])
    def page():
        story.append(PageBreak())

    p("OmniKVS · H20 TP8<br/>四组正式对照结果", "CNtitle")
    p("Qwen3.5-122B-A10B · 8 张 H20 · FA3 + FlashInfer · 2026-12-03", "CNsmall")
    p("本轮 Naive 的整体吞吐最高。Full 相对 Strong-GG 提高吞吐、缩短典型首字和分支汇合时间，但高分位长尾更差；相对 Naive，没有体现整体性能优势。进一步查到 Full 联合准入缺少配对价格并退回默认选择。本报告反映本次实际配置，不能代表价格驱动联合计划已得到充分验证。")
    table([["方法", "输出 token/s", "完成窗口 s", "TTFT P50 s", "TTFT P95 s", "JCT P95 s"],
           *[[LABEL[a], f"{data[a]['output_tokens_per_s']:.1f}", f"{data[a]['http_window_s']:.1f}",
              f"{data[a]['ttft_s']['p50']:.1f}", f"{data[a]['ttft_s']['p95']:.1f}", f"{data[a]['jct_s']['p95']:.1f}"] for a in ARMS]],
          [77, 83, 83, 83, 83, 83])
    image("01-overview", 167)
    p("每组均为 156/156 请求、225,750 个输出 token，所有请求正常终止并排空。吞吐分母是首条客户端请求开始到最后一条完成的真实窗口，包含因果依赖与工具等待。TTFT 为客户端首字时间，JCT 为单个请求完成时间；P95 表示 95% 请求不超过该值。", "CNsmall")
    if args.draft:
        p("当前性能结果表和输入合同已完整保存在本地并核验；Full 完整原始日志仍在回传。涉及其细粒度机制、SSD 与窗口内 HBM 的项目明确留为待验。本稿不代替完整日志验收。", "CNsmall")

    page(); heading("1　模型、输入和预算是什么")
    table([["项目", "实际配置"], ["模型与精度", "Qwen3.5-122B-A10B；BF16；48 层，12 层普通 attention + 36 层 GDN"],
           ["服务拓扑", "单副本 TP8 / EP1 / DP1 / PP1；SGLang 0.5.21；Raw、Naive、Full 在 224，Strong-GG 在 230"],
           ["GPU 与上下文", "native_slots=393216；recurrent_slots=197；context=262144；max_running_requests=64；HBM 余量目标 8192 MiB/rank"],
           ["Host 与 SSD", "Host 参数 8 GB/rank，实际 Host 上限 10240 MiB/rank；SSD 上限 96 GiB，cleaner 高/低水位 80/64 GiB"],
           ["CPU 与缓存", "每 rank 4 个 codec/restore 线程；独立新 worker、KV/Host/SSD 和 compiler 缓存；正式窗内实际 JIT 计入"],
           ["采样与生成", "seed=42；page_size=256；chunked_prefill=4096；max_prefill_tokens=16384；固定各请求输出长度并忽略 EOS"],
           ["统一输入", "156 请求，15,808,320 输入 token 位置，225,750 输出 token；28 个会话窗、4 个分支汇合；名义到达与依赖固定"]], [114, 378])
    p("输入保留 AgentX 的会话依赖、工具等待和分支结构；token ID 按冻结规则构造。这是可复现的服务性能回放，不是自然语言任务质量评估。实际发出时间受到前序请求完成速度影响，所以四组采用同一因果规则，而不是四条完全相同的实际提交时间线。")
    p("四组都保留 triton 外壳，通过 SGLANG_USE_SGL_FA3_KERNEL=1 使用 FA3；GDN prefill/decode 配置为 FlashInfer。不能把启动参数中的 triton 字样当作实际仍跑旧 attention 内核。", "CNsmall")

    page(); heading("2　Full 赢了什么，又退步在哪里")
    f = data["full"]; s = data["strong-gg"]; n = data["naive"]
    p(f"相对 Strong-GG，Full 吞吐为 {f['output_tokens_per_s']/s['output_tokens_per_s']:.3f}×；TTFT P50 从 {s['ttft_s']['p50']:.1f}s 降到 {f['ttft_s']['p50']:.1f}s。但 TTFT P95 从 {s['ttft_s']['p95']:.1f}s 增至 {f['ttft_s']['p95']:.1f}s，JCT P95 也增加。典型请求受益，最慢的一批请求付出了代价。")
    p(f"相对 Naive，Full 吞吐下降 {(1-f['output_tokens_per_s']/n['output_tokens_per_s'])*100:.1f}%，完成整批请求耗时增加 {(f['http_window_s']/n['http_window_s']-1)*100:.1f}%。两者的 TTFT P50 接近，但 Full 的 P95 明显更高。本轮不能据此宣称完整系统全面胜过朴素压缩。")
    image("02-tail-and-completion", 235)
    p("左图应同时看曲线中段与右侧长尾；右图显示整批因果请求何时完成。比较的是同一冻结工作负载下的系统表现。只有一次正式运行，未进行显著性检验，也没有通过删掉慢请求改变样本。", "CNsmall")
    table([["非分支会话（普通与回访）", "请求数", "JCT P50 s", "JCT P95 s"],
           *[[LABEL[a], data[a]["by_class"]["nonfork_session"]["requests"],
              f"{data[a]['by_class']['nonfork_session']['jct_s']['p50']:.1f}",
              f"{data[a]['by_class']['nonfork_session']['jct_s']['p95']:.1f}"] for a in ARMS]], [225, 75, 96, 96])

    page(); heading("3　分支汇合到底量了哪段时间")
    p("这里从各分支共同父请求开始，量到汇合请求完成，包含分支执行、实际工具等待、资源排队和汇合请求本身。它不同于只量汇合请求自己的 JCT，也不同于从整场实验零点量一个完成时间。具体父请求与每个汇合请求都在 branch_join_metrics.csv。")
    image("03-branch-join", 221)
    table([["方法", "4 个分支窗的平均耗时 s", "最大耗时 s"],
           *[[LABEL[a], f"{data[a]['branch_span_s']['mean']:.1f}", f"{data[a]['branch_span_s']['max']:.1f}"] for a in ARMS]], [145, 207, 140])
    p(f"Full 的平均分支汇合跨度相对 Strong-GG 缩短 {(1-f['branch_span_s']['mean']/s['branch_span_s']['mean'])*100:.1f}%，相对 Naive 增加 {(f['branch_span_s']['mean']/n['branch_span_s']['mean']-1)*100:.1f}%。本轮只能说明这个固定负载下的差别，尚不能给出 Full 在任意并发规模都受益的阈值。")

    page(); heading("4　Host、SSD 与计算量要分开看")
    table([["方法", "Host token 次数 / 请求数", "SSD token 次数 / 请求数"],
           *[[LABEL[a], f"{data[a]['cache_tokens_final_server_attribution'].get('host',0):,} / {data[a]['cache_requests_final_server_attribution'].get('host',0)}",
              f"{data[a]['cache_tokens_final_server_attribution'].get('storage',0):,} / {data[a]['cache_requests_final_server_attribution'].get('storage',0)}"] for a in ARMS]], [102, 195, 195])
    p("这里是服务端最终给每次请求归因的缓存使用量，同一历史被多次回访会重复计数；它不是唯一 token 数，也不是已经证明省掉的 GPU 计算量。四组均已用全部 8 rank 的提交与恢复身份收据交叉核对，Host 排队收据的增量长度没有被冒充为缓存采纳长度。")
    p("Strong-GG 和 Full 正式窗没有 SSD 采纳，并不表示 SSD 坏了：压缩本身扩大了可驻留历史量。它们仍会写盘、清理；独立 Strong 短窗还保留了真实 SSD 回访证据。不能为了让每臂命中 SSD 单独缩小压缩臂 Host 预算。")
    sysarms = system["arms"]
    rows_system = [["方法", "rank0 已提交 prefill token", "窗内 SSD 采样峰值 GiB", "Triton 新增文件"]]
    for a in ARMS:
        v = sysarms[a]; pending = v["trace_evidence_pending"]
        pre = v["submitted_prefill"].get("rank0_submitted_extend_tokens")
        peak = v["ssd"].get("in_window_peak_allocated_bytes")
        changes = v["triton_cache_changes"]["through_response_census"]
        rows_system.append([LABEL[a], f"{pre:,}" if pre is not None else "待完整日志",
                            f"{peak/2**30:.2f}" if peak is not None else "待完整日志", str(len(changes["added"]))])
    table(rows_system, [85, 174, 146, 87])
    if not sysarms["full"]["trace_evidence_pending"]:
        p("Full 的 74 个 Host 采纳请求中，62 个走原生恢复，12 个走 rolling；全部 8 rank 都有身份闭环。正式窗有 12 个 rolling owner、6 个 promotion/handoff 请求、2 个各分到 1 页的 partial-native 请求。联合计划 quote/submit/executed 每 rank 仅各 1 条；该唯一计划缺少配对价格并退回 native，不能称 156 个请求都触发了价格驱动联合优化。", "CNsmall")
    p("已提交 prefill 量来自实际 submitted-extend 逻辑范围；它不等价于所有内核算力。Triton 项为请求窗内新增 PTX/CUBIN 文件范围，不能当作 JIT 耗时，更不能自行从总耗时中扣掉。HBM 的进程累计峰值、计时窗采样余量和排空后余量分列在附表中。", "CNsmall")

    page(); heading("5　224 和 230 的快测说明了什么")
    p("两次用户指定快测都完成 8/8 请求、9382 输出 token，原始 SSE 与输入合同已本地核验。它们复用正式输入最早且依赖闭合的 8 条，比较另一节点已有正式运行的相同请求。下表先看首条单请求：它完成前，两边都没有其他请求到来。")
    table([["实测项目", "224", "230", "解释"],
           ["Strong-GG 首 token 后完整均速", "225.33 token/s", "227.04 token/s", "224 低 0.75%，含真实停顿"],
           ["Strong-GG 共同活跃段中位数", "232.80 token/s", "233.79 token/s", "差 0.43%，各 22 个样本"],
           ["Naive 首 token 后完整均速", "139.22 token/s", "127.69 token/s", "230 低 8.28%，含真实停顿"],
           ["Naive 共同活跃段中位数", "232.90 token/s", "233.54 token/s", "差 0.28%，28/23 个样本"]], [171, 104, 104, 113])
    p("这个早期、单请求的活跃 decode 片段未见大幅节点速度差。但 Naive 的完整服务窗口确实不同，不能把活跃样本中位数拿来抹掉停顿，也不能由此排除所有硬件、CPU 或存储影响。")
    p("首个被截去的后续请求到来后，正式运行仍继续加请求，短测已经不加；之后的完整跨度不再是相同并发对照。Strong 短测 86.48s 与其正式参考 147.03s、Naive 短测 83.86s 与正式参考 111.41s 均不作为节点加速比。")
    p("两边都是 H20，但 SSD 实际不同：224 为三块 NVMe 组成的 vgdata-data ext4，230 为 nvme3n1p1 ext4。相同 GPU 型号不是 CPU、存储和整条服务路径完全相同的证明。原始路径、线程与后端收据在 REFERENCE_ENVIRONMENTS.json。", "CNsmall")

    page(); heading("6　价格已可复算，但不是性能收益证明")
    table([["实际系数", "数值"], ["native_step_s", "4.44346 ms / step"],
           ["mapped_extra_s_per_token", "0.714120 μs / 历史 token / step"],
           ["restore_fixed_s", "77.9148 ms"], ["restore_s_per_token", "1.683923 μs / 历史 token"]], [245, 247])
    image("04-price-calibration", 177)
    p("专用测量隔离了全量回迁与 partial-native 付费页，生产 Full 的 512 页策略保持实际配置。8K/16K/32K 用于拟合，24K 留出；使用原 AB/BA decode 对照。24K 的 mapped 相对误差为 4.96% / 5.85%，restore 为 8.88%。")
    p("仍有明确限制：mapped 训练点最大相对误差为 51.6%；测量长度至 32K，不能未经验证外推到所有长上下文。恢复计时为 get 入口到首次观察 ready 的上界，全部首次 query 已 ready，不能解释成窄区间 CUDA 拷贝带宽。首次恢复 0.5157s 单列，正式 Full 冷首用成本仍计入结果。")
    p("还查到两套价格接口没有接通：以上四系数经 OSDI_H20_WAIT_PRICES 供有界 native 等待与 rolling 估算使用；联合 admission/cohort 要另外的配对价格文件及 SHA，本轮环境没有配置。唯一联合计划记录 no_tp2_price、候选 bounds 为空并选择默认 native。不能说价格完全没用，也不能说本轮实测四系数驱动了联合计划。", "CNsmall")
    p("因此价格表是调度用的条件近似，最终收益以第 1 页真实端到端结果为准。原无效 rolling、错误探针、首用负斜率拟合及各次修复均保留，没有通过截断负系数或交换训练/留出点得到价格。", "CNsmall")

    page(); heading("7　实际方法与版本差异")
    table([["方法", "本次实际路径"], ["Raw", "原精度 Host/SSD 历史；普通原生 attention；late prefetch；保留正常缓存未命中"],
           ["Naive", "原生 HiCache 恢复路径 + HICHQ4；early prefetch；恢复历史后使用原生 attention"],
           ["Strong-GG", "HICHQ4 + GG 恢复/CPU codec/CRC/分页流水线；early prefetch；512 MiB slab；896 MiB restore credit"],
           ["Full", "上述压缩基础 + Host 映射/局部原生页、私有混批 FA3、分块发布；384 MiB slab + 128 MiB graph 增量。联合模块装载，但唯一准入计划因缺配对价格退回 native"]], [94, 398])
    p("HICHQ4 采用 H256 Hadamard 旋转后分组 INT4 存储，组长 256，带 FP32 scale；K/V 与 GDN temporal 状态按实际格式压缩，conv 保留原生布局。所有组模型计算仍为 BF16。Host 总预算一致，但内部 KV 份额 Raw 80%、压缩臂 86%；这是实际策略配置差异，不能宣称四者内部布局完全相同。")
    p("代码锚点：FA3/FlashInfer 参考 fc8132b；实际后端补丁分支 h20-fa3-fi-onsite-20261203 的 1e3c382；有效 Strong/Full 使用仅修复客户端 300s 读期限的 harness-r1。Raw/Naive 均完整结束，没有触发该期限，不为客户端修复重跑。")
    p("Full 先前逐 token 配对失败的原始记录仍保留；实际 MoE+TP8 跨 graph batch 的漂移不能用硬性位相等替代有效数值和机制检查。本次保留相同后端的独立混批 GPU 检查及实际运行源 SHA 绑定。正式生成的 token 值差异不作为质量提升或质量达标证据。", "CNsmall")

    page(); heading("8　下一步应先解决什么")
    p("第一优先：用本次已有日志拆解 Strong-GG 为何明显慢于 Naive。先按请求核对实际 prefill、Host 恢复、CPU 编解码/CRC、调度等待及活跃 decode，定位额外时间落在哪一段。节点快测已经完成，不用补一套重复 156 请求来替代定位。")
    p("第二优先：补齐 Full 联合准入的配对价格输入，确认实际产生可比较的候选价格，而不是把四系数文件改名充数。同时沿已定位的数百秒首字前等待和慢生成请求回查原生页、restore credit、rolling 与调度顺序。保留本轮结果，针对确认的问题修复后再做受影响方法的必要对照。")
    p("第三优先：在实际瓶颈修复后，再按每副本可容纳历史量定新负载，回答优势从什么并发和历史规模开始出现。当前只有一个正式定档负载，还没有完整负载扫描，也没有做十六卡正式实验；本轮不支持把八卡结果直接外推到十六卡。")
    p("质量与确定性单独验证：本次固定输出预算用于性能比较，不能据此宣称压缩后的模型质量已通过，也不能把相同 token 数当作相同输出内容。")
    table([["交付文件", "可复查内容"], ["four-arm.json / per_request_metrics.csv", "四组汇总、逐请求 TTFT/JCT/排队与缓存归因"],
           ["branch_join_metrics.csv", "每个共同父请求、汇合请求和分支跨度"],
           ["actual_configurations_full.json", "实际 profile、启动参数、完整环境配置和后端补丁身份"],
           ["local_data_index.json / 系统证据表", "完整原档、本地核验状态、Hash、逐 rank 身份及资源/机制证据"],
           ["故障与补丁档案", "Strong 超时失败、各版价格失败与排除、控制器修复、两次快测原日志"]], [224, 268])
    p("输入 SHA256：f79837311947187c6b5f42bfa801af5c6da28b79a89cb9611ae1765d92ca8b3a。结果窗口采用单调时钟；所有百分位用 nearest-rank 口径。完整日志核验状态与 Git 交付以附带索引和交付收据为准。", "CNsmall")

    machine_table = ROOT / "machine-state-20261203/机器当前状态短表.csv"
    if machine_table.exists():
        page(); heading("附录　两台机器当前实际情况")
        p("以下为实验结束后 22:21 的一次只读快照，和前面的实验时配置、计时窗内采样分开。224 的高显存占用是已恢复的原占位进程；230 当时没有 GPU 计算应用。")
        with machine_table.open(encoding="utf-8-sig", newline="") as stream:
            machine_rows = list(csv.reader(stream))
        wanted = ("快照时间（北京时间）", "Pod / 节点", "Pod requests=limits", "GPU / 每卡显存",
                  "当前显存 / GPU利用率", "当前GPU占用", "驱动 / nvidia-smi CUDA字段", "CPU / NUMA",
                  "NVLink拓扑", "当前任务盘挂载", "当前任务盘可用字节", "当前shell Python / Torch / SGLang",
                  "实验隔离服务原收据", "当前owner / expiry")
        chosen = [row for row in machine_rows[1:] if row and row[0] in wanted]
        assert len(chosen) == len(wanted), (len(chosen), [r[0] for r in machine_rows])
        table([["项目", "224", "230"], *chosen], [138, 177, 177])
        p("nvidia-smi 的 CUDA 12.8 是驱动报告字段；隔离服务 torch.version.cuda=13.0 是该 Torch 构建所用 CUDA 版本。当前 shell 的 2.9.1+cu128 / SGLang 0.5.8.post1 不替代实际实验的 Torch 2.13.0 / SGLang 0.5.21。原收据没有可直接引用的 cuda-compat 环境字段，因此不另作驱动机制推断。", "CNsmall")
        p("当前 df 是整个挂载文件系统的剩余空间，不是每次实验的 96 GiB SSD 配额。Pod API 未提供到期时间，expiry 保留未知。旧版 lsblk 不支持该次请求列，块设备型号明细也保留未知；完整安全输出、命令和时间戳均附在机器快照中。", "CNsmall")

    if args.include_diagnostic:
        diag = ROOT / "full-strong-performance-diagnostic-20261203"
        assert (diag / "DIAGNOSTIC_COMPLETE.json").exists(), "Detailed diagnostic has not completed"
        with (diag / "request_timeline.csv").open() as stream:
            timeline = list(csv.DictReader(stream))
        with (diag / "same_input_prefill_comparison.csv").open() as stream:
            comparison = list(csv.DictReader(stream))
        assert len(timeline) == 468 and len(comparison) == 156
        by_arm = {a: {r["request"]: r for r in timeline if r["arm"] == a}
                  for a in ("naive", "strong-gg", "full")}
        full_rows = list(by_arm["full"].values())
        longest_ttft = sorted(full_rows, key=lambda r: float(r["client_ttft_s"]), reverse=True)[:3]
        longest_generation = sorted(full_rows, key=lambda r: float(r["client_generate_window_s"]), reverse=True)[:2]
        focus = longest_ttft + longest_generation
        fig, ax = plt.subplots(figsize=(10, 3.1), constrained_layout=True)
        ys = np.arange(len(focus))
        waits = np.array([float(r["server_receive_to_forward_s"]) for r in focus])
        first = np.array([float(r["server_forward_to_prefill_finished_s"]) +
                          float(r["server_prefill_to_response_s"]) for r in focus])
        generation = np.array([float(r["server_response_to_finished_s"]) for r in focus])
        ax.barh(ys, waits, color="#c87b32", label="Received to first forward")
        ax.barh(ys, first, left=waits, color="#3978ba", label="First forward to first response")
        ax.barh(ys, generation, left=waits+first, color="#208778", label="First response to completion")
        ax.set_yticks(ys, [r["request"] for r in focus])
        ax.invert_yaxis()
        ax.set(xlabel="Observed server wall time (s)", title="Full: waiting and generation are different bottlenecks")
        ax.set_title("Full: waiting and generation are different bottlenecks", pad=28)
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=3, frameon=False, fontsize=8)
        save(fig, "05-full-tail-phases")

        extra = sorted(comparison, key=lambda r: int(r["strong_minus_naive_prefill_tokens"]), reverse=True)[:6]
        fig, ax = plt.subplots(figsize=(10, 2.9), constrained_layout=True)
        yy = np.arange(len(extra))
        for a, column, offset in (("naive", "naive_submitted_prefill_tokens", -.18),
                                  ("strong-gg", "strong_submitted_prefill_tokens", .18)):
            ax.barh(yy+offset, [int(r[column])/1024 for r in extra], .34,
                    color=PALETTE[a], label=LABEL[a])
        ax.set_yticks(yy, [r["request"] for r in extra]); ax.invert_yaxis()
        ax.set(xlabel="Actual submitted prefill (K token positions, K=1024)",
               title="Same frozen input; different cache trajectories")
        ax.legend(frameon=False, fontsize=9)
        save(fig, "06-strong-extra-prefill")

        page(); heading("性能详查 A　长尾主要卡在什么阶段")
        p("按客户端原表、服务端最终 metrics 和首次 submitted-forward 记录逐请求对齐。下表各列分别统计 156 条请求的 P95，不能把不同请求的分位数相加。进入 forward 前包括服务排队、资源准入、恢复等，现有记录尚未把它们全部拆成互斥耗时。")
        def q95(a, key):
            return sorted(float(r[key]) for r in by_arm[a].values())[148]
        table([["方法", "接收→首次 forward P95 s", "forward→prefill 结束 P95 s", "首响应→结束 P95 s"],
               *[[LABEL[a], f"{q95(a,'server_receive_to_forward_s'):.1f}",
                  f"{q95(a,'server_forward_to_prefill_finished_s'):.1f}",
                  f"{q95(a,'server_response_to_finished_s'):.1f}"]
                 for a in ("naive", "strong-gg", "full")]], [90, 134, 134, 134])
        image("05-full-tail-phases", 202)
        table([["Full 请求", "服务端排队 s", "forward→prefill s", "提交 prefill token"],
               *[[r["request"], f"{float(r['server_queue_reported_s']):.2f}",
                  f"{float(r['server_forward_to_prefill_finished_s']):.3f}",
                  f"{int(r['submitted_prefill_tokens']):,}"] for r in longest_ttft]], [164, 109, 109, 110])
        p("最慢首字请求 session-17-r61 的 TTFT 为 630.61s、JCT 为 662.10s，最终 Host 采纳 187,392 token，仅提交 896 token prefill。session-13-r43 也只提交 192 token，却先排队 518.74s。因此不能把这类长尾解释为请求本身的 prefill 太大。", "CNsmall")
        p("图是同一请求的服务端墙钟分段，允许和其他请求交错执行；不是纯 GPU 算子时长。客户端在因果条件满足之后的提交延迟很小，也没有把工具等待算进这段服务端排队。具体字段、时钟、请求/rank 身份和源行号均在 performance-diagnostic/request_timeline.csv。", "CNsmall")

        page(); heading("性能详查 B　Strong-GG 确实多提交了 prefill")
        p("同一份冻结输入下，Naive 提交 5,898,560 个 prefill token 位置，Strong-GG 提交 8,043,328 个，多 2,144,768 个（36.4%）。Full 为 6,376,768 个，比 Naive 多 8.1%。这是按实际提交范围计数，并非从最终缓存数反推；全部范围没有重叠重复。")
        image("06-strong-extra-prefill", 202)
        table([["请求", "Naive prefill", "Strong prefill", "Strong 多提交", "Naive Host / Strong Host"],
               *[[r["request"], f"{int(r['naive_submitted_prefill_tokens']):,}",
                  f"{int(r['strong_submitted_prefill_tokens']):,}",
                  f"{int(r['strong_minus_naive_prefill_tokens']):+,}",
                  f"{int(r['naive_cache_host_tokens']):,} / {int(r['strong_cache_host_tokens']):,}"]
                 for r in extra]], [132, 83, 83, 83, 111])
        p("这些请求的完整输入与输出预算相同，缓存轨迹却不同。各方法的前序完成时间影响后续实际到达和驱逐顺序，因此这里先确认“多算了哪里”，尚不能把每个差值直接归因于 GG 编解码实现错误，也不能按 token 差线性折算时间。")
        p("Strong-GG 不只多算 prefill：它的首响应前等待和首响应后生成窗口也更长。应沿这些明确请求回查缓存是否已提交、是否被驱逐、restore 是否完成，以及当时正在服务哪些请求。最终 Host 归因、逐次 submitted 范围、源日志行号和相同请求横表均已公开。", "CNsmall")

        page(); heading("性能详查 C　生成变慢也必须单独解释")
        ids = [r["request"] for r in longest_generation]
        table([["请求 / 方法", "输出 token", "首字后完整窗口 s", "窗口均速 token/s"],
               *[[name + " / " + LABEL[a], by_arm[a][name]["output_tokens"],
                  f"{float(by_arm[a][name]['client_generate_window_s']):.2f}",
                  f"{(int(by_arm[a][name]['output_tokens'])-1)/float(by_arm[a][name]['client_generate_window_s']):.2f}"]
                 for name in ids for a in ("naive", "strong-gg", "full")]], [213, 78, 105, 96])
        p("例如 session-14-r5，Full 首字后生成 16,075 个 token 用 615.72s，均速 26.11 token/s；Strong-GG 为 278.21s。session-7-r2-11，Full 为 401.78s，Strong-GG 为 162.33s。这里包含真实停顿与其他请求竞争，不能用日志中只取活跃片段的采样速率把它抹掉，也不能把差值直接归为某个 FA3 内核变慢。")
        p("session-14-r5 本身不是 rolling owner，其 615.72s 生成窗中有 341.28s 与其他 rolling owner 的生命周期重叠，274.44s 在这些窗口之外。session-7-r2-11 的生成窗与任一 rolling owner 共时 339.79s，但它自身 rolling 仅 52.24s、805 步后 promotion。这些是生命周期共时关联，不能把重叠秒数直接宣称为 rolling 开销。")
        p("Full 的计时窗中最低采样空闲显存仍有 52,806 MiB/rank 量级；这不是物理 HBM 已耗尽的实验。逻辑 native 页池、credit 和准入限制仍可能让请求等待，必须和整卡显存区分。缺少同次 forward 对齐的纯 GPU 阶段时间，以及覆盖全部异步路径的互斥 CPU codec/CRC/恢复耗时，尚不能完成精确临界路径分摊。", "CNsmall")
        p("详细问题记录、rolling 起止与原始行号放在 performance-diagnostic/。先沿已定位请求解释额外工作和等待，确认实现或策略问题后再修复；保留原版结果，不能在尚未定位时把所有变慢归到压缩、FA3 或机器型号上。", "CNsmall")

        page(); heading("性能详查 D　已证实的价格接入缺口")
        p("这里的“本轮 Full”包含多个真实启用的机制，但联合准入的价格驱动选择并未得到配对价格支持。这是实际配置/接入缺口，不能作为已经验证了完整价格优化效果的实验。")
        table([["路径", "需要什么 / 本轮实际情况"],
               ["有界等待 vs rolling", "rolling_capacity_cost.py 读取 OSDI_H20_WAIT_PRICES。正式已设置；使用本轮标定的 native_step、mapped_extra、restore_fixed、restore_per_token 四系数"],
               ["联合 admission", "tp2_prices.Source('admission') 要 OSDI_ORDINARY_PRIVATE_PRICE 及 _SHA256；正式环境未设置"],
               ["联合 cohort", "tp2_prices.Source('cohort') 要 OSDI_HISTORY_PLAN_PRICE 及 _SHA256；正式环境未设置"],
               ["文件格式", "配对价格需 schema / site / horizon / geometry / rows 等；不能把四系数文件直接改名接入"]], [136, 356])
        p("代码中名为 TP2 的分支本轮 TP=8 仍会进入。唯一联合请求 session-7-r2-1 在全部 8 rank 均记录 evidence=null、rolling/native 两候选 bounds=null、price_status=no_tp2_price、reason=incomparable_or_tied_work，最后 quote→submit→executed 都走默认 native。这个缺口不能解释全部等待和生成慢，但已经限制了本轮关于联合优化的结论。")
        table([["已保留的材料", "如何复查"],
               ["156 请求 × 3 方法时间线", "performance-diagnostic/request_timeline.csv；接收、首次计算、prefill结束、首响应、完成、因果提交与当时并发"],
               ["同输入缓存和实际 prefill 横表", "performance-diagnostic/same_input_prefill_comparison.csv；逐请求差值及源 submitted 行号"],
               ["完整 Full / Strong 日志目录", "detailed-logs/FULL_STRONG_FILE_CATALOG.csv；544 个归档成员及 SHA；13 份完整日志另有无损 gzip 快速入口"],
               ["全部大日志与失败轮次", "h20-tp8-logs-20261203 数据分支的 28 份原归档；不删 telemetry、不拼接失败样本"]], [180, 312])
        p("源码锚点：rolling_capacity_cost.py:8-39；progress_runtime.py:19-24；tp2_prices.py:14-17、127-199。确切提交、源文件 SHA、配对价格检查结果和原始 residency 行号见 performance-diagnostic/。机器/物理预算及运行时身份单列在 machine-state/ 和 actual_configurations_full.json。", "CNsmall")

    destination = (ROOT / "tmp/pdfs/OmniKVS_H20_TP8_四组正式对照报告_待日志核验.pdf") if args.draft else (OUT / "OmniKVS_H20_TP8_四组正式对照报告.pdf")
    destination.parent.mkdir(parents=True, exist_ok=True)
    def footer(canvas, doc):
        canvas.saveState();canvas.setFont("Chinese", 8);canvas.setFillColor(colors.HexColor("#60717a"))
        canvas.drawString(43, A4[1] - 27, "OmniKVS / H20 TP8 / FA3 + FlashInfer")
        if args.draft:canvas.drawRightString(A4[0] - 43, A4[1] - 27, "性能表已验 · 完整日志续传中")
        canvas.drawString(43, 26, "2026-12-03 · 固定 156 请求 · 逐项保留收益与回退")
        canvas.drawRightString(A4[0] - 43, 26, str(doc.page));canvas.restoreState()
    doc = SimpleDocTemplate(str(destination), pagesize=A4, leftMargin=43, rightMargin=43,
                            topMargin=52, bottomMargin=48, title="OmniKVS H20 TP8 四组正式对照报告", author="OmniKVS H20 实验记录")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(destination)


if __name__ == "__main__":
    main()
