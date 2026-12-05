"""Human-readable evidence for the failed physical budget, not a Full result."""
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT.parents[1] / 'outputs/omnikvs-h20-tight220-raw-budget-failure-20261205'
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(OUT / 'tmp/matplotlib'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle

pdfmetrics.registerFont(TTFont('CJK', '/System/Library/Fonts/Supplemental/Arial Unicode.ttf'))
pdfmetrics.registerFontFamily('CJK', normal='CJK', bold='CJK', italic='CJK', boldItalic='CJK')
W, H = A4
STYLE = ParagraphStyle('body', fontName='CJK', fontSize=10, leading=16,
                       textColor=colors.HexColor('#203243'))
SMALL = ParagraphStyle('small', parent=STYLE, fontSize=8.4, leading=12.5)


def read(p):
    return json.loads(Path(p).read_text())


def write(p, value):
    Path(p).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def para(c, text, y, small=False):
    p = Paragraph(text, SMALL if small else STYLE)
    _, height = p.wrap(507, 2000)
    p.drawOn(c, 44, y-height)
    return y-height-10


def table(c, rows, y, widths):
    t = Table([[Paragraph(escape(str(v)), SMALL) for v in row] for row in rows], colWidths=widths)
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e6edf3')),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6), ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('LINEBELOW', (0, 0), (-1, -1), .35, colors.HexColor('#d9e2e8'))]))
    _, height = t.wrap(507, 2000)
    t.drawOn(c, 44, y-height)
    return y-height-12


def page(c, n, title):
    c.setFillColor(colors.HexColor('#183c55'))
    c.rect(0, H-8, W, 8, fill=1, stroke=0)
    c.setFont('CJK', 9)
    c.setFillColor(colors.HexColor('#69808f'))
    c.drawString(44, H-33, 'OmniKVS | Node 224 · H20 TP8 | tight220 | 2026-12-05')
    c.setFont('CJK', 19)
    c.setFillColor(colors.HexColor('#183c55'))
    c.drawString(44, H-67, title)
    c.setFont('CJK', 8)
    c.setFillColor(colors.HexColor('#69808f'))
    c.drawString(44, 23, '失败运行原样保留；未放宽容量；未启动后续三臂；不混入旧 220/0.55 结果')
    c.drawRightString(W-44, 23, f'{n} / 2')
    return H-91


def main():
    failed = HERE / 'arms/raw/failure-analysis'
    d = read(failed / 'RAW_MEASUREMENT_DIAGNOSTIC.json')
    ssd = read(HERE / 'RAW_V03_SSD_FAILURE_DIAGNOSIS.json')
    m = d['timings']
    assert not d['formal_budget_pass'] and not ssd['formal_budget_pass']
    for name in ['summary_metrics.csv', 'per_request_metrics.csv', 'branch_join_metrics.csv',
                 'RAW_MEASUREMENT_DIAGNOSTIC.json']:
        shutil.copyfile(failed / name, OUT / name)
    shutil.copyfile(HERE / 'RAW_V03_SSD_FAILURE_DIAGNOSIS.json', OUT / 'MECHANISM_VALIDATION.json')
    for name in ['RAW_V03_SSD_TIMELINE.csv', 'SOURCE_EVIDENCE.txt']:
        shutil.copyfile(Path(ssd['evidence_directory']) / name, OUT / name)
    write(OUT / 'actual_configurations_full.json', d['actual_configuration'])
    shutil.copyfile(HERE / 'RESOURCE_AFTER_RAW_FAILED_BUDGET.json', OUT / 'RESOURCE_RETURN_OBSERVATION.json')
    index = []
    for v in ['v01', 'v02', 'v03']:
        ready = read(HERE / 'arms/raw' / ('bound-' + v) / 'READY.json')
        step = ready['plan']['steps'][0]
        receipt = ROOT / 'receipts' / (ready['plan']['run'] + '--' + step['archive_snapshot'])
        evidence = read(receipt / 'verified.json')
        index.append(dict(run=ready['plan']['run'], archive=str(ROOT / 'downloads' / Path(evidence['path']).name),
            sha256=evidence['sha256'], bytes=evidence['bytes'], payload_files=evidence['files'],
            payload_verified=evidence['payload_verified'], receipt=str(receipt),
            classification='completed220_failed_physical_budget' if v == 'v03' else 'excluded_zero_request_start'))
    write(OUT / 'local_data_index.json', dict(archives=index,
        workload=read(ROOT / 'inputs-v10-tight220-20261205/FREEZE_RECEIPT.json'),
        Full_v5_source=read(ROOT / 'SOURCE_V10_FULL_V5_MANIFEST.json'),
        failure_light_publication=read(failed / 'LIGHTWEIGHT_PUBLISHED.json')))
    with (OUT / 'RAW_V03_SSD_TIMELINE.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    t0 = int(rows[0]['time_unix_ns'])
    x = [(int(r['time_unix_ns'])-t0)/1e9 for r in rows]
    y = [float(r['allocated_GiB']) for r in rows]
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(9.2, 3.5))
    ax.plot(x, y, color='#3478a5', linewidth=1.0, label='Observed owned-cache allocation')
    ax.scatter([a for a, b in zip(x, y) if b >= 56], [b for b in y if b >= 56],
               s=12, color='#bf4436', label='At or above 56 GiB (62 samples)', zorder=3)
    for value, color, name in [(56, '#bf4436', 'Capacity 56 GiB'),
                                (48, '#cc9254', 'Cleaner HIGH 48 GiB'),
                                (38, '#7e9c77', 'Cleaner LOW 38 GiB')]:
        ax.axhline(value, color=color, linestyle='--', linewidth=1.1, label=name)
    ax.set_xlabel('Seconds since first SSD sample')
    ax.set_ylabel('Allocated GiB in owned cache directory')
    ax.set_ylim(0, 75)
    ax.grid(alpha=.17)
    ax.legend(loc='lower right', fontsize=8)
    fig.tight_layout()
    plot = OUT / 'SSD实际占用.png'
    fig.savefig(plot, dpi=190)
    plt.close(fig)
    pdf = OUT / 'OmniKVS-H20-tight220-Raw容量失败说明-20261205.pdf'
    c = Canvas(str(pdf), pagesize=A4)
    c.setTitle('OmniKVS H20 tight220 Raw 容量失败说明')
    top = page(c, 1, '当前停在 Raw：请求跑完，预算未过')
    top = para(c, '<b>SSD峰值66.43 GiB，超过约定的56 GiB。</b>Raw已跑完全部220条正式请求，'
               '但物理预算不合格，因此不能作为四臂同预算比较的合格基线。'
               '<b>Strong-GG、Full-v5、Naive尚未启动。</b>', top)
    top = table(c, [['本轮已核验事实', '实测记录'],
        ['请求与输出', '220 / 220请求；120,009输出token；原SSE、依赖、时钟与8rank退出已独立核验'],
        ['实际容量', '峰值66.432640 GiB；超出10.432640 GiB（18.63%）；963采样中62次越界'],
        ['清理与请求回退', f"实际清理65批；另有{d['retractions']}次retraction（KV请求回退），不把它归因为SSD越界"],
        ['诊断耗时 / 吞吐', f"{m['makespan_s']:.3f}s / {m['output_tokens_per_makespan_s']:.3f}tok/s；属于失败运行，不能用于宣称Full胜负"],
        ['诊断首字 / 请求完成', f"TTFT P50/P95 {m['ttft']['p50_s']:.2f}/{m['ttft']['p95_s']:.2f}s；JCT P95 {m['jct']['p95_s']:.2f}s"]], top, [131, 376])
    c.drawImage(str(plot), 44, top-200, width=507, height=200, preserveAspectRatio=True, mask='auto')
    top -= 211
    top = para(c, '点为离散采样，连线仅便于阅读，不从采样次数推算连续超限时长。'
               '例如一次5.05秒采样间隔中，实占从47.76升至66.43 GiB；5秒异步清理没有给写入设置硬容量屏障。', top, True)
    top = para(c, '原档161,816,089字节与498份payload全部落地并通过SHA256。原严格验收失败记录保留；'
               '没有改门槛或重跑选优。旧220/0.55、Full-v2/v3/v4与本轮冻结Full-v5源码均保留。', top, True)
    assert top > 42, ('page1', top)
    c.showPage()
    top = page(c, 2, '原因、实际配置与下一步决策')
    top = para(c, '配置没有传错。当前56 GiB只用于记录超限；原版存储层没有在写入前给八个rank共享预留字节。'
               '原生cleaner每5秒异步清理，即使删回LOW，也无法保证两次清理之间不越界。'
               '启动日志曾显示30秒，是父构造的打印值，随后已改成5秒。', top)
    top = table(c, [['证据 / 配置', '实际记录'],
        ['量测范围', '当前rank0 PID285079；本臂独占新目录挂到/ssd/cache；du计算可遍历目录已分配块，不是全盘或逻辑文件大小'],
        ['容量参数', 'SSD cap56 / HIGH48 / LOW38 GiB均正确；越界不是删除后仍打开文件造成的目录计数'],
        ['模型 / 服务', 'Qwen3.5-122B-A10B，BF16推理；SGLang0.5.21；FA3（triton外壳）+FlashInfer GDN'],
        ['机器 / 并行', '仅224，8张H20、TP8；每卡97,871MiB；SSD底层为3块NVMe，230未使用'],
        ['GPU / Host', '393,216 KV槽/rank；197 recurrent槽；Host总cap10,240MiB/rank、pool参数8'],
        ['冻结负载 / 生成', 'tight220，wire f39d9cce…；到达0.15x，依赖delay×0.15且≤15s；temperature0、ignore_eos、输出长度冻结'],
        ['启动与资源恢复', '原版独立冷缓存，无GPU短窗；已恢复原显存占位、8卡利用率0；MoE训练环境未修改']
    ], top, [131, 376])
    top = para(c, '<b>要继续，必须先解决一项范围冲突。</b>用户要求三条基线保持原版，同时要求严格56 GiB。'
               '现有启动参数不提供硬限额；仅缩短轮询也不构成硬保障。', top)
    top = para(c, '<b>建议：</b>先允许四臂共同存储层加入“写前共享字节预留与背压”，保留模型、输入、codec、'
               '价格与调度方法不变。它会改变基线的公共写入行为，需要单独确认，当前未实施。'
               '另一选项是保留原版与此次失败证据，先由顾问复核。外部quota单独可能触发写入失败，当前没有部署。', top, True)
    top = para(c, '后续若获准修复，失败Raw与补丁应另立版本保留；完成CPU容量合同后，再按原顺序推进新Raw、Strong-GG、Full-v5，'
               'Full通过约定闸门后才补Naive。本次没有自动追加实验。当前数据不能判断Full的性能或方法优劣。', top, True)
    top = para(c, '随附：逐请求与分支CSV、963次SSD采样、源码行号摘录、实际配置、完整本地索引。'
               '清理删除日志的st_size是文件逻辑字节，不能与du实占峰值混用，也不能冒充累计实际写入量。', top, True)
    assert top > 42, ('page2', top)
    c.save()
    write(OUT / 'PDF_GENERATED.json', dict(PDF=str(pdf), PDF_sha256=sha256(pdf.read_bytes()).hexdigest(),
        pages=2, generated_only=True, root_visual_review_pending=True))
    shutil.copyfile(__file__, OUT / 'build_failure_report.py')
    print(pdf)


if __name__ == '__main__':
    main()
