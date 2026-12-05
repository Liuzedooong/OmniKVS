"""Readable report from terminal tight220 local evidence, never predictions."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
OUT = PROJECT / 'outputs/omnikvs-h20-tight220-cap76-20261205'
FIG = OUT / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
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
LABEL = {'raw': 'Raw', 'naive': 'Naive', 'strong-gg': 'Strong-GG', 'full-v5': 'Full-v5'}
COLOR = {'raw': '#8c99a4', 'naive': '#3a9c90', 'strong-gg': '#457cae', 'full-v5': '#cc7544'}
W, H = A4
STYLE = ParagraphStyle('body', fontName='CJK', fontSize=10, leading=16,
                       textColor=colors.HexColor('#203243'))
SMALL = ParagraphStyle('small', parent=STYLE, fontSize=8.2, leading=12.3)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def para(c, text, y, sty=STYLE):
    p = Paragraph(text, sty)
    _, height = p.wrap(507, 2000)
    p.drawOn(c, 44, y-height)
    return y-height-10


def table(c, rows, y, widths):
    data = [[Paragraph(escape(str(v)), SMALL) for v in row] for row in rows]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e6edf3')),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('LINEBELOW', (0, 0), (-1, -1), .35, colors.HexColor('#d9e2e8'))]))
    _, height = t.wrap(507, 2000)
    t.drawOn(c, 44, y-height)
    return y-height-12


def page(c, number, title):
    c.setFillColor(colors.HexColor('#183c55'))
    c.rect(0, H-8, W, 8, fill=1, stroke=0)
    c.setFont('CJK', 9)
    c.setFillColor(colors.HexColor('#69808f'))
    c.drawString(44, H-33, 'OmniKVS | 224 · H20 TP8 | tight220 · CAP76 · 0.15x | 2026-12-05')
    c.setFont('CJK', 19)
    c.setFillColor(colors.HexColor('#183c55'))
    c.drawString(44, H-67, title)
    c.setFont('CJK', 8)
    c.setFillColor(colors.HexColor('#69808f'))
    c.drawString(44, 23, '仅比较新 tight220 同输入同预算数据；旧 220/0.55 证据独立封存')
    c.drawRightString(W-44, 23, f'{number} / 4')
    return H-91


def picture(c, path, y, height=175):
    c.drawImage(str(path), 44, y-height, width=507, height=height,
                preserveAspectRatio=True, anchor='c', mask='auto')
    return y-height-10


def plot_bars(records, arms, pairs, filename):
    fig, axes = plt.subplots(1, len(pairs), figsize=(9.2, 3.0), squeeze=False)
    for ax, (field, title) in zip(axes[0], pairs):
        def value(arm):
            result = records[arm]['metrics']
            for key in field.split('.'):
                result = result[key]
            return result
        values = [value(a) for a in arms]
        bars = ax.bar([LABEL[a] for a in arms], values, color=[COLOR[a] for a in arms], width=.65)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, max(values)*1.2)
        ax.bar_label(bars, fmt='%.2f', padding=4, fontsize=9)
        ax.grid(axis='y', alpha=.16)
        ax.set_axisbelow(True)
    fig.tight_layout()
    path = FIG / filename
    fig.savefig(path, dpi=190)
    plt.close(fig)
    return path


def main():
    delivery = read(OUT / 'DELIVERY_RESULT.json')
    records = delivery['method_results']
    arms = [a for a in ['raw', 'naive', 'strong-gg', 'full-v5'] if a in records]
    configs = read(OUT / 'actual_configurations_full.json')
    mechanisms = read(OUT / 'MECHANISM_VALIDATION.json')
    full = records.get('full-v5')
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    throughput = plot_bars(records, arms, [
        ('output_tokens_per_makespan_s', 'Output throughput (tok/s, higher is better)'),
        ('makespan_s', 'Complete workload (s, lower is better)')], 'throughput.png')
    latency = plot_bars(records, arms, [('ttft.p95_s', 'TTFT P95 (s, lower is better)'),
                                       ('jct.p95_s', 'Request JCT P95 (s, lower is better)')], 'latency.png')
    pdf = OUT / 'OmniKVS-H20-tight220-cap76-Full-v5阶段报告-20261205.pdf'
    c = Canvas(str(pdf), pagesize=A4)
    c.setTitle('OmniKVS H20 tight220 Full-v5 正式负载报告')
    y = page(c, 1, '实测结果：完整系统是否达到目标')
    if full:
        relative = delivery['full_relative_to_new_tight_Strong']
        m = full['metrics']
        y = para(c, f"Full-v5 吞吐 <b>{m['output_tokens_per_makespan_s']:.2f} tok/s</b>，"
                 f"相对本轮 Strong-GG <b>{relative['throughput_percent']:+.2f}%</b>；"
                 f"整组耗时 {m['makespan_s']:.2f} 秒。约定的吞吐目标为至少 +20%。", y)
        y = para(c, 'Full阶段约定继续条件' + ('通过，后续同预算对照与验收结果如下。' if delivery['Naive_run'] else
                 '未全部通过，按约定停步，未追加 Naive 或重跑以调整排名。'), y)
    else:
        y = para(c, f"本轮推进到 {LABEL[delivery['last_arm']]} 后未通过下一阶段条件，"
                 '因此尚无 Full-v5 正式性能结果；未继续启动后续方法。实际条件见第3页。', y)
    rows = [['方法', '吞吐 tok/s', '总耗时 s', 'TTFT P95 s', 'JCT P95 s']]
    for a in arms:
        m = records[a]['metrics']
        rows.append([LABEL[a], f"{m['output_tokens_per_makespan_s']:.2f}", f"{m['makespan_s']:.2f}",
                     f"{m['ttft']['p95_s']:.2f}", f"{m['jct']['p95_s']:.2f}"])
    y = table(c, rows, y, [115, 98, 98, 98, 98])
    y = picture(c, throughput, y, 185)
    y = para(c, '每个方法均完成同一组220请求、120,009输出token。吞吐=全部输出token÷从首请求发起到末请求完成的时长，'
             '包含工具等待、到达间隔和分支依赖；不是单个decode阶段的峰值。四臂均为同76 GiB合同；历史Raw56失败不纳入本轮比较。', y, SMALL)
    assert y > 42, ('page1', y)
    c.showPage()
    y = page(c, 2, '首字、请求完成与分支汇合')
    y = para(c, 'TTFT：请求发出到首个token；JCT：请求发出到完成。P95表示95%的请求在该时间内达到对应阶段。'
             '吞吐和尾延迟分别衡量，不能从其中一项直接推断另一项。', y)
    y = picture(c, latency, y, 180)
    rows = [['方法', 'TTFT P50 s', 'TTFT均值 s', 'JCT P50 s', '最大SSE间隔 s']]
    for a in arms:
        m = records[a]['metrics']
        rows.append([LABEL[a], f"{m['ttft']['p50_s']:.2f}", f"{m['ttft']['mean_s']:.2f}",
                     f"{m['jct']['p50_s']:.2f}", f"{m['token_bearing_SSE_chunk_gaps']['max_s']:.2f}"])
    y = table(c, rows, y, [115, 98, 98, 98, 98])
    joins = records[arms[0]]['metrics']['joins']
    widths = [151] + [356/len(arms)]*len(arms)
    rows = [['分支启动至汇合完成 s'] + [LABEL[a] for a in arms]]
    for rid in joins:
        rows.append([rid] + [f"{records[a]['metrics']['joins'][rid]['branch_start_to_join_end_s']:.2f}" for a in arms])
    y = table(c, rows, y, widths)
    y = para(c, '分支跨度保留原会话依赖和工具等待。最大SSE间隔是客户端收到连续带token数据包之间的时间，'
             '不等于GPU逐token耗时。逐请求时钟与分支记录随表格一起交付。', y, SMALL)
    assert y > 42, ('page2', y)
    c.showPage()
    y = page(c, 3, 'SSD压力、真实机制与继续条件')
    rows = [['方法', '回退次数', 'cleaner删除 GB', 'SSD峰值 GiB']]
    for a in arms:
        r = records[a]
        rows.append([LABEL[a], r['retractions'], f"{r['SSD_deleted_GB']:.3f}", f"{r['SSD_peak_bytes']/2**30:.3f}"])
    y = table(c, rows, y, [137, 95, 140, 135])
    y = para(c, '删除量来自唯一rank0 cleaner实际删除文件的字节和，GB按10⁹字节；峰值是共享SSD目录的实际占用，'
             'GiB按2³⁰字节。二者都不是累计写入量，也不能将每rank并发时间相加充当全局阻塞。', y, SMALL)
    if full:
        mechanism = mechanisms['full-v5']
        y = para(c, 'Full-v5保留v4门控、排空和日志机制，新增：仅持久化真实请求/提示边界的Mamba状态；'
                 '恢复early预取；以Host token槽做39%/队头65%预留及进度协调。39/65%不是精确物理字节上限，'
                 '空池允许原有单请求进度例外。', y, SMALL)
        y = para(c, f"原8 rank ACK与完整计数：{mechanism['Full_only_ACK_and_census']}；"
                 f"最终tick闭环：{mechanism['final_tick_coverage_complete']}；"
                 f"命名发布debt与终态debt均为0：{mechanism['named_and_terminal_debt_zero']}。", y, SMALL)
        helper = OUT / 'per_arm/full-v5/full-v5-mechanisms.json'
        if helper.exists():
            observed = read(helper)
            write(OUT / 'full-v5-mechanisms.json', observed)
            y = para(c, 'Full-v5边界过滤、Host预留与跨rank一致性逐项证据见full-v5-mechanisms.json。'
                     '边界规划器的保留/裁剪次数只计探测，不冒充实际写盘次数或节省GB；'
                     '未发起的SSD端点若为进度被放弃，单独披露，不能算作已命中的缓存。', y, SMALL)
    gate = delivery.get('full_gate') or delivery['last_gate']
    rows = [[f"{LABEL[gate['arm']]}：分析侧现行继续条件", '结果']]
    displayed = gate['conditions']
    if full and 'additional_conditions' in gate:
        original = gate['original_conditions']
        health_keys = ['complete_local_archive_verified','original_SSE_clocks_DAG_and_exit_verified',
                       'physical_SSD_budget_healthy','zero_retractions','Full_original_ACK_and_complete_census',
                       'Full_v5_source_backed_mechanisms','named_and_terminal_debt_zero']
        displayed = {'基础核验（原档、SSE、退出、预算、0回退、ACK、计数与debt）':all(original.get(k) is True for k in health_keys),
                     **gate['additional_conditions'],
                     'SSD_zero_or_over80percent_less':original['SSD_zero_or_over80percent_less']}
    for name, passed in displayed.items():
        names = {'Full_v5_source_backed_mechanisms':'Full-v5源码与机制证据一致', 'complete_local_archive_verified': '完整原档已落地并校验',
                 'original_SSE_clocks_DAG_and_exit_verified': 'SSE / 依赖 / 时钟 / 真实退出完整',
                 'physical_SSD_budget_healthy': '物理预算与必要机制健康',
                 'zero_retractions': '0次回退', 'actual_cleaner_deleted_positive': 'Strong-GG实际cleaner删除>0',
                 'Full_original_ACK_and_complete_census': 'Full原ACK与全部退出计数通过',
                 'named_and_terminal_debt_zero': '命名与终态发布debt为0',
                 'throughput_at_least20percent': '吞吐较新Strong-GG至少+20%',
                 'SSD_zero_or_over80percent_less': 'SSD删除为0或较Strong-GG减少>80%',
                 'analysis_ttft_p50_s_strictly_better':'TTFT P50 更快',
                 'analysis_ttft_p95_s_strictly_better':'TTFT P95 更快',
                 'analysis_jct_p50_s_strictly_better':'JCT P50 更快',
                 'analysis_jct_p95_s_strictly_better':'JCT P95 更快',
                 'analysis_exact_throughput_at_least20percent':'吞吐提升至少20%（精确时钟比例）',
                 'analysis_SSD_peak_at_most76GiB':'SSD实占峰值≤76 GiB',
                 'analysis_SSD_cleaner_deletion_near_zero':'SSD删除趋近0（非零阈值待分析侧明确）'}
        rows.append([names.get(name, name), '待定义' if passed is None else '通过' if passed else '未通过'])
    y = table(c, rows, y, [407, 100])
    assert y > 42, ('page3', y)
    c.showPage()
    y = page(c, 4, '实际配置、机器情况与下一步')
    first = configs[arms[0]]
    p = first['profile']
    host = first['actual_host_context']
    devices = host['devices']
    ssd = host['ssd']
    topology = json.loads(ssd['topology'])
    rows = [['项目', '本轮实际记录']]
    rows.extend([
        ['节点 / 并行 / 显存', f"224 / {len(devices)}×{devices[0]['name']} / TP8；每卡{devices[0]['total_mib']} MiB"],
        ['SSD实际设备', f"{len(topology['leaves'])}块NVMe底层设备；全部方法都在224，230未使用"],
        ['模型 / 后端', 'Qwen3.5-122B-A10B / BF16推理；SGLang0.5.21；FA3（triton外壳）+FlashInfer GDN'],
        ['请求 / DAG / 工具等待', '220请求；157依赖边（155 end / 2 start）；到达0.15x，依赖delay×0.15且≤15s'],
        ['GPU KV / Mamba', f"每rank {p['native_slots']:,} KV槽 / {p['recurrent_slots']} recurrent槽；上下文上限{p['context']:,}"],
        ['Host / SSD物理预算', '每rank10,240MiB Host cap，pool参数8；共享SSD cap76 / HIGH48 / LOW38 GiB'],
        ['生成 / 输入冻结', 'temperature=0、ignore_eos、输出长度逐请求冻结；wire f39d9cce…；120,009输出token'],
        ['编译 / 启动', '已测两组各自冷缓存；模型加载/服务启动不在回放吞吐分母，回放期间首次JIT不扣除；不做GPU短窗'],
        ['源码 / 环境', '本次Strong-GG使用冻结原版worker；Full升级v10；Naive/Raw未运行；MoE训练环境未修改']])
    y = table(c, rows, y, [119, 388])
    y = para(c, '历史CAP56的Raw峰值66.43 GiB而未获准入，其完整记录单独保留，不改名当作本轮基线。'
             '本轮采用新CAP76合同，清理HIGH48/LOW38保持不变；原版异步清理并未因此变成硬配额。', y, SMALL)
    if delivery['Naive_run']:
        y = para(c, '下一步：四臂结果已齐，按本轮实测吞吐、首字、分支和SSD成本判断有效负载范围。'
                 '本轮不继续加负载、调参或追加实验；若需独立拆分某一改造的收益，再单独讨论。', y, SMALL)
    else:
        y = para(c, '当前阶段暂不开展Naive/Raw，轻量表及完整机制证据提交分析侧。'
                 '后续按分析侧明确新指令修复或执行实验，直到其宣布验收成功；本报告不是最终验收结论。', y, SMALL)
    y = para(c, '结论边界：每方法一轮合体系统测量，不能证明单项因果或统计显著性；固定token回放评价系统性能，'
             '不评价文本质量。完整实际命令、价格表、设备/NVLink/SSD拓扑、8rank进程、物理排空、源码和归档哈希见配置与索引。', y, SMALL)
    assert y > 42, ('page4', y)
    c.save()
    write(OUT / 'PDF_GENERATED.json', dict(PDF=str(pdf), PDF_sha256=sha256(pdf.read_bytes()).hexdigest(),
        pages=4, generation_is_acceptance=False, requires_root_visual_review=True))
    shutil.copyfile(__file__, OUT / 'build_report.py')
    print(pdf)


if __name__ == '__main__':
    main()
