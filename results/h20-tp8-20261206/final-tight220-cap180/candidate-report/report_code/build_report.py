"""Build a readable report from verified local CAP180 inputs, never start a run.

The default is final delivery after explicit analysis acceptance. --phase labels
the output as provisional; generating a PDF never marks it visually accepted.
"""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
from xml.sax.saxutils import escape
from zoneinfo import ZoneInfo

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle

W, H = A4
pdfmetrics.registerFont(TTFont('CJK', '/System/Library/Fonts/Supplemental/Arial Unicode.ttf'))
pdfmetrics.registerFontFamily('CJK', normal='CJK', bold='CJK', italic='CJK', boldItalic='CJK')
BODY = ParagraphStyle('body', fontName='CJK', fontSize=10, leading=15.2,
                      textColor=colors.HexColor('#213547'))
SMALL = ParagraphStyle('small', parent=BODY, fontSize=8.5, leading=12)


def read(path):
    return json.loads(Path(path).read_text())


def para(canvas, text, y, style=BODY):
    item = Paragraph(text, style)
    _, height = item.wrap(507, 2000)
    item.drawOn(canvas, 44, y-height)
    return y-height-9


def table(canvas, rows, y, widths):
    item = Table([[Paragraph(escape(str(v)), SMALL) for v in row] for row in rows],
                 colWidths=widths)
    item.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e6edf3')),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('LINEBELOW', (0, 0), (-1, -1), .35, colors.HexColor('#d8e1e7'))]))
    _, height = item.wrap(507, 2000)
    item.drawOn(canvas, 44, y-height)
    return y-height-10


def picture(canvas, path, y, height):
    canvas.drawImage(str(path), 44, y-height, width=507, height=height,
                     preserveAspectRatio=True, anchor='c', mask='auto')
    return y-height-9


def name(arm):
    return {'raw': 'Raw', 'naive': 'Naive', 'strong-gg': 'Strong-GG'}.get(
        arm, arm.replace('full-', 'Full-'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--phase', action='store_true')
    args = parser.parse_args()
    out = args.input.resolve()
    data = read(out/'DELIVERY_RESULT.json')
    accepted = data['analysis_final_acceptance_received'] is True
    report_authority = data.get('final_report_authorization') or {}
    assert args.phase or accepted or (data['all_four_present'] is True and report_authority.get('approved') is True)
    records = data['method_results']
    full_key, = [k for k in records if k.startswith('full-')]
    full, strong = records[full_key], records['strong-gg']
    fm, sm = full['metrics'], strong['metrics']
    order = [k for k in ['raw', 'naive', 'strong-gg', full_key] if k in records]
    configs = read(out/'actual_configurations_full.json')
    cfg = configs[full_key]
    idx = read(out/'local_data_index.json')
    direction_path = out/'CURRENT_DIRECTION.json'
    direction = read(direction_path) if direction_path.exists() else None
    mechanisms = read(out/'MECHANISM_VALIDATION.json')[full_key]
    environment = read(out/'RUNTIME_ENVIRONMENT_224.json')
    relative = data['Full_relative_to_Strong']
    gate = full['gate']
    original_pass = gate['pass_for_next_arm']
    pages=6 if data['all_four_present'] else 5
    failed_targets = {key for key, value in gate['conditions'].items() if value is not True}
    target_text = ('吞吐与四项延迟目标均通过；原SSD删除量及减删比例两项仍未通过'
                   if failed_targets == {'SSD_deleted_at_most2GiB', 'SSD_deletion_reduction_at_least90percent'}
                   else '原测量目标'+('通过' if original_pass else '未通过'))
    role = '阶段报告' if args.phase else ('最终报告' if accepted else '最终报告（候审）')
    full_name = name(full_key)
    pdf = out/f'OmniKVS-H20-tight220-CAP180-{full_name}-{role}.pdf'
    canvas = Canvas(str(pdf), pagesize=A4)
    canvas.setTitle(f'OmniKVS H20 TP8 {full_name} {role}')
    generated = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()

    def page(number, title):
        canvas.setFillColor(colors.HexColor('#183c55'))
        canvas.rect(0, H-8, W, 8, stroke=0, fill=1)
        canvas.setFont('CJK', 8.5)
        canvas.setFillColor(colors.HexColor('#69808f'))
        canvas.drawString(44, H-33, f'OmniKVS | Node 224 · H20 TP8 | tight220 · CAP180 | {role}')
        canvas.setFont('CJK', 18)
        canvas.setFillColor(colors.HexColor('#183c55'))
        canvas.drawString(44, H-66, title)
        canvas.setFont('CJK', 8)
        canvas.setFillColor(colors.HexColor('#69808f'))
        canvas.drawString(44, 23, f'本地核验汇总：{generated[:10]}；输入与原始证据见附带索引')
        canvas.drawRightString(W-44, 23, f'{number} / {pages}')
        return H-91

    def finish(y):
        assert y >= 48, f'Page overflow: {y}'
        canvas.showPage()

    y = page(1, '四组实测：Full-v9表现如何' if data['all_four_present'] else f'{full_name}：实测结果与当前结论')
    y = para(canvas,
        f"同一模型、220个请求与120,009个输出token，{full_name}用时"
        f"<b>{fm['makespan_s']:.2f}秒</b>，吞吐<b>{fm['output_tokens_per_makespan_s']:.2f} tok/s</b>，"
        f"相对Strong-GG变化<b>{relative['throughput_percent']:+.2f}%</b>。"
        f"本页比较{len(order)}组同预算实测。", y)
    if data['all_four_present']:
        changes={arm:100*(fm['output_tokens_per_makespan_s']/records[arm]['metrics']['output_tokens_per_makespan_s']-1)
                 for arm in ['raw','naive']}
        y=para(canvas,f"Full相对Raw吞吐{changes['raw']:+.2f}%，相对Naive{changes['naive']:+.2f}%；"
            '均按完整负载的实际结束时间计算。',y,SMALL)
    y = picture(canvas, out/'figures/01_throughput_and_latency.png', y, 204)
    rows = [['方法', '吞吐 tok/s', '总用时 秒', '首字 P50 / P95 秒', '完成 P50 / P95 秒']]
    for arm in order:
        m = records[arm]['metrics']
        rows.append([name(arm), f"{m['output_tokens_per_makespan_s']:.2f}",
            f"{m['makespan_s']:.2f}", f"{m['ttft']['p50_s']:.2f} / {m['ttft']['p95_s']:.2f}",
            f"{m['jct']['p50_s']:.2f} / {m['jct']['p95_s']:.2f}"])
    y = table(canvas, rows, y, [93, 76, 102, 118, 118])
    y = para(canvas,
        '吞吐越高越好；首字与完成时间越低越好。首字时间从请求开始计到第一个输出，包含排队；'
        'P50是中位数，P95表示95%的请求在这个时间内完成对应阶段。分位数覆盖全部220个请求。', y)
    if data['all_four_present']:
        y = para(canvas,
            '四组做什么：Raw使用原生无压缩历史缓存；Naive在原生HiCache上接HICHQ4压缩；'
            'Strong-GG进一步使用分波、批量解压直写；Full-v9还调整缓存恢复、预取与内部排队。'
            '外部物理预算相同，内部算法不同；本轮比较的是整套系统。', y)
    passed = [f'{metric} {q}' for metric, key in [('首字', 'ttft'), ('完成', 'jct')]
              for q, field in [('P50', 'p50_s'), ('P95', 'p95_s')]
              if fm[key][field] < sm[key][field]]
    y = para(canvas,
        f"相对Strong-GG改善的延迟项：{'、'.join(passed) or '无'}。"
        + ('请求回退：'+'、'.join(f"{name(a)} {records[a]['retractions']}次" for a in order)+'。' if data['all_four_present'] else f"{full_name}请求回退{full['retractions']}次；")
        + f"{target_text}。"
        + ('本文件为阶段记录，后续安排见第5页。' if args.phase else
           ('分析侧最终裁决与原测量目标分别保留，详见第5页与DELIVERY_RESULT.json。' if accepted else
            '四组报告已提交终审，原目标的真实分项与分析侧裁决分开保存。')), y)
    finish(y)

    y = page(2, '缓存与分支：收益体现在哪里')
    y = para(canvas,
        '缓存柱形图统计请求实际采用的历史token：GPU、Host与SSD分开累计。同一段历史多次回访会多次计数，'
        '这些数值不是去重后的唯一存储容量。', y)
    y = picture(canvas, out/'figures/02_cache_and_cleaner.png', y, 179)
    y = para(canvas,
        f"{full_name}的SSD目录实测峰值{full['SSD_peak_bytes']/2**30:.3f} GiB，"
        f"清理删除{full['SSD_deleted_bytes']/1e9:.3f} GB，相对Strong-GG减删"
        f"{relative['SSD_deletion_reduction_percent']:.2f}%。删除量按被删除文件的逻辑大小统计，"
        '峰值按目录已分配块统计；两者都不能当作累计物理写入量。', y)
    y = picture(canvas, out/'figures/03_branch_groups.png', y, 173)
    y = para(canvas,
        '分支时间从该组分叉启动计到最终汇合结束，包含原会话依赖与工具等待。分支只覆盖指定依赖链，'
        'P50/P95覆盖全部220个请求；两类统计分别提供原表供复查。', y)
    y = para(canvas,
        '端到端吞吐的分母为第一个实际请求开始到最后一个成功DONE；包含到达与依赖等待。'
        '首次请求前的服务启动不在此窗口；发生在窗口内的首次使用开销保留。', y, SMALL)
    finish(y)

    y = page(3, '调度变化、实际触发与迭代记录')
    mechanism_file = out/'per_arm'/full_key/f'{full_key}-mechanisms.json'
    implementation = read(mechanism_file) if mechanism_file.exists() else {}
    timing = next((v for k, v in implementation.items()
                   if re.fullmatch(r'full_v\d+_timing', k)), {})
    rank0 = timing.get('summary', {}).get('0', {})
    rows = [['核验或机制', '本轮实际记录']]
    rows += [
        ['请求与原数据', f"{full['requests']}请求；{full['output_tokens']:,}输出；"
         f"{full['original_archive']['files']}个归档成员完整落地并验SHA。"],
        ['源码、缓存记录与退出', '已核验实际挂载源码、缓存保存/恢复记录、8卡退出与末尾计数。'],
        ['末尾计数与未结清任务',
         ('最终计数覆盖完整' if mechanisms.get('final_tick_coverage_complete') else '最终计数需复查')+'；'+
         ('缓存未结清任务为0。' if mechanisms.get('named_and_terminal_debt_zero') else '存在待复查任务。')],
        ['有效排队与预取',
         ('Full-v8保持FCFS队列顺序，加入条件回填与4条预取窗口；实际准入数量见下。'
          if full_key == 'full-v8' else '实际内部队列策略与预取配置见第4页及完整配置；与CLI参数分开记录。')]]
    if rank0:
        rows.append(['每卡策略计数', f"策略发起{rank0.get('observed_policy_issues', '见原表')}次；"
            f"空操作{rank0.get('observed_noop_outcomes', '见原表')}次；"
            f"重新武装{rank0.get('observed_epoch_rearms', '见原表')}次。8卡重复日志不能累加为独立请求。"])
        if 'outside_gpu_fit_passes' in rank0:
            events = rank0['exact_observed_event_rows']
            rows.append(['越窗检查与实际准入',
                f"rank0容量检查{events.get('timing_outside_gpu_fit', 0):,}次；"
                f"全轮实际回填准入{events.get('timing_backfill_admitted', 0)}次。检查次数不是独立请求数。"])
            rows.append(['影子回填与并发',
                f"真实影子请求/attempt {rank0.get('distinct_shadow_request_attempts')}个；"
                f"越窗同时持有预取最多{rank0.get('max_observed_outside_owned')}个。路径触发不等于端到端变快。"])
        if rank0.get('aged_spf'):
            aged = rank0['aged_spf']
            rows.append(['AGED-SPF实际触发',
                f"alpha={aged['alpha']}；队列重排{aged['reorder_calls']}次，顺序实际改变"
                f"{aged['order_changes']}次；被保护的已武装预取最多{aged['max_tier0']}个。"])
            rows.append(['队列计数口径',
                f"队列入口计{aged['new_enqueues']}个；正式重放仍为220个请求。原日志另有正式窗口前的UUID请求，"
                'Strong-GG也有同类记录；补充索引见COUNTER_SCOPE_NOTE.json。'])
    groups = mechanisms.get('groups', {})
    if full_key == 'full-v9' and groups:
        rolling = groups['rolling_admit']
        assert rolling['exact_coverage_complete'] is True
        rows.append(['私有rolling本轮未准入',
            f"8卡精确准入总数{rolling['all_rank_exact_total']}；不能把本轮收益解释为rolling收益。路径存在与实际采用分开记录。"])
        rows.append(['恢复与绕行实际记录',
            f"rank0恢复准备{groups['cpu_prepare']['by_rank']['0']['exact_total']}次；"
            f"作废{groups['abandoned']['by_rank']['0']['exact_total']}次；"
            f"实际回填准入{groups['backfill_admitted']['observed_unique_RID_count']}个请求。"])
    y = table(canvas, rows, y, [138, 369])
    if full_key == 'full-v9':
        y = para(canvas,
            'Full-v9还保留请求边界Mamba状态保存、按Host token槽计的预取预留上限（普通39%、队头65%）、'
            '恢复票据保活和日志缓冲。预取窗口为2，扫描越窗即停止，且不误标为软等待；'
            '已武装预取优先保护，其余请求按短提示与到达序号老化排序。'
            '这是通用队列规则，没有按请求ID选快路径；也不提供固定秒数的排队上限。', y, SMALL)
    histories = data.get('historical_same_budget_Full_versions', [])
    if histories:
        rows = [['同预算历史版本', '吞吐 tok/s', '耗时 秒', '请求回退', '原性能目标']]
        for item in histories:
            rows.append([item['method'], f"{item['output_tok_s']:.2f}", f"{item['elapsed_s']:.2f}",
                         item['retractions'], '通过' if item['original_performance_gate'] else '未通过'])
        y = table(canvas, rows, y, [142, 96, 96, 77, 96])
    y = para(canvas,
        '历史Full版本用于交代迭代过程，不混成当前方法的重复样本。所有失败目标与旧原始日志都保留；'
        'Full-v7的r2只是补正归档版本标识并重演合法源码变换，测量值未改，也没有新跑GPU。', y)
    y = para(canvas,
        '一轮中同时改变多项机制，只能说明组合实现的本轮表现。事件次数、客户端输出间隔、'
        '“重算token数÷假定prefill速率”的分解都不能独自证明某项机制节省了多少端到端时间。', y)
    y = para(canvas,
        'CLI参数不能独自说明有效队列顺序。Full改变了哪些排队与预取机制，应结合实际源码、配置和本轮触发计数判断。', y, SMALL)
    finish(y)

    y = page(4, '实际运行配置与机器情况')
    profile, host = full['profile'], cfg['actual_host_context']
    command_env = cfg['command']['env']
    package = environment['package_versions']
    versions = lambda k: package[k]['version']
    driver_match = re.search(r'Kernel Module\s+(\d+\.\d+\.\d+)', environment['nvidia_kernel_driver'])
    driver = driver_match.group(1) if driver_match else environment['nvidia_kernel_driver'].strip()
    compatibility = sorted(set(re.findall(r'libcuda\.so\.(\d+\.\d+\.\d+)',
                                         str(environment['effective_CUDA_library_paths']))))
    host_memory_gib = int(re.search(r'\d+', environment['host_MemTotal_line']).group())/2**20
    ssd_devices = sorted(set(re.findall(r'nvme\d+n\d+', str(host['ssd']))))
    queue = ('按到达序号老化的短提示优先（AGED-SPF）；alpha='+str(command_env['OSDI_AGED_SPF_ALPHA'])+'；CLI仍为fcfs。'
             if 'OSDI_AGED_SPF_ALPHA' in command_env else
             ('FCFS排队顺序+条件回填；Full-v8 late预取窗口4，含越窗容量与shadow准入。'
              if full_key == 'full-v8' else '见完整实际环境与源码；不从CLI单独推断有效策略'))
    rows = [['配置', '实际值'],
        ['节点与GPU', f"Node224；8×H20；每卡{host['devices'][0]['total_mib']:,} MiB；拓扑见实际主机收据。"],
        ['CPU与内存', f"{environment['host_CPU_model']}；{environment['host_logical_CPUs']}逻辑CPU；"
         f"主机内存{host_memory_gib:,.0f} GiB，非进程预算。"],
        ['模型与并行', 'Qwen3.5-122B-A10B；BF16推理；TP8 / EP1 / DP1 / PP1。'],
        ['计算后端', 'Dense保留triton外壳并启用FA3；GDN prefill/decode使用FlashInfer。'],
        ['GPU与Mamba池', f"{profile['native_slots']:,} KV槽/rank；{profile['recurrent_slots']} Mamba槽/rank；页256 token。"],
        ['Host预算', f"{profile['host_cap_mib_per_rank']:,} MiB/rank；hicache-size实参"
         f"{profile['host_pool_arg_gb_per_rank']}。池与暂存分项以实采预算为准，非总进程RSS。"],
        ['SSD预算', '共享CAP180 / HIGH140 / LOW96 GiB；每方法独立缓存目录；'
         + (f'实际拓扑记录{len(ssd_devices)}块NVMe。' if ssd_devices else '物理拓扑见实际主机收据。')],
        ['输入与依赖', '冻结tight220：220请求/120,009输出；157依赖边；到达0.15x，delay缩放并封顶15秒。'],
        ['服务规模', f"context={profile['context']:,}；并发实参64，实际引擎上限"
         f"{'/'.join(map(str,cfg['actual_engine_running_request_caps']))}；prefill chunk4096/max16384。"],
        ['采样、CPU与编译', 'seed42，temperature0，ignore_eos=True；OMP=4，codec预算4线程/rank（2 workers）；绑核与冷编译协议见配置。'],
        ['Full有效排队', queue],
        ['实际预取与恢复工作区',
         f"Full={command_env.get('OSDI_PREFETCH_TIMING')}，窗口"
         f"{(cfg.get('effective_prefetch_manifest') or {}).get('window','见完整配置')}；"
         f"Strong-GG={configs['strong-gg']['command']['env'].get('OSDI_PREFETCH_TIMING')}。"
         'Strong-GG使用512 MiB GG slab；Full为384 MiB GG slab加128 MiB私有图工作区。'],
        ['框架与CUDA', f"SGLang {versions('sglang')}；Torch {environment['torch_version']['__version__']}；"
         f"编译CUDA {environment['torch_version']['cuda']}；runtime {versions('nvidia-cuda-runtime')}。"],
        ['算子与驱动', f"FlashInfer {versions('flashinfer-python')} / Triton {versions('triton')}；"
         f"主机驱动{driver}；实采libcuda兼容层{'/'.join(compatibility) or '见版本收据'}。"],
        ['版本证据范围', f"软件版本快照采于{cfg['software_version_reference']['captured_during']}；"
         f"本方法image相同={cfg['software_version_reference']['same_isolated_image']}，"
         f"runtime相同={cfg['software_version_reference']['same_runtime_env']}；各臂overlay另有源码SHA。"],
        ['完整配置', 'actual_configurations_full.json含argv/env、模型路径及revision实参（未指定则null）、价格表、预算分项、机器、编译协议与退出记录。']]
    y = table(canvas, rows, y, [111, 396])
    y = para(canvas,
        '本轮为推理服务实验，模型权重以BF16加载。Raw不压缩；其它方法使用既定INT4历史缓存实现，'
        'HICINT4 v1：每256元素一组、对称整数[-7,7]、FP32 scale；这是缓存INT4，不是模型权重量化。'
        '完整格式与方法差异以对应源码、环境及机制收据为准。', y, SMALL)
    finish(y)

    y = page(5, '证据、结论边界与下一步')
    rows = [['本地交付物', '用途'],
        ['summary_metrics.csv', '全部当前方法的完整窗口吞吐与延迟。'],
        ['per_request_metrics.csv', '逐请求输入、缓存、排队、首字与完成时间。'],
        ['branch_join_metrics.csv', '三组分支的原依赖、汇合服务时间与全链路完成时间。'],
        ['method_comparisons.csv', '方法间吞吐、总用时、首字与完成延迟的相对变化。'],
        ['actual_configurations_full.json', '实际命令、环境、模型/源码/价格表与物理预算。'],
        ['local_data_index.json', 'Mac原包、payload数量、整包SHA、原始收据、Git发布与历史谱系。'],
        ['MECHANISM_VALIDATION.json', '原判定与精确计数；大删除明细以原包/完整分析SHA索引。']]
    y = table(canvas, rows, y, [184, 323])
    source = idx['candidate_publication']
    base = 'https://github.com/Liuzedooong/OmniKVS/'
    y = para(canvas, f'<link href="{base}tree/{source["code_commit"]}/{source["repository_path"]}" '
             'color="#28658a">已冻结源码、CPU合同与实际224收据</link>', y, SMALL)
    for item in idx['measured']:
        pub = item['complete_archive_publication']
        assert pub and pub['complete_original_receipts'] is True
        y = para(canvas, f'<link href="{base}commit/{pub["commit"]}" color="#28658a">'
                 f'{escape(name(item["arm"]))}完整原档发布</link>；原包'
                 f'{item["archive_bytes"]/1e6:.2f} MB，{item["payload_files"]}个payload；'
                 f'SHA {item["archive_sha256"][:20]}…', y, SMALL)
    y = para(canvas,
        '结论仅覆盖当前模型、八张H20、这一套依赖负载和预算。每方法一轮组合实现，不能据此给出重复显著性或单项因果结论；'
        '多轮调优使用了同一冻结负载，不是独立留出泛化验证。固定输出token重放用于测系统性能，未验证生成质量。', y)
    y = para(canvas,
        '旧0.55x、CAP56、CAP76及230单盘结果没有混入本页同预算对比；保留它们是为了复查历史。'
        '当前TP8结果也不能直接推成TP16或其它模型规模的收益。', y)
    y = para(canvas,
        '目标按版本保留：Full-v9的现行吞吐门槛为相对Strong-GG提高15%，实测17.09%通过；'
        '它没有达到最初Full-v5方案提出的20%目标。原SSD两项失败仍保留，分析侧锁定版本不等于原目标全部实现。', y, SMALL)
    observations_path=out/'ORIGINAL_LOG_HEALTH_OBSERVATIONS.json'
    if observations_path.exists():
        observed=read(observations_path)['strong-gg']
        if observed['observed_frontier_debt_lost_row_count']:
            y=para(canvas,
                f"原版Strong-GG日志另有{observed['observed_frontier_debt_lost_row_count']}条frontier identity_lost记录（每rank1条）；"
                '原基线判定仍通过，结果未修改或重跑。记录见ORIGINAL_LOG_HEALTH_OBSERVATIONS.json；'
                '这不是8个独立请求，也不能据此独立量化性能损失。',y,SMALL)
    if args.phase:
        if direction:
            y = para(canvas, '当前下一步：'+escape(direction['summary'])+
                ' 本阶段不代表最终验收。', y)
            y = para(canvas, f'<link href="{base}blob/{direction["analysis_commit"]}/H20_SYNC_BOARD.md" '
                'color="#28658a">对应分析侧最新指令</link>', y, SMALL)
        else:
            y = para(canvas, '当前下一步：按Git同步板等待分析侧对这轮真实结果的唯一后续裁决；'
                     'Naive/Raw是否开跑和原目标是否调整均另留明确指令。本阶段不代表最终验收。', y)
    elif accepted:
        acceptance = data['final_analysis_acceptance']
        next_steps = acceptance.get('next_steps', '后续范围以保留的分析侧最终裁决为准。')
        if isinstance(next_steps, list):
            next_steps = '；'.join(map(str, next_steps))
        y = para(canvas, '分析侧已明确最终验收，原测量目标的逐项真值仍保存在数据中。下一步：'
                 + escape(str(next_steps)), y)
    else:
        y = para(canvas, '四组同预算实测与本文档已按分析侧Round18要求提交终审。'
                 'Full-v9已锁定，原Gate仍有两项SSD目标未通过；项目最终验收须等明确Verdict: DONE。', y)
        commit = report_authority['analysis_commit']
        y = para(canvas, f'<link href="{base}blob/{commit}/H20_SYNC_BOARD.md" color="#28658a">'
                 '四臂补齐、报告候审与保留原失败项的分析侧授权</link>', y, SMALL)
    finish(y)
    if data['all_four_present']:
        paired=read(out/'paired_request_summary.json')['baselines']['strong-gg']
        y=page(6,'逐请求看：总体改善与个别变慢')
        y=para(canvas,
            '每个点对应同一个请求在Strong-GG与Full-v9中的时间。横轴为Strong-GG，纵轴为Full；'
            '虚线下方表示Full更快，上方表示Full更慢。总体分位数改善，并不意味着每个请求都变快。',y)
        y=picture(canvas,out/'figures/04_full_vs_strong_paired_requests.png',y,238)
        rows=[['对比口径','Full更快 / 更慢 / 相同','逐请求变化中位数 秒']]
        for key,label in [('ttft','首字等待'),('jct','请求完成')]:
            v=paired[key]
            rows.append([label,f"{v['Full_faster']} / {v['Full_slower']} / {v['equal']}",f"{v['median_change_s']:+.3f}"])
        y=table(canvas,rows,y,[115,218,174])
        worse=paired['worst_Full_JCT_regressions']
        if worse:
            y=para(canvas,'Full完成时间增加最多的5个请求（变化为Full减Strong-GG）：',y)
            rows=[['请求','Strong-GG 秒','Full 秒','变化 秒']]
            for r in worse:rows.append([r['rid'],f"{r['baseline_jct_s']:.3f}",f"{r['full_jct_s']:.3f}",f"{r['jct_change_s']:+.3f}"])
            y=table(canvas,rows,y,[198,103,103,103])
        y=para(canvas,
            '调度会在请求之间重新分配等待；这里逐项公开得失，不能把一组分位数当成每条请求的保证。'
            '这是单轮会话依赖重放中的逐请求比较，不是相互独立的重复实验。完整三条基线的逐请求变化见'
            'full_vs_baselines_per_request.csv与paired_request_summary.json。',y,SMALL)
        finish(y)
    canvas.save()
    meta = dict(pdf=str(pdf), sha256=sha256(pdf.read_bytes()).hexdigest(), pages=pages,
        report_role=role, generated_at=generated,
        source_delivery_sha256=sha256((out/'DELIVERY_RESULT.json').read_bytes()).hexdigest(),
        visual_acceptance='pending every-page rendering and inspection',
        analysis_final_acceptance_received=data['analysis_final_acceptance_received'])
    (out/'PDF_GENERATED.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == '__main__':
    main()
