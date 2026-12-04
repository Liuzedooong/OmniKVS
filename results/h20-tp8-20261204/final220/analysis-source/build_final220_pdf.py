"""Render a readable Chinese report from the complete, reviewed local comparison."""
from pathlib import Path
from xml.sax.saxutils import escape
import csv
import json
import os

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'outputs/omnikvs-h20-final220-20261204'
os.environ.setdefault('MPLCONFIGDIR', str(HERE / 'matplotlib-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, StyleSheet1
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

ARMS = ['raw', 'naive', 'strong-gg', 'full']
LABEL = dict(raw='Raw', naive='Naive', **{'strong-gg':'Strong-GG', 'full':'Full'})
PALETTE = dict(raw='#7a8590', naive='#367bb8', **{'strong-gg':'#c17b36', 'full':'#178875'})
FONT = '/System/Library/Fonts/Supplemental/Arial Unicode.ttf'


def read(path):
    return json.loads(Path(path).read_text())


def main():
    result = read(OUT / 'four-arm.json')
    assert result['status'] == 'all_four_original_local_arms_verified' and result['node'] == '224'
    data = result['arms']
    rows = list(csv.DictReader((OUT / 'per_request_metrics.csv').open()))
    branches = list(csv.DictReader((OUT / 'branch_join_metrics.csv').open()))
    completion = read(OUT / 'request_completion_times.json')
    liveness = read(OUT / 'ordinary_progress_during_parallel_branches.json')
    full_path = read(OUT / 'full_execution_path_evidence.json')
    figures = OUT / 'figures'; figures.mkdir(exist_ok=True)
    font_manager.fontManager.addfont(FONT)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=FONT).get_name(),
        'font.size':9, 'axes.spines.top':False, 'axes.spines.right':False,
        'axes.grid':True, 'grid.alpha':.16, 'axes.axisbelow':True, 'savefig.bbox':'tight'})

    def save(fig, name):
        fig.savefig(figures / (name+'.png'), dpi=190)
        fig.savefig(figures / (name+'.pdf'))
        plt.close(fig)

    fig, axes = plt.subplots(1,3,figsize=(10,2.8),constrained_layout=True)
    specs = [('output_tokens_per_makespan_s','整窗输出吞吐\n(token/s，越高越好)'),
             ('ttft50','首字时间中位数\n(秒，越低越好)'),('ttft95','首字时间P95\n(秒，越低越好)')]
    for ax,(key,title) in zip(axes,specs):
        values=[data[a]['timings']['ttft']['p50_s' if key=='ttft50' else 'p95_s']
                if key.startswith('ttft') else data[a]['timings'][key] for a in ARMS]
        ax.bar([LABEL[a] for a in ARMS],values,color=[PALETTE[a] for a in ARMS],width=.65)
        ax.set_title(title,fontsize=11);ax.tick_params(axis='x',labelrotation=20)
        ax.set_ylim(0,max(values)*1.24)
        for i,v in enumerate(values):ax.text(i,v+max(values)*.025,f'{v:.1f}',ha='center',fontsize=9)
    save(fig,'01-overview')
    fig, axes=plt.subplots(1,2,figsize=(10,3.25),constrained_layout=True)
    for arm in ARMS:
        values=np.sort([float(r['ttft_s']) for r in rows if r['arm']==arm])
        axes[0].step(values,np.arange(1,len(values)+1)/len(values)*100,where='post',label=LABEL[arm],color=PALETTE[arm])
        values=completion[arm]
        axes[1].step([0,*values],list(range(len(values)+1)),where='post',label=LABEL[arm],color=PALETTE[arm])
    axes[0].set(xlabel='首字时间(秒)',ylabel='请求累计比例(%)',title='首字时间分布')
    axes[1].set(xlabel='首条请求开始后的时间(秒)',ylabel='已完成请求数',title='同一因果工作负载的完成过程')
    for ax in axes:ax.legend(frameon=False,fontsize=8)
    save(fig,'02-latency-and-completion')
    names=sorted({r['segment'] for r in branches},key=lambda v:int(v.rsplit('-',1)[1]))
    fig,ax=plt.subplots(figsize=(10,3.1),constrained_layout=True);x=np.arange(len(names))
    for i,arm in enumerate(ARMS):
        values={r['segment']:float(r['span_s']) for r in branches if r['arm']==arm}
        ax.bar(x+(i-1.5)*.19,[values[n] for n in names],.18,label=LABEL[arm],color=PALETTE[arm])
    ax.set_xticks(x,[f'分支窗{i+1}\n{n}' for i,n in enumerate(names)])
    ax.set(ylabel='分支窗到汇合完成的跨度(秒)')
    ax.legend(frameon=False,ncol=4,fontsize=9,loc='upper center',bbox_to_anchor=(.5,1.16))
    save(fig,'03-branch-joins')
    fig,ax=plt.subplots(figsize=(10,2.8),constrained_layout=True);bottom=np.zeros(4)
    for tier,label,color in [('device','GPU复用','#5f96c1'),('host','Host复用','#35a68c'),('storage','SSD复用','#d69a50')]:
        values=np.array([data[a]['cache_tokens'][tier]/1e6 for a in ARMS]);ax.bar([LABEL[a] for a in ARMS],values,bottom=bottom,label=label,color=color,width=.6);bottom+=values
    ax.set(ylabel='累计复用token次数(百万)')
    ax.legend(frameon=False,ncol=3,fontsize=9,loc='upper center',bbox_to_anchor=(.5,1.18))
    save(fig,'04-cache-adoption')

    pdfmetrics.registerFont(TTFont('CN220',FONT))
    styles=StyleSheet1()
    for name,size,leading,color in [('CN',10.2,15.8,'#283847'),('small',8.5,12.6,'#586775'),('title',23,31,'#153e51'),('heading',16,23,'#153e51'),('cell',8.8,12.5,'#283847')]:
        styles.add(ParagraphStyle(name,fontName='CN220',fontSize=size,leading=leading,wordWrap='CJK',spaceAfter=8 if name!='cell' else 0,textColor=colors.HexColor(color)))
    story=[]
    def p(text,style='CN'):story.append(Paragraph(text,styles[style]))
    def page(title):story.append(PageBreak());p(title,'heading')
    def table(values,widths):
        t=Table([[Paragraph(escape(str(v)),styles['cell']) for v in row] for row in values],colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e7f0f4')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f7f9fa')]),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),('LINEBELOW',(0,0),(-1,0),.5,colors.HexColor('#a1b5bf'))]));story.extend([t,Spacer(1,9)])
    def picture(name,height):
        from PIL import Image as PILImage
        path=figures/(name+'.png');w,h=PILImage.open(path).size;width=min(499,height*w/h)
        story.extend([Image(str(path),width=width,height=width*h/w),Spacer(1,9)])
    def branch_mean(arm):return float(np.mean([float(r['span_s']) for r in branches if r['arm']==arm]))
    def v(arm,key):return data[arm]['timings'][key]
    f,s,n=data['full'],data['strong-gg'],data['naive']
    fastest=max(ARMS,key=lambda a:v(a,'output_tokens_per_makespan_s'))
    p('OmniKVS · 八张H20<br/>220请求正式对照','title')
    p('Qwen3.5-122B-A10B · TP8 · FA3 + FlashInfer · 全部正式测量在224 · 2026-12-04','small')
    p(f"本轮{LABEL[fastest]}完成整批请求最快。Full相对Strong-GG的首字中位数从{v('strong-gg','ttft')['p50_s']:.2f}s降到{v('full','ttft')['p50_s']:.2f}s；但整窗吞吐下降{(1-v('full','output_tokens_per_makespan_s')/v('strong-gg','output_tokens_per_makespan_s'))*100:.1f}%，TTFT P95从{v('strong-gg','ttft')['p95_s']:.2f}s升到{v('full','ttft')['p95_s']:.2f}s。Full在本轮没有体现相对强压缩的整体优势。")
    table([['方法','完成窗口s','输出token/s','TTFT中位s','TTFT P95 s','JCT P95 s'],*[[LABEL[a],f"{v(a,'makespan_s'):.1f}",f"{v(a,'output_tokens_per_makespan_s'):.1f}",f"{v(a,'ttft')['p50_s']:.2f}",f"{v(a,'ttft')['p95_s']:.2f}",f"{v(a,'jct')['p95_s']:.2f}"] for a in ARMS]],[83,84,83,83,83,83])
    picture('01-overview',181)
    p('每组220个请求、120009个输出token，输入、依赖和物理预算相同。Naive复用已完整验收的一轮；Full、Strong-GG和Raw使用同一冻结输入连续执行。所有原始数据完整保存在本地并独立核验。','small')
    if not full_path['mandatory_private_admit_or_bind_events']:
        p('关键边界：本轮Full没有实际进入私有rolling分支。它的性能行反映这套配置在当前负载下选择原生路径的表现，不能当作私有执行或价格驱动联合优化的收益证明。','small')
    p('TTFT是客户端等待第一个输出token的时间；JCT是单个请求从提交到完成的时间；P95表示95%的请求不超过该值。整窗吞吐包括实际工具等待和请求依赖，不能当作GPU满载极限吞吐。','small')

    page('1　比较的是哪套输入、哪种预算')
    table([['项目','本轮实际条件'],['模型与服务','Qwen3.5-122B-A10B；BF16模型计算；SGLang0.5.21；单节点8张H20、TP8。'],['224硬件','每卡97871MiB；Intel Xeon Platinum8469C；任务盘vgdata-data由三块Intel NVMe组成，ext4。'],['实际隔离运行时','Torch2.13.0、CUDA13.0、Triton3.7.1、NCCL2.29.7；GPU驱动550.127.08。当前shell版本不代替服务版本。'],['共同后端','Dense保留triton外壳，SGLANG_USE_SGL_FA3_KERNEL=1；GDN prefill/decode使用FlashInfer。'],['GPU池与并发','native_slots=393216；recurrent_slots=197；context=262144；max_running_requests=64；HBM余量目标8192MiB/rank。'],['Host和SSD','Host总上限10240MiB/rank，Host池启动参数8；SSD上限96GiB，cleaner高/低水位80/64GiB。'],['输入与依赖','220请求，14226624个输入token位置，120009输出token；70个闭合源窗口，3个分支汇合，24个4–7分钟长回访。'],['到达与生成','到达缩放0.55，依赖/工具等待不缩放；temperature=0、seed=42、固定输出上限、忽略EOS；page=256、chunked prefill=4096、max prefill tokens=16384。'],['冻结方式','Naive实际平均排队19.70s、TTFT P95 61.16s、SSD采用10.91%、0回退后，用户接受直接冻结。额外260校准不进入本对照。']],[110,389])
    p('工作负载重放源会话的长度、前缀块复用、依赖和分支关系；token ID按块确定性生成，不是原始会话文本。各方法遵守同一因果规则：前序完成更早，后续也可能更早发出，因此实际HTTP时间线可以不同。')
    p('内部空间分配是方法的一部分：Raw/Naive保留原缓冲配置；Full/Strong-GG使用384MiB raw暂存和256MiB恢复缓冲。总预算相同不代表内部布局完全相同。完整启动参数、环境和逐rank预算在actual_configurations_full.json。','small')

    page('2　首字、排队和整批完成分别看')
    picture('02-latency-and-completion',239)
    def triton_changes(arm):
        census=data[arm]['triton_census']['through_response_census']
        return f"{len(census['added'])}/{len(census['rewritten'])}"
    table([['方法','平均排队s','TTFT平均s','JCT中位s','输出包最大间隔s','Triton新增/改写'],*[[LABEL[a],f"{data[a]['queue_s']['mean']:.2f}",f"{v(a,'ttft')['mean_s']:.2f}",f"{v(a,'jct')['p50_s']:.2f}",f"{v(a,'token_bearing_SSE_chunk_gaps')['max_s']:.2f}",triton_changes(a)] for a in ARMS]],[75,80,80,80,106,78])
    p('左图越靠左，越多请求更早出首字；曲线右端揭示最慢一批请求。右图显示整批因果请求何时完成，包含会话等待，不能通过删掉慢请求提高成绩。')
    p('输出包间隔来自客户端相邻“有新增token”的SSE事件，排除首字等待和DONE尾部；它不是单个token的GPU计算时间。排队、Host/SSD恢复、prefill和decode可能互相影响，不能把每rank累计耗时相加当成全机停顿。','small')
    p('所有百分位使用线性插值。每组只有一轮正式运行，本报告描述这套固定条件下的观察结果，不给跨负载或统计显著性结论。','small')
    p('Triton项是请求窗新增/改写的PTX、CUBIN文件数，不是编译耗时，也不覆盖其他GPU库的全部编译。使用同臂编译缓存候选和正常键查找；所有真实窗内等待保留，不做估计扣时。','small')

    page('3　分支汇合：从共同起点到汇合完成')
    picture('03-branch-joins',214)
    table([['方法','三个分支窗平均跨度s','最长跨度s','汇合请求自身JCT均值s'],*[[LABEL[a],f"{branch_mean(a):.2f}",f"{max(float(r['span_s']) for r in branches if r['arm']==a):.2f}",f"{np.mean([float(r['join_jct_s']) for r in branches if r['arm']==a]):.2f}"] for a in ARMS]],[96,137,129,137])
    p(f"Full的平均分支跨度是Strong-GG的{branch_mean('full')/branch_mean('strong-gg'):.3f}倍，是Naive的{branch_mean('full')/branch_mean('naive'):.3f}倍。这个跨度与汇合请求自己的JCT分别统计，避免把前面分支和工具等待丢掉。")
    p('优先从分支终端请求的最近共同请求祖先开始，量到汇合请求收到DONE；若选定源窗口没有共同请求祖先，则从该闭合分支窗第一条实际请求开始。每个窗口的起点、汇合ID和定义都列在branch_join_metrics.csv。')
    p('在同一分支窗至少两个请求在途时，普通请求收到的新token为：'+ '；'.join(f"{LABEL[a]} {liveness[a]['tokens_received']:,}个，涉及{liveness[a]['ordinary_requests_with_progress']}个普通请求" for a in ARMS)+'。这是客户端实际进展，不能解释成GPU内核同时执行。','small')

    page('4　实际复用了哪些历史')
    picture('04-cache-adoption',185)
    table([['方法','Host token次数','SSD token次数','SSD采用占比','SSD峰值GiB'],*[[LABEL[a],f"{data[a]['cache_tokens']['host']:,}",f"{data[a]['cache_tokens']['storage']:,}",f"{data[a]['ssd_fraction']*100:.2f}%",f"{data[a]['ssd_peak_bytes']/2**30:.2f}" if data[a]['ssd_peak_bytes'] is not None else '未提供'] for a in ARMS]],[80,120,120,92,87])
    p('图表统计服务端实际采用的历史token次数：同一历史被多次回访会重复计数，不是唯一token数或物理字节数。SSD采用占比以GPU、Host、SSD累计采用量之和为分母。SSD实际读取与最终新增KV采用也要分开，读取不自动意味着采用。')
    p('三个压缩配置实际采用的Host/SSD历史都多于Raw。Full累计采用约6.70百万次历史token，Strong-GG约6.63百万次；端到端表现仍要结合恢复和调度成本判断。Raw保留原缓存策略及正常未命中。')
    p('Raw使用原精度历史；Naive采用原生HiCache路径和HICHQ4；Strong-GG加入GG编解码、CRC和恢复流水线；Full还装载调度、Host视图、局部原生页和私有混批模块。装载不等于每个分支都实际执行。HICHQ4是分组INT4格式，不能写成GPU FP4计算。','small')

    page('5　Full实际走了哪些路径')
    table([['原始运行证据','本轮观察'],['真实私有rolling准入/绑定事件',str(len(full_path['mandatory_private_admit_or_bind_events']))],['非空active_private_rids',str(full_path['nonempty_active_private_rids'])],['联合选择的独立请求数',str(len(full_path['quoted_unique_requests']))],['联合价格状态',', '.join(full_path['quote_price_statuses'])],['实际提交路径',', '.join(full_path['submitted_actual_actions'])],['被rolling上限延后的独立请求数',str(len(full_path['cap_deferred_unique_requests']))]],[260,239])
    p('本轮记录了8个rank的一次联合选择：候选含native和rolling，价格状态为no_tp2_price，最终实际提交native。不存在私有rolling准入和绑定记录，等待队列记录中的active_private_rids也始终为空；源码在真正准入/绑定后必写这些事件。启动图捕获和预热不冒充正式窗口采用。')
    p('四系数H20等待模型有实际控制作用；配对联合价格是另一接口。现有接口仍含旧TP2形状和两设备约束，不能把四系数文件改名就称为已完成TP8配对标定。work_incumbent的工作量后备选择也不等于配对时间价格。')
    p('这解释了本轮能够评价的范围：四种配置在同一负载下的真实服务表现已经测量，私有rolling和价格驱动联合优化的收益没有得到覆盖。仅凭no_tp2_price不能证明补齐价格后一定会选rolling或一定会更快。')
    p('若后续目标是验证这部分收益，应先明确TP8的有效候选和价格接口，再检验它们是否改变实际选择与完成时间。本轮按用户冻结输入完成既定对照，没有为制造收益另加负载或实验。完整逐行证据见full_execution_path_evidence.json。','small')

    page('6　修了什么，哪些结论有边界')
    p('开发阶段确认并修复了一处真实错误：CPU校验是否分批，被错误地绑到GPU额度是否超额。一个已有120,320 token Host历史的请求，CPU校验任务约369.51MiB，超过336MiB单次配额；GPU额度仍够用，旧代码便没有分批，导致整单被拒绝并退回重算。')
    table([['230开发记录，非正式性能行','修复前v05','修复后v06'],['Host实际加载token','0','120,320'],['实际extend/prefill token','121,024','704'],['该请求首字时间s','13.911610','3.210664'],['校验结果','CPU校验整单超额，被拒绝','两批约335.94+33.57MiB；8卡CRC与GPU恢复均完成']],[179,140,180])
    p('身份编码优化及一次动作内复用也保留为Full/Strong-GG的共同修复。Raw、Naive及共享后端代码未改；正式v06与Naive v03的逐文件差异仅落在Full/Strong-GG私有文件。230的历史绝对6.4s/10ms目标已由用户取消，不作为224正式运行门槛。')
    def timing_range(arm,stage):
        values=[group[stage]['p50'] for group in data[arm]['nested_control_timing_ms_by_pid'].values() if stage in group]
        return f'{min(values):.2f}–{max(values):.2f}' if values else '无此观测'
    table([['224正式运行，逐rank p50(ms)','备份action','native内层','writing检查'],*[[LABEL[a],timing_range(a,'backup_action'),timing_range(a,'backup_native'),timing_range(a,'writing_check_total')] for a in ['strong-gg','full']]],[230,90,89,90])
    p('这些区间互相嵌套，writing检查又只记录≥1ms的调用；不相加，也不把八rank的耗时合计成整机停顿。该表保留实际成本，不为达到旧门槛减去某一段计时。','small')
    p('所有正式性能数字来自224。230的一块NVMe与224的三块NVMe配置不同，不能把两节点不同方法的时间拼成最终排序；230的修复与编译缓存证据也不冒充正式性能行。')
    p('本轮验证的是固定输出预算下的服务性能。生成token数量相同不证明生成内容相同，也不证明压缩后的任务质量。固定负载、八卡结果不能直接给出16卡收益或所有负载下的优势区间。')
    p('完整配置见actual_configurations_full.json；逐请求与分支表、源差异、原始归档和SHA见同目录及local_data_index.json。大日志全部本地保留，Git同时提供完整关键日志压缩包。','small')

    def footer(canvas,doc):
        canvas.setFont('CN220',8);canvas.setFillColor(colors.HexColor('#687986'))
        canvas.drawString(46,28,'OmniKVS · H20 TP8 · 同一220请求 · 全部正式测量在224')
        canvas.drawRightString(A4[0]-46,28,str(doc.page))
    path=OUT/'OmniKVS-H20-220请求正式对照报告-20261204.pdf'
    doc=SimpleDocTemplate(str(path),pagesize=A4,leftMargin=46,rightMargin=46,topMargin=43,bottomMargin=45,title='OmniKVS H20 TP8 220请求正式对照报告',author='Codex')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    print(path)


if __name__=='__main__':
    main()
