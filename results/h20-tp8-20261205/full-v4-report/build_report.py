"""Readable four-page update from the one locally verified Full-v4 run."""
from pathlib import Path
from hashlib import sha256
from xml.sax.saxutils import escape
import json
import os
import shutil

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
OUT = PROJECT / 'outputs/omnikvs-h20-full-v4-review-20261205'
OUT.mkdir(exist_ok=True)
FIG = OUT / 'figures'
FIG.mkdir(exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'tmp/matplotlib'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle

FONT = '/System/Library/Fonts/Supplemental/Arial Unicode.ttf'
pdfmetrics.registerFont(TTFont('CJK',FONT))
pdfmetrics.registerFontFamily('CJK',normal='CJK',bold='CJK',italic='CJK',boldItalic='CJK')
ARMS=['raw','naive','strong-gg','full-v4']
LABEL={'raw':'Raw','naive':'Naive','strong-gg':'Strong-GG','full-v4':'Full-v4',
       'full-v2':'Full-v2（历史）','full-v3':'Full-v3（历史）'}
COLOR=['#8c99a4','#3a9c90','#457cae','#cc7544']
W,H=A4
style=ParagraphStyle('body',fontName='CJK',fontSize=10,leading=16,textColor=colors.HexColor('#203243'))
small=ParagraphStyle('small',parent=style,fontSize=8.4,leading=13)


def read(p):return json.loads(Path(p).read_text())
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')


def para(c,text,x,y,width=507,sty=style):
    p=Paragraph(text,sty);_,h=p.wrap(width,1000);p.drawOn(c,x,y-h);return y-h-10


def table(c,rows,y,widths):
    data=[[Paragraph(escape(str(v)),small) for v in row] for row in rows]
    t=Table(data,colWidths=widths,repeatRows=1)
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e6edf3')),
      ('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),7),
      ('TOPPADDING',(0,0),(-1,-1),7),('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#9aadb9')),
      ('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#d9e2e8'))]))
    _,h=t.wrap(507,1000);t.drawOn(c,44,y-h);return y-h-14


def page(c,n,title):
    c.setFillColor(colors.HexColor('#183c55'));c.rect(0,H-8,W,8,fill=1,stroke=0)
    c.setFont('CJK',9);c.setFillColor(colors.HexColor('#69808f'))
    c.drawString(44,H-33,'OmniKVS | H20 TP8 | 冻结 220 / 0.55 | 2026-12-05')
    c.setFont('CJK',19);c.setFillColor(colors.HexColor('#183c55'));c.drawString(44,H-67,title)
    c.setFont('CJK',8);c.setFillColor(colors.HexColor('#69808f'))
    c.drawString(44,23,'仅 Full-v4 新跑一轮；Raw / Naive / Strong-GG 复用既有224正式数据')
    c.drawRightString(W-44,23,f'{n} / 4')
    return H-91


def image(c,name,y,height):
    c.drawImage(str(FIG/name),44,y-height,width=507,height=height,preserveAspectRatio=True,anchor='c',mask='auto')
    return y-height-12


def main():
    result=read(HERE/'analysis/DELIVERY_RESULT.json');m=result['metrics'];q=read(HERE/'analysis/LOCAL_QC.json')
    ready=read(HERE/'bound-v01/READY.json');config=read(HERE/'analysis/actual_configurations_full.json')
    assert q['whole_archive_and_payloads_verified'] and q['all_220_SSE_and_clock_and_dependency_records_verified']
    assert all(m[a]['requests']==220 and m[a]['output_tokens']==120009 for a in ARMS)
    for name in ['summary_metrics.csv','per_request_metrics.csv','branch_join_metrics.csv','DELIVERY_RESULT.json',
                 'actual_configurations_full.json','local_data_index.json']:
        shutil.copyfile(HERE/'analysis'/name,OUT/name)
    shutil.copyfile(HERE/'CPU_CONTRACT_224.json',OUT/'CPU_CONTRACT_224.json')
    shutil.copyfile(HERE.parent/'full-v4-upgrade/CPU_CONTRACT.json',OUT/'CPU_CONTRACT_LOCAL.json')
    shutil.copyfile(HERE/'INITIAL_224_STATUS.json',OUT/'INITIAL_224_STATUS.json')
    shutil.copyfile(HERE/'RESOURCE_RETURN_CONFIRMED.json',OUT/'RESOURCE_RETURN_CONFIRMED.json')
    shutil.copyfile(HERE/'analysis/MECHANISM_VALIDATION.json',OUT/'MECHANISM_VALIDATION.json')
    shutil.copyfile(HERE/'analysis/POLICY_RUNTIME_DIAGNOSTICS.json',OUT/'POLICY_RUNTIME_DIAGNOSTICS.json')
    shutil.copyfile(HERE.parent/'full-v4-upgrade/FULL_V4.patch',OUT/'FULL_V4.patch')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,2,figsize=(9.2,3.1))
    for ax,key,title in [(axs[0],'output_tokens_per_makespan_s','Output throughput (tok/s, higher is better)'),
                         (axs[1],'makespan_s','Complete workload (s, lower is better)')]:
        values=[m[a][key] for a in ARMS];bars=ax.bar([LABEL[a] for a in ARMS],values,color=COLOR,width=.65)
        ax.set_title(title,fontsize=10);ax.set_ylim(0,max(values)*1.18)
        ax.bar_label(bars,fmt='%.2f',padding=4,fontsize=9);ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True)
    fig.tight_layout();fig.savefig(FIG/'throughput.png',dpi=190);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9.2,3.1))
    for ax,key,title in [(axs[0],'ttft','TTFT P95 (s)'),(axs[1],'jct','Request JCT P95 (s)')]:
        values=[m[a][key]['p95_s'] for a in ARMS];bars=ax.bar([LABEL[a] for a in ARMS],values,color=COLOR,width=.65)
        ax.set_title(title+' - lower is better',fontsize=10);ax.set_ylim(0,max(values)*1.2)
        ax.bar_label(bars,fmt='%.2f',padding=4,fontsize=9);ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True)
    fig.tight_layout();fig.savefig(FIG/'latency.png',dpi=190);plt.close(fig)
    pdf=OUT/'OmniKVS-H20-Full-v4正式复测报告-20261205.pdf'
    c=Canvas(str(pdf),pagesize=A4);c.setTitle('OmniKVS H20 Full-v4 正式复测')
    y=page(c,1,'本轮结果：完整系统实际表现如何')
    strong=result['relative_to']['strong-gg'];v3=result['relative_to']['full-v3']
    y=para(c,f"Full-v4 吞吐为 <b>{m['full-v4']['output_tokens_per_makespan_s']:.2f} tok/s</b>，"
      f"相对 Strong-GG {strong['throughput_percent']:+.2f}%，相对上轮 Full-v3 {v3['throughput_percent']:+.2f}%。"
      f"完成整组耗时 {m['full-v4']['makespan_s']:.2f} 秒。",44,y)
    goals=result['scientific_goals'];passed=sum(bool(v) for v in goals.values())
    y=para(c,f"本轮retraction（KV不足造成请求回退）{result['retractions']}次；8 rank ACK核验"
      f"{'通过' if result['ACK_pass'] else '未通过'}，Host日志计数核对异常{len(result['census_problems'])}项。"
      f"约定的8项性能目标通过{passed}/8项；逐项结果见第4页。",44,y)
    rows=[['方法','吞吐 tok/s','总耗时 s','TTFT P95 s','JCT P95 s']]
    for a in ARMS+['full-v3','full-v2']:
        r=m[a];rows.append([LABEL[a],f"{r['output_tokens_per_makespan_s']:.2f}",f"{r['makespan_s']:.2f}",
                           f"{r['ttft']['p95_s']:.2f}",f"{r['jct']['p95_s']:.2f}"])
    y=table(c,rows,y,[115,98,98,98,98]);y=image(c,'throughput.png',y,190)
    y=para(c,"口径：四个主方法均使用224的8张H20。共220请求、120,009输出token。"
      "吞吐=输出token数÷首请求发起至最后请求完成的时长，包含原到达间隔、工具等待及分支依赖。"
      "v2/v3为历史记录；四项合并运行，不作单项因果归因。",44,y,sty=small)
    assert y>42, ('page1',y)
    c.showPage();y=page(c,2,'首字、尾延迟与三组分支汇合')
    y=para(c,"TTFT 是请求发出到收到首个token的时间；JCT 是请求发出到收到完成的时间。"
      "P95 表示95%的请求在该时间内完成对应阶段，不能用吞吐提高直接推断尾延迟改善。",44,y)
    y=image(c,'latency.png',y,190)
    rows=[['方法','TTFT P50 s','TTFT均值 s','JCT P50 s','最大输出间隔 s']]
    for a in ARMS:
        r=m[a];rows.append([LABEL[a],f"{r['ttft']['p50_s']:.2f}",f"{r['ttft']['mean_s']:.2f}",
                           f"{r['jct']['p50_s']:.2f}",f"{r['token_bearing_SSE_chunk_gaps']['max_s']:.2f}"])
    y=table(c,rows,y,[115,98,98,98,98])
    rows=[['分支组总耗时 s','Raw','Naive','Strong-GG','Full-v4']]
    for rid in result['branch_joins']['full-v4']:
        rows.append([rid]+[f"{result['branch_joins'][a][rid]['branch_start_to_join_end_s']:.2f}" for a in ARMS])
    y=table(c,rows,y,[151,89,89,89,89])
    y=para(c,"分支组总耗时从分支启动到汇合请求结束；原依赖、工具等待均保留。另附逐请求表。"
      "最大输出间隔按客户端收到连续带token的SSE数据包计算，并非GPU逐token执行时间。",44,y,sty=small)
    assert y>42, ('page2',y)
    c.showPage();y=page(c,3,'四项改造：哪些机制真正发生了')
    y=para(c,"① Rolling按准入时的批量判断是否能用图；无图估算包含每步75ms固定开销，"
      "只允许额外墙钟≤1.5s、全批放大代价≤2.5s。② 仅等GPU槽的热队头直接排空让路；"
      "其余绕行最多1次/6s，绕行者未缓存输入≤32,768、总输入≤49,152、剩余输出≤512。"
      "③ Full预取改为队列前沿late。④ 日志缓冲、5s心跳、清空时显式收齐退出计数。",44,y,sty=small)
    rows=[['机制','8 rank精确事件数','观测到的独立RID数']]
    names={'rolling_admit':'私有rolling准入','rolling_bind':'私有rolling绑定','rolling_release':'私有rolling释放',
           'cpu_prepare':'CPU恢复准备','abandoned':'恢复作废','head_drain':'队头drain','backfill_admitted':'计入的绕行'}
    for key,label in names.items():
        r=result['mechanism'].get(key,{})
        rows.append([label,r.get('all_rank_exact_total') if r.get('all_rank_exact_total') is not None else '未知',
                     r.get('observed_unique_RID_count','未知')])
    y=table(c,rows,y,[225,141,141])
    mech=read(HERE/'analysis/MECHANISM_VALIDATION.json')
    lives=[r['seconds'] for rank in mech['rolling_by_rank'] for r in rank['lifecycles'] if r['seconds'] is not None]
    promoted=sum(rank['promoted'] for rank in mech['rolling_by_rank'])
    y=para(c,(f"Rolling准入到终态{min(lives):.3f}至{max(lives):.3f}秒，晋升{promoted}条；"
      if lives else "本轮私有rolling准入为0，未测得私有执行收益；")+
      "v3逐请求分页预留和短owner自然释放均保留，但本轮未触发这条GPU路径。",44,y,sty=small)
    diagnostic=read(HERE/'analysis/POLICY_RUNTIME_DIAGNOSTICS.json');sample=diagnostic['representative_graph_cost_rejection']
    y=para(c,f"每rank有16个不同请求因无图代价被拒绝，8rank身份及代价一致。例：剩余输出{sample['remaining_output_tokens']}、"
      f"候选批量{sample['candidate_batch_size']}，估计额外墙钟{sample['wall_extra_s']:.2f}s、全批{sample['batch_extra_s']:.2f}s，超过1.5/2.5s门槛。"
      "每rank另观测34次热/KV队头drain，均为0次绕行；这不等于队头无需等已有GPU工作。",44,y,sty=small)
    rows=[['原始日志体积 MB（10^6字节）','Full-v3','Full-v4']]
    for name in ['host-compression.jsonl','prefetch-timing.jsonl']:
        rows.append([name]+[f"{result['log_file_bytes'][a][name]/1e6:.2f}" for a in ['full-v3','full-v4']])
    y=table(c,rows,y,[285,111,111])
    y=para(c,f"8 rank最终tick计数闭环：{'全部通过' if mech['final_tick_coverage_complete'] else '未全部通过'}；"
      f"独立机制核验：{'通过' if mech['validation_pass'] else '未通过'}。原ACK、状态变化、错误和精确计数均保留。"
      "图门控只约束准入瞬间。绕行成功事件未单记当时未缓存长度，"
      "该项由真实调用点CPU合同证明；日志大小与耗时的相关变化不能独立证明因果。",44,y,sty=small)
    assert y>42, ('page3',y)
    c.showPage();y=page(c,4,'实际配置、数据与结论边界')
    p=config['profile'];env=config['command']['env'];host=config['actual_host_context']
    rows=[['项目','本轮实际配置'],['节点 / 并行','224 / 8×H20 / TP8；其余三基线同节点既有结果'],
      ['模型 / 计算','Qwen3.5-122B-A10B，BF16推理；本实验不是训练'],
      ['后端','SGLang 0.5.21；FA3保留triton外壳；FlashInfer GDN'],
      ['请求 / 输入','冻结220请求 / 到达×0.55；依赖与工具等待不缩放；SHA06426b83'],
      ['生成','temperature=0；ignore_eos；各请求输出长度按冻结输入'],
      ['GPU KV / recurrent / 并发',f"{p['native_slots']} / {p['recurrent_slots']}；配置并发{p['max_running_requests']}，引擎派生上限{config.get('actual_engine_running_request_caps')}"],
      ['Host / SSD',f"Host总cap {p['host_cap_mib_per_rank']} MiB/rank，pool参数{p['host_pool_arg_gb_per_rank']}；SSD {p['ssd_gib']} GiB"],
      ['压缩缓存 / 暂存','GG INT4；Full GG slab 384 MiB；raw scratch 384 MiB、restore 256 MiB'],
      ['rolling / 队头 / 预取',f"输出≤256；私有混批图1/2；无图额外墙钟≤1.5s、全批≤2.5s；热头0绕行，其余≤1次/6s；late"],
      ['缓存 / 编译','KV、Host、SSD状态全新；只沿用候选编译产物，正常键匹配；不扣首次编译时间'],
      ['回传核验',f"完整归档{result['original_archive']['bytes']:,}字节 / {result['original_archive']['files']}项payload；全部本地SHA核验"],
      ['归档 SHA256',result['original_archive']['sha256']],
      ['源码 SHA256',result['source_archive_sha256']]]
    y=table(c,rows,y,[143,364])
    first=['throughput_above_locked_strong','ttft_p95_below_locked_strong','jct_p95_below_locked_strong',
           'ttft_p50_below_5p3','jct_p50_below_15']
    words=['吞吐超过Strong-GG','TTFT P95更低','JCT P95更低','TTFT P50<5.3s','JCT P50<15s']
    target='；'.join(label+('达标' if goals[key] else '未达标') for key,label in zip(first,words))
    branchpass=sum(v for k,v in goals.items() if k.startswith('branch_span_not_worse:'))
    y=para(c,f"目标核对：{target}；3组分支不慢于Strong-GG：{branchpass}/3。",44,y,sty=small)
    y=para(c,"单一冻结场景，不评价语言质量或统计显著性。仅Full-v4新跑一次。CPU合同本地与224各132项通过；"
      "完整命令、机器状态、价格表、数据索引及逐请求时钟附JSON/CSV。旧结果和原档保留，224已恢复原占位并交回。",44,y,sty=small)
    y=para(c,"当前缺口：Full尚未超过Strong-GG，私有rolling没有执行样本。后续应先审阅现有拒绝代价及原生预取重试证据，"
      "再决定下一版；本轮未新增GPU试验。通用fallback没有完整计数，仍记未知。",44,y,sty=small)
    assert y>42, ('page4',y)
    c.save()
    write(OUT/'DOCUMENT_BUILD.json',dict(PDF=str(pdf),pages=4,source_results=str(HERE/'analysis/DELIVERY_RESULT.json'),
          PDF_sha256=sha256(pdf.read_bytes()).hexdigest(),visual_review_pending=True))
    print(pdf)


if __name__=='__main__':main()
