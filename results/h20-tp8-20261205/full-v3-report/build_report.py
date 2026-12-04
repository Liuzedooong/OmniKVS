"""Readable four-page update from the one locally verified Full-v3 run."""
from pathlib import Path
from hashlib import sha256
from xml.sax.saxutils import escape
import json
import os
import shutil

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
OUT = PROJECT / 'outputs/omnikvs-h20-full-v3-review-20261205'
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
ARMS=['raw','naive','strong-gg','full-v3']
LABEL={'raw':'Raw','naive':'Naive','strong-gg':'Strong-GG','full-v3':'Full-v3','full-v2':'Full-v2（历史）'}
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
    c.drawString(44,23,'仅 Full-v3 新跑一轮；Raw / Naive / Strong-GG 复用既有224正式数据')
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
    shutil.copyfile(HERE/'analysis/MECHANISM_VALIDATION.json',OUT/'MECHANISM_VALIDATION.json')
    shutil.copyfile(HERE.parent/'full-v3-upgrade/FULL_V3.patch',OUT/'FULL_V3.patch')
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
    pdf=OUT/'OmniKVS-H20-Full-v3正式复测报告-20261205.pdf'
    c=Canvas(str(pdf),pagesize=A4);c.setTitle('OmniKVS H20 Full-v3 正式复测')
    y=page(c,1,'本轮结果：完整系统实际表现如何')
    strong=result['relative_to']['strong-gg'];v2=result['relative_to']['full-v2']
    y=para(c,f"Full-v3 吞吐为 <b>{m['full-v3']['output_tokens_per_makespan_s']:.2f} tok/s</b>，"
      f"相对 Strong-GG {strong['throughput_percent']:+.2f}%，相对上轮 Full-v2 {v2['throughput_percent']:+.2f}%。"
      f"完成整组耗时 {m['full-v3']['makespan_s']:.2f} 秒。",44,y)
    y=para(c,f"本轮retraction（KV不足造成请求回退）{result['retractions']}次；8 rank ACK核验"
      f"{'通过' if result['ACK_pass'] else '未通过'}，Host日志计数核对异常{len(result['census_problems'])}项。"
      "吞吐和两项P95仍落后Strong-GG，尚未达到性能目标。",44,y)
    rows=[['方法','吞吐 tok/s','总耗时 s','TTFT P95 s','JCT P95 s']]
    for a in ARMS+['full-v2']:
        r=m[a];rows.append([LABEL[a],f"{r['output_tokens_per_makespan_s']:.2f}",f"{r['makespan_s']:.2f}",
                           f"{r['ttft']['p95_s']:.2f}",f"{r['jct']['p95_s']:.2f}"])
    y=table(c,rows,y,[115,98,98,98,98]);y=image(c,'throughput.png',y,190)
    y=para(c,"口径：四个主方法全部在224的8张H20上测量。共220请求、120,009个输出token。"
      "吞吐=输出token数÷从首请求发起到最后请求完成的实测时长，包含原到达间隔、工具等待与分支依赖。"
      "Full-v2为历史对照，不替代本轮Full。",44,y,sty=small)
    c.showPage();y=page(c,2,'首字、尾延迟与三组分支汇合')
    y=para(c,"TTFT 是请求发出到收到首个token的时间；JCT 是请求发出到收到完成的时间。"
      "P95 表示95%的请求在该时间内完成对应阶段，不能用吞吐提高直接推断尾延迟改善。",44,y)
    y=image(c,'latency.png',y,190)
    rows=[['方法','TTFT P50 s','TTFT均值 s','JCT P50 s','最大输出间隔 s']]
    for a in ARMS:
        r=m[a];rows.append([LABEL[a],f"{r['ttft']['p50_s']:.2f}",f"{r['ttft']['mean_s']:.2f}",
                           f"{r['jct']['p50_s']:.2f}",f"{r['token_bearing_SSE_chunk_gaps']['max_s']:.2f}"])
    y=table(c,rows,y,[115,98,98,98,98])
    rows=[['分支组总耗时 s','Raw','Naive','Strong-GG','Full-v3']]
    for rid in result['branch_joins']['full-v3']:
        rows.append([rid]+[f"{result['branch_joins'][a][rid]['branch_start_to_join_end_s']:.2f}" for a in ARMS])
    y=table(c,rows,y,[151,89,89,89,89])
    y=para(c,"分支组总耗时从分支启动到汇合请求结束；原依赖、工具等待均保留。另附逐请求表。"
      "最大输出间隔按客户端收到连续带token的SSE数据包计算，并非GPU逐token执行时间。",44,y,sty=small)
    c.showPage();y=page(c,3,'三处修改是否真实进入运行')
    y=para(c,"① 晋升预留改为逐运行请求按页计算，保留原更大的预留；每请求至少两页。"
      "新准入的短rolling自然完成后释放，不驱逐热缓存来晋升。② 准入收紧为剩余输出≤256且"
      "估计总额外代价≤6秒；物理GG slab仍384 MiB。③ 只合并两类连续同状态调度诊断，保留变化和错误。",44,y)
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
    y=para(c,f"实测rolling生命周期（准入到终态，8 rank见证）{min(lives):.3f}至{max(lives):.3f}秒；晋升记录{promoted}条。"
      "6秒限制的是模型估计的额外代价，不能当作实测生命周期上限。",44,y,sty=small) if lives else para(c,"本轮未取得完整rolling生命周期，不能将6秒配置当实测时间。",44,y,sty=small)
    rows=[['原始日志体积 MB（10^6字节）','Full-v2','Full-v3']]
    for name in ['host-compression.jsonl','prefetch-timing.jsonl','server.log']:
        rows.append([name]+[f"{result['log_file_bytes'][a][name]/1e6:.2f}" for a in ['full-v2','full-v3']])
    y=table(c,rows,y,[285,111,111])
    y=para(c,"8 rank事件数与独立请求数分开；Host日志仍用原ACK规则核验。重复tick附压缩数，"
      "但本轮未保存最终退出汇总，尾段覆盖记未知。日志大小还受调度路径影响，不能把时间差全部归因于瘦身。",44,y,sty=small)
    y=para(c,"三条修改合并运行一次，能检验完整版本在固定负载下的表现；不能隔离每条修改的独立因果收益，"
      "也不据这一轮结果宣称所有负载均最优。页预留新公式有CPU验证；本轮没有晋升，GPU证据对应的是短rolling自然释放策略。",44,y,sty=small)
    c.showPage();y=page(c,4,'实际配置、数据与结论边界')
    p=config['profile'];env=config['command']['env'];host=config['actual_host_context']
    rows=[['项目','本轮实际配置'],['节点 / 并行','224 / 8×H20 / TP8；其余三基线同节点既有结果'],
      ['模型 / 计算','Qwen3.5-122B-A10B，BF16推理；本实验不是训练'],
      ['后端','SGLang 0.5.21；FA3保留triton外壳；FlashInfer GDN'],
      ['请求 / 输入','冻结220请求 / 到达×0.55；依赖与工具等待不缩放；SHA06426b83'],
      ['生成','temperature=0；ignore_eos；各请求输出长度按冻结输入'],
      ['GPU KV / recurrent / 并发',f"{p['native_slots']} / {p['recurrent_slots']}；配置并发{p['max_running_requests']}，引擎派生上限{config.get('actual_engine_running_request_caps')}"],
      ['Host / SSD',f"Host总cap {p['host_cap_mib_per_rank']} MiB/rank，pool参数{p['host_pool_arg_gb_per_rank']}；SSD {p['ssd_gib']} GiB"],
      ['rolling / hold',f"额外代价≤{env.get('OSDI_ROLLING_MAX_EXTRA_S')}秒；剩余输出≤{env.get('OSDI_ROLLING_MAX_OUTPUT_TOKENS')}；hold {env.get('OSDI_HOLD_S')}秒"],
      ['缓存 / 编译','KV、Host、SSD状态全新；只沿用候选编译产物，正常键匹配；不扣首次编译时间'],
      ['回传核验',f"完整归档{result['original_archive']['bytes']:,}字节 / {result['original_archive']['files']}项payload；全部本地SHA核验"],
      ['归档 SHA256',result['original_archive']['sha256']],
      ['源码 SHA256',result['source_archive_sha256']]]
    y=table(c,rows,y,[143,364])
    y=para(c,"确定的结论是这一次固定场景下的完整实测对比。Mock token输入用于性能，不评价语言质量。"
      "单轮数据不提供统计显著性；没有为了目标排名重跑。机器状态、完整命令、环境、价格表、"
      "数据索引和逐请求时钟随报告提供，旧Full-v2失败结果与原档完整保留。",44,y,sty=small)
    c.save()
    write(OUT/'DOCUMENT_BUILD.json',dict(PDF=str(pdf),pages=4,source_results=str(HERE/'analysis/DELIVERY_RESULT.json'),
          PDF_sha256=sha256(pdf.read_bytes()).hexdigest(),visual_review_pending=True))
    print(pdf)


if __name__=='__main__':main()
