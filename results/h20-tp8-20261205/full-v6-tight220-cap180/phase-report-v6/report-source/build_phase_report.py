"""Readable four-page snapshot of the verified Full-v6 measurement.

This is labelled a phase report and cannot substitute for final acceptance or
the two unexecuted CAP180 methods.
"""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from xml.sax.saxutils import escape
from zoneinfo import ZoneInfo

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle

W,H=A4
FONT='/System/Library/Fonts/Supplemental/Arial Unicode.ttf'
pdfmetrics.registerFont(TTFont('CJK',FONT))
pdfmetrics.registerFontFamily('CJK',normal='CJK',bold='CJK',italic='CJK',boldItalic='CJK')
BODY=ParagraphStyle('body',fontName='CJK',fontSize=10,leading=15.4,textColor=colors.HexColor('#213547'))
SMALL=ParagraphStyle('small',parent=BODY,fontSize=8.6,leading=12.3)


def read(p):
    return json.loads(Path(p).read_text())


def paragraph(c,text,y,style=BODY):
    p=Paragraph(text,style);_,height=p.wrap(507,2000);p.drawOn(c,44,y-height)
    return y-height-9


def table(c,rows,y,widths):
    obj=Table([[Paragraph(escape(str(x)),SMALL) for x in row] for row in rows],colWidths=widths)
    obj.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e6edf3')),
        ('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),5),
        ('BOTTOMPADDING',(0,0),(-1,-1),5),
        ('LINEBELOW',(0,0),(-1,-1),.35,colors.HexColor('#d8e1e7'))]))
    _,height=obj.wrap(507,2000);obj.drawOn(c,44,y-height);return y-height-11


def page(c,n,title):
    c.setFillColor(colors.HexColor('#183c55'));c.rect(0,H-8,W,8,stroke=0,fill=1)
    c.setFont('CJK',8.5);c.setFillColor(colors.HexColor('#69808f'))
    c.drawString(44,H-33,'OmniKVS | Node 224 · H20 TP8 | tight220 · CAP180 | 阶段报告')
    c.setFont('CJK',18);c.setFillColor(colors.HexColor('#183c55'));c.drawString(44,H-66,title)
    c.setFont('CJK',8);c.setFillColor(colors.HexColor('#69808f'))
    c.drawString(44,23,'测量：2026-12-05；本地核验与汇总：2026-12-06；尚非四组最终验收')
    c.drawRightString(W-44,23,f'{n} / 4');return H-91


def picture(c,path,y,height):
    c.drawImage(str(path),44,y-height,width=507,height=height,preserveAspectRatio=True,anchor='c',mask='auto')
    return y-height-9


def finish(c,y):
    assert y>=48, f'Page overflow: {y}'
    c.showPage()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,required=True);a=parser.parse_args()
    out=a.input;delivery=read(out/'DELIVERY_RESULT.json');records=delivery['method_results']
    assert delivery['report_role']=='phase' and not delivery['all_four_present']
    s,f=records['strong-gg'],records['full-v6'];sm,fm=s['metrics'],f['metrics']
    configurations=read(out/'actual_configurations_full.json');fullcfg=configurations['full-v6']
    mechanism=read(out/'MECHANISM_VALIDATION.json')['full-v6']
    origin=Path(__file__).resolve().parent.parent/'full-v6-tight220-cap180'
    v6=read(origin/'arms/full-v6/analysis/full-v6-mechanisms.json')
    timing=v6['full_v6_timing']['summary']['0'];gate=f['gate'];relative=delivery['Full_relative_to_Strong']
    figure=out/'figures';pdf=out/'OmniKVS-H20-tight220-CAP180-Full-v6-阶段报告.pdf'
    c=Canvas(str(pdf),pagesize=A4);c.setTitle('OmniKVS H20 Full-v6 同预算阶段报告')
    y=page(c,1,'Full-v6：吞吐提高，仍未达到目标')
    y=paragraph(c,f"Full-v6完成220个请求、120,009个输出token，用时{fm['makespan_s']:.2f}秒，吞吐"
        f"<b>{fm['output_tokens_per_makespan_s']:.2f} tok/s</b>。相对同预算Strong-GG的"
        f"{sm['output_tokens_per_makespan_s']:.2f} tok/s，提高<b>{relative['throughput_percent']:.2f}%</b>，"
        '低于本轮至少15%的继续目标。',y)
    y=picture(c,figure/'01_throughput_and_latency.png',y,206)
    rows=[['指标','Strong-GG','Full-v6','相对Strong-GG变化']]
    for key,title in [('ttft','首字等待'),('jct','请求完成')]:
        for q,qlabel in [('p50_s','P50'),('p95_s','P95')]:
            change=100*(fm[key][q]/sm[key][q]-1)
            rows.append([title+' '+qlabel,f'{sm[key][q]:.2f}秒',f'{fm[key][q]:.2f}秒',f'{change:+.2f}%'])
    y=table(c,rows,y,[165,105,105,132])
    y=paragraph(c,'延迟越低越好。四项分位数只有请求完成P95改善；首字P50/P95和请求完成P50均变慢。'
        f"同时出现<b>{f['retractions']}次请求回退</b>；清理SSD数据{f['SSD_deleted_bytes']/1e9:.2f} GB，"
        '仍超过2 GiB目标。因此按原条件停步，没有启动本预算的Naive、Raw。',y)
    y=paragraph(c,'数据完整性与结果达标分开判断：原始数据已完整保存在本机，560个文件逐一验哈希，'
        '原始SSE、输入/依赖时钟、8 rank退出、ACK、最终census、债务与窗口身份均完成核验；上述回退和性能条件仍未通过。',y)
    y=paragraph(c,'当前比较仅含两组同输入、同物理预算的实测。旧CAP76 Naive、旧CAP56 Raw及旧0.55x结果均未混入。'
        '完整参数、原数据索引和逐请求表随报告保存。',y,SMALL)
    finish(c,y)

    y=page(c,2,'缓存利用改善，分支完成更早')
    st=sum(s['cache_tokens'].values());ft=sum(f['cache_tokens'].values())
    y=paragraph(c,f'Full-v6采用的缓存token累计由{st/1e6:.3f}百万增加到{ft/1e6:.3f}百万。'
        '它成功从SSD取回了更多历史，但缓存命中增加没有等比例变成吞吐收益。',y)
    y=picture(c,figure/'02_cache_and_cleaner.png',y,180)
    y=paragraph(c,f"Full-v6的SSD实测峰值为{f['SSD_peak_bytes']/1024**3:.3f} GiB，低于180 GiB预算；"
        f"仍触发一次清理，删除{f['SSD_deleted_bytes']/1e9:.2f} GB。相对Strong-GG减删"
        f"{relative['SSD_deletion_reduction_percent']:.2f}%，未达到本轮至少90%且不超过2 GiB的目标。",y)
    y=picture(c,figure/'03_branch_groups.png',y,177)
    y=paragraph(c,'三组分支从分叉启动到汇合结束的时间都缩短了。这与总体延迟分位数的变化并不矛盾：'
        '分支组只覆盖指定的依赖链，P50/P95统计的是全部220个请求。',y)
    y=paragraph(c,'口径：缓存token按每次请求累计，同一历史被多次访问会多次计数；不是去重后的唯一历史量。'
        '清理字节是删除文件的逻辑大小，不是累计SSD实际写入量。分支完成时间包含原依赖和工具等待。',y,SMALL)
    finish(c,y)

    y=page(c,3,'一次回退：KV槽满，不是GPU显存耗尽')
    y=paragraph(c,'唯一回退发生在请求session-19-r29。原始日志在8个rank重复记录同一次事件，不能计成8次。'
        '直接触发是原生KV槽不足；附近采样显示物理HBM仍有约55.98 GB空闲。固定KV池已满，不等于整张GPU没有显存。',y)
    y=table(c,[['时序或事实','原始证据'],
        ['20:07:47 CST','6个请求运行，393,216个KV槽已用满；free_native=0。'],
        ['回退之后','目标请求排回第42位；new_token_ratio由0.0980升至0.6256。'],
        ['目标输出128→129','两次相邻输出间隔198.954秒；最终198个输出token，1次回退。'],
        ['约198.8秒之后','目标才发生58,880-token前缀恢复；这次恢复不能倒推为之前回退的原因。']],y,[142,365])
    y=paragraph(c,'目标原先是58,880-token冷输入、分块原生prefill，回退前未见该请求的rolling、promote或native restore。'
        '负载设置ignore_eos=True，输出长度确定；实际调度器仍把运行请求的剩余输出乘衰减后的new_token_ratio。'
        '相邻SSE可重构出六请求还有1,664个确定输出，乘0.098仅为163.072。该推算不是同tick内部allocator采样。',y)
    y=paragraph(c,'最小修复方向是Full原生准入和续chunk对确定输出、256-token页余量的计账。后续版本另行记录修复与验证，本轮不证明修复收益；'
        '199秒是一个请求的停顿，与其它请求工作重叠，不能直接从794秒整组耗时中扣除。精确evictable量和整轮独立损失仍未知。',y)
    y=table(c,[['Full-v6实际机制','本轮观察'],
        ['临近队头才预取','late窗口限定位置0/1；深队跳过147次/每rank。'],
        ['空操作重新尝试',f"每rank {timing['observed_policy_issues']}次策略issue、{timing['observed_noop_outcomes']}次noop、{timing['observed_epoch_rearms']}次epoch rearm；8rank身份一致。"],
        ['私有rolling与ReadyHold','rolling admit/bind精确计数均为0；ReadyHold保持off。不能宣称本轮已证明其加速。']],y,[142,365])
    y=paragraph(c,'上述计数是每rank策略事件，不能乘8当独立请求或SSD物理读次数。边界Mamba裁剪、Host预留、原ACK与最终计数继续保留；'
        '规划器probe也不能冒充实际检查点写入或节省字节。',y,SMALL)
    finish(c,y)

    y=page(c,4,'实际配置、原始证据与当前下一步')
    host=fullcfg['actual_host_context'];profile=f['profile'];env=fullcfg['command']['env']
    revision=host['model']['revision']
    rows=[['配置项','实际值'],
        ['节点与GPU',f"Node 224；8×NVIDIA H20；每卡{host['devices'][0]['total_mib']:,} MiB；GPU间NV18拓扑。"],
        ['模型与运行','Qwen3.5-122B-A10B；BF16推理；TP8 / EP1 / DP1 / PP1；SGLang 0.5.21隔离环境。'],
        ['计算后端','Dense保留triton外壳并启用FA3；GDN prefill/decode使用FlashInfer。'],
        ['GPU KV与Mamba',f"{profile['native_slots']:,} KV槽/rank；{profile['recurrent_slots']} Mamba槽/rank；页大小256 token。"],
        ['Host预算',f"上限{profile['host_cap_mib_per_rank']:,} MiB/rank；hicache-size实参{profile['host_pool_arg_gb_per_rank']}。不是进程总RSS，也不能将实参直接当GiB。"],
        ['SSD预算','共享CAP 180 GiB / HIGH 140 GiB / LOW 96 GiB；各方法独立缓存目录。'],
        ['输入与依赖','冻结220请求、120,009输出；157条依赖边；到达0.15x，依赖delay缩放并封顶15秒。'],
        ['服务规模',f"context={profile['context']:,}；请求并发实参64，实际引擎上限{'/'.join(map(str,fullcfg['actual_engine_running_request_caps']))}；prefill chunk4096，max prefill16384。"],
        ['采样与CPU','seed42、temperature0、ignore_eos=True；每rank 4 CPU线程；保持原编译缓存冷启动协议，无额外GPU预热。'],
        ['方法差异','Strong-GG：原GG、early；Full-v6：GG、late窗口+TP8一致重武装，ReadyHold off。两个方法均沿用原INT4缓存格式。'],
        ['版本与价格',f"Full-v6/v11源码b5625623…；基线v09不改；模型revision {revision}；Full价格表SHA {host['prices_sha256'][:16]}…。"],
        ['实际配置全文','actual_configurations_full.json；包含完整命令/环境、模型哈希、预算分项、真实机器、图缓存协议、排空与8rank退出。']]
    y=table(c,rows,y,[111,396])
    base='https://github.com/Liuzedooong/OmniKVS/'
    for text,url in [
        ('轻量指标与Gate（99b7a656）',base+'tree/99b7a6560c0e317891a4e70b41cee1cc79d30f66/results/h20-tp8-20261205/full-v6-tight220-cap180/full-v6'),
        ('完整原始日志和分析LFS（5e9e0ced）',base+'tree/5e9e0ced8ff2e512fde20fa2d8b0f4e3e84175e5/results/h20-tp8-20261205/full-v6-tight220-cap180/full-v6'),
        ('单次回退诊断与精确原文索引（92c06c82）',base+'tree/92c06c82acfee3622aa02721dfeeb1fbf1a166e8/results/h20-tp8-20261205/full-v6-tight220-cap180/retraction-diagnostic')]:
        y=paragraph(c,f'<link href="{url}" color="#28658a">{text}</link>',y,SMALL)
    y=paragraph(c,'当前下一步：分析侧Round15已授权Full-v7，修复确定输出长度请求的原生KV预留计账；必要CPU验通并发布后在224正式测一轮。'
        '本阶段不代表修复后收益、四组完成或原目标达标，最终报告须按后续实测补齐。',y,SMALL)
    y=paragraph(c,'结论边界：每方法一轮组合实现，不是单项因果消融或重复显著性检验；固定token重放测系统性能，未测生成质量。'
        '端到端吞吐分母为首个实际请求开始到最后DONE，包含依赖等待；断网延迟影响回传，不计入该远端时间窗。',y,SMALL)
    finish(c,y);c.save()
    manifest=dict(report_role='phase_not_final_acceptance',pages=4,pdf=str(pdf),sha256=sha256(pdf.read_bytes()).hexdigest(),
        generated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        source_sha256=sha256((out/'DELIVERY_RESULT.json').read_bytes()).hexdigest(),
        visual_acceptance='pending all-page rendering and inspection')
    (out/'PDF_GENERATED.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(manifest,ensure_ascii=False))


if __name__=='__main__':
    main()
