"""Create a six-page Chinese draft from the completed, verified Full-v2 receipts."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from xml.sax.saxutils import escape
import csv
import json
import os
import shutil
import time

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[1]
WORK = PROJECT / 'work/omnikvs-h20-20261204'
FORMAL = WORK / 'full-v2-formal'
OLD = PROJECT / 'outputs/omnikvs-h20-final220-20261204'
UPGRADE = WORK / 'full-v2-upgrade'
DIAG = UPGRADE / 'formal-diagnosis'
FIG = OUT / 'figures'
EVIDENCE = OUT / 'evidence'
FONT = '/System/Library/Fonts/Supplemental/Arial Unicode.ttf'
ARMS = ['raw', 'naive', 'strong-gg', 'full-v2', 'full-v1']
LABEL = {'raw':'Raw', 'naive':'Naive', 'strong-gg':'Strong-GG', 'full-v2':'Full-v2*', 'full-v1':'Full-v1†'}
COLORS = {'raw':'#84929d', 'naive':'#269285', 'strong-gg':'#357eb2', 'full-v2':'#cb544b', 'full-v1':'#b6b8bf'}
PDF = OUT / 'OmniKVS-H20-Full-v2复测报告-20261204.pdf'
os.environ.setdefault('MPLCONFIGDIR', str(OUT / 'tmp/matplotlib'))

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
import numpy as np
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def csv_file(name, fields, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def role(arm):
    return {'full-v2':'current_full_v2_complete_observation_health_failed',
            'full-v1':'historical_full_v1_not_current_main_row'}.get(arm, 'locked_current_baseline_reused_c23e9dd')


def prepare_exports():
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    EVIDENCE.mkdir(exist_ok=True)
    result = read(FORMAL / 'analysis/DELIVERY_RESULT.json')
    config_index = read(FORMAL / 'CONFIGURATION_INDEX.json')
    locked = read(FORMAL / 'LOCKED_INPUTS_AND_BASELINES.json')
    measured = read(FORMAL / 'analysis/full-v2-replay.json')
    assert result['payload_files'] == 561 and result['retractions'] == 1
    assert result['ACK_pass'] is True and result['source_census_problems'] == []
    assert result['archive_sha256'] == 'ce0a36118e11d26e4b063b3a79ce429951c63d7907254ba612916bc90d46ec03'
    assert result['wire_sha256'] == '06426b8374ba3b539aacfb866170ee37f9b1277434e6ee1caf1e3246a9fd2076'
    analyses = {arm: read(row['analysis']) for arm, row in locked['baselines'].items()}
    analyses['full-v1'] = read(locked['full_v1_retained']['analysis'])
    analyses['full-v2'] = measured
    for arm, row in locked['baselines'].items():
        assert digest(row['analysis']) == row['analysis_sha256']
    summary = []
    per_request = []
    branches = []
    cache = []
    for arm in ARMS:
        data, m = analyses[arm], result['metrics'][arm]
        out = read(Path(data['run']) / 'outputs.json')
        assert len(out) == 220 and sum(len(v['tokens']) for v in out.values()) == 120009
        r = dict(method=arm, role=role(arm), requests=220, output_tokens=120009,
            makespan_s=m['makespan_s'], throughput_tokens_per_s=m['output_tokens_per_makespan_s'],
            ttft_p50_s=m['ttft']['p50_s'], ttft_p95_s=m['ttft']['p95_s'],
            jct_p50_s=m['jct']['p50_s'], jct_p95_s=m['jct']['p95_s'],
            max_client_output_chunk_gap_s=m['token_bearing_SSE_chunk_gaps']['max_s'],
            retractions=sum(v['meta']['num_retractions'] for v in out.values()))
        summary.append(r)
        for rid, timing in data['timings']['per_request'].items():
            output = out[rid]
            cache_detail = output['cache_tokens']
            absent_tier_value = 0 if cache_detail.get('total') == 0 else None
            per_request.append(dict(method=arm, role=role(arm), request_id=rid,
                ttft_s=timing['ttft_s'], jct_s=timing['jct_s'],
                start_mono_ns=output['start_mono_ns'], first_mono_ns=output['first_mono_ns'],
                ended_mono_ns=output['ended_mono_ns'], output_tokens=len(output['tokens']),
                queue_time_s=output['meta'].get('queue_time'), retractions=output['meta']['num_retractions'],
                device_tokens=cache_detail.get('device', absent_tier_value), host_tokens=cache_detail.get('host', absent_tier_value),
                storage_tokens=cache_detail.get('storage', absent_tier_value),
                max_client_output_chunk_gap_s=(timing['chunk_gaps'] or {}).get('max_s'),
                SSE_sha256=output['sse_sha256']))
        for rid, item in result['branch_joins'][arm].items():
            branches.append(dict(method=arm, role=role(arm), join_request_id=rid,
                last_dependency_ready_to_first_s=item['last_dependency_ready_to_first_s'],
                branch_start_to_join_end_s=item['branch_start_to_join_end_s'],
                join_ttft_s=item['ttft_s'], join_jct_s=item['jct_s'],
                dependencies=json.dumps(item['dependencies'], ensure_ascii=False)))
        c = result['cache_by_arm'][arm]
        cache.append(dict(method=arm, role=role(arm), **c['cache_tokens'],
                          SSD_fraction_of_adopted_tokens=c['ssd_fraction_of_adopted_cache_tokens'],
                          SSD_peak_bytes=c['ssd_peak_bytes'], retractions=c['retractions']))
    assert len(per_request) == 1100 and len(branches) == 15
    csv_file('summary_metrics.csv', list(summary[0]), summary)
    csv_file('per_request_metrics.csv', list(per_request[0]), per_request)
    csv_file('branch_join_metrics.csv', list(branches[0]), branches)
    csv_file('cache_metrics.csv', list(cache[0]), cache)
    mechanism = [dict(mechanism=name, exact_all_rank_events=row.get('all_rank_exact_total'),
        exact_coverage=row.get('exact_coverage_complete'), unique_observed_RIDs=row.get('observed_unique_RID_count'),
        events=';'.join(row.get('events', []))) for name, row in result['mechanism'].items()]
    csv_file('mechanism_census.csv', list(mechanism[0]), mechanism)
    csv_file('log_file_sizes.csv', ['method','file','bytes'], [dict(method=arm,file=name,bytes=size)
        for arm, files in result['log_file_bytes'].items() for name, size in files.items()])
    write(OUT / 'measured_results.json', result)
    write(OUT / 'configuration_index.json', config_index)
    write(OUT / 'CPU_prepare_observations.json', result['CPU_preparations'])

    configs = read(OLD / 'actual_configurations_full.json')
    configs['arms']['full-v1'] = configs['arms'].pop('full')
    for arm, value in configs['arms'].items():
        value['comparison_role'] = role(arm)
    configs['arms']['full-v2'] = dict(node='224', comparison_role=role('full-v2'),
        health_pass=False, retractions=1, profile=config_index['actual_profile'],
        actual_command=config_index['actual_command'], actual_host_context=config_index['actual_host_context'],
        actual_formal_job=read(config_index['entries']['job']['path']),
        actual_node_plan=read(config_index['entries']['plan']['path']),
        external_harness_use=read(Path(result['lane'])/'EXTERNAL_HARNESS_USE.json'),
        source_release='v07 Full-v2', source_archive_sha256=result['source_archive_sha256'],
        actual_mounts=read(config_index['entries']['actual_source_mounts']['path']),
        actual_rank_ready=read(config_index['entries']['actual_rank_ready']['path']),
        physical_drain=read(config_index['entries']['physical_drain']['path']),
        rank_exit=read(config_index['entries']['rank_exit']['path']),
        compiler_import=read(config_index['entries']['triton_import']['path']),
        compiler_census=measured['triton_census'], archive_sha256=result['archive_sha256'])
    configs['experiment_scope'] = dict(task='BF16 inference and hierarchical cache comparison',
        training_performed=False, training_parameters=None, training_parameters_reason='No training was run in this experiment.',
        model_compute_dtype='bfloat16', cache_codec='Full and Strong-GG use GG INT4 cache; actual per-arm env is authoritative',
        generation=dict(temperature=0,ignore_eos=True,max_new_tokens='per frozen request; all 220 preserved'),
        token_quality_validation_performed=False, FP4_training_experiment=False)
    configs['comparison_roles'] = {arm:role(arm) for arm in ARMS}
    configs['baseline_reuse_commit'] = locked['baseline_commit']
    configs['actual_source_scope_proof'] = read(UPGRADE / 'EFFECTIVE_SCOPE.json')
    write(OUT / 'actual_configurations_full.json', configs)
    proof = dict(baseline_commit=locked['baseline_commit'], baseline_rows_reused=True,
        historical_Naive_source='v03, with baseline byte identity preserved through later source wrappers',
        source_v06_parent=read(UPGRADE/'BASE_AND_SCOPE.json'),
        source_v07_manifest=read(WORK/'SOURCE_V07_FULL_V2_MANIFEST.json'),
        actual_effective_scope=read(UPGRADE/'EFFECTIVE_SCOPE.json'),
        CPU_contract=read(UPGRADE/'CPU_CONTRACT.json'),
        limitation='CPU effective-source equality does not replace actual runtime measurement; three baseline rows were not rerun.')
    proof['effective_materializations'] = {}
    for arm in ['raw','naive','strong-gg']:
        proof['effective_materializations'][arm] = {}
        for version in ['base','candidate']:
            name=f'{arm}-{version}-effective.json'
            shutil.copyfile(UPGRADE/name,EVIDENCE/name)
            proof['effective_materializations'][arm][version] = dict(
                file='evidence/'+name,source=str(UPGRADE/name),sha256=digest(EVIDENCE/name))
    shutil.copyfile(UPGRADE/'check_effective_scope.py',EVIDENCE/'check_effective_scope.py')
    write(OUT / 'source_scope_proof.json', proof)
    for name in ['SHORT_VERIFIED.json','SHORT_ACK_AUDIT.json','SHORT_CENSUS.json','CPU_CONTRACT.json',
                 'EFFECTIVE_SCOPE.json','PATCH_READY.json','OBSERVABILITY_CONTRACT.json']:
        shutil.copyfile(UPGRADE / name, EVIDENCE / name)
    for name in ['DIAGNOSTIC_COMPLETE.json','TERMINAL_CONSERVATION.json','RID39_RETRACTION_CAUSAL_EVIDENCE.json',
                 'DEBT_AND_NAMED_FALLBACK_SCOPE.json','PROMOTION_SOURCE_COMPARISON.json','问题记录_中文.txt']:
        if (DIAG / name).exists():shutil.copyfile(DIAG / name,EVIDENCE / name)
    for name in ['LOCAL_QC.json','logical-four-component-ACK.json']:
        shutil.copyfile(FORMAL/'analysis'/name,EVIDENCE/name)

    index = read(WORK / 'local_data_index_current.json')
    assert len(index['archives']) == 18
    index['schema'] = 'omnikvs_h20_full_v2_review_local_index_v1'
    index['epoch'] = time.time()
    main_hashes = {row['archive_sha256']:arm for arm,row in locked['baselines'].items()}
    v1hash = locked['full_v1_retained']['archive_sha256']
    for entry in index['archives']:
        entry['comparison_role'] = role(main_hashes[entry['archive_sha256']]) if entry['archive_sha256'] in main_hashes else (
            role('full-v1') if entry['archive_sha256'] == v1hash else 'supporting_or_excluded_prior_record_not_main_row')
    for receipt, tag, status in [(Path(result['receipt']), role('full-v2'), 'health_failed_one_retraction'),
            (Path(read(UPGRADE/'SHORT_VERIFIED.json')['archive']), 'combined_short_not_comparison_row', 'short_verified')]:
        verified, manifest = read(receipt/'verified.json'), read(receipt/'manifest.json')
        assert verified['payload_verified']
        index['archives'].append(dict(snapshot=receipt.name,node='224',comparison_role=tag,experimental_status=status,
            archive_sha256=verified['sha256'],archive_bytes=verified['bytes'],remote_archive=verified['path'],
            local_receipts=str(receipt),local_archive=str(WORK/'downloads'/Path(verified['path']).name),
            payload_files=verified['files'],payload_total_bytes=sum(r['bytes'] for r in manifest['files']),
            payload_manifest_sha256=digest(receipt/'manifest.json'),immutable_payload_manifest=manifest['files'],
            payloads_verified=True))
    assert len({x['snapshot'] for x in index['archives']}) == 20
    index['current_main_table'] = {'raw':role('raw'),'naive':role('naive'),'strong-gg':role('strong-gg'),'full-v2':role('full-v2')}
    index['history_only'] = ['full-v1']
    index['note'] = 'Verified data is not a passed experiment. Full-v2 is a complete failed-health observation, not a qualified winning row; Full-v1 is historical.'
    index['source_and_input'] = dict(source_manifest=str(WORK/'SOURCE_V07_FULL_V2_MANIFEST.json'),
        source_archive=str(WORK/'source-h20-v07-full-v2.tar.gz'),source_sha256=result['source_archive_sha256'],
        frozen_input=locked['wire'],frozen_input_sha256=locked['wire_sha256'],baseline_commit=locked['baseline_commit'])
    index['diagnostic_receipts'] = [dict(path=str(q),bytes=q.stat().st_size,sha256=digest(q)) for q in sorted(DIAG.glob('*')) if q.is_file()]
    write(OUT/'local_data_index.json',index)
    return result, analyses, configs, index


def figures(result):
    font_manager.fontManager.addfont(FONT)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=FONT).get_name(),
        'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,
        'grid.alpha':.16,'axes.axisbelow':True,'savefig.bbox':'tight','axes.unicode_minus':False})
    def save(fig,name):
        fig.savefig(FIG/(name+'.png'),dpi=210,facecolor='white')
        fig.savefig(FIG/(name+'.pdf'),facecolor='white')
        plt.close(fig)
    labels = [LABEL[a] for a in ARMS]
    x = np.arange(5)
    fig,axes=plt.subplots(1,2,figsize=(10,3.55))
    vals=[result['metrics'][a]['output_tokens_per_makespan_s'] for a in ARMS]
    axes[0].bar(x,vals,color=[COLORS[a] for a in ARMS],width=.65)
    axes[0].set_xticks(x,labels,rotation=18);axes[0].set_ylabel('token/s');axes[0].set_title('整窗输出吞吐（越高越好）',pad=12)
    axes[0].set_ylim(0,max(vals)*1.22)
    for xx,v in zip(x,vals):axes[0].text(xx,v+3,f'{v:.1f}',ha='center',fontsize=10)
    for shift,key,label,color in [(-.18,'ttft','TTFT P95','#327eae'),(.18,'jct','JCT P95','#cf6154')]:
        vals=[result['metrics'][a][key]['p95_s'] for a in ARMS]
        axes[1].bar(x+shift,vals,width=.34,label=label,color=color)
    axes[1].set_xticks(x,labels,rotation=18);axes[1].set_ylabel('秒');axes[1].set_title('首字与完成尾延迟（越低越好）',pad=12)
    axes[1].legend(frameon=False,loc='upper left',ncol=2,fontsize=9)
    axes[1].set_ylim(0,210)
    fig.subplots_adjust(left=.07,right=.99,bottom=.22,top=.85,wspace=.28)
    save(fig,'01-throughput-tail-latency')
    joins=sorted(result['branch_joins']['full-v2'])
    fig,ax=plt.subplots(figsize=(10,4.1));x=np.arange(3)
    for i,arm in enumerate(ARMS):
        v=[result['branch_joins'][arm][rid]['branch_start_to_join_end_s'] for rid in joins]
        bars=ax.bar(x+(i-2)*.16,v,.15,color=COLORS[arm],label=LABEL[arm])
        for bar,value in zip(bars,v):ax.text(bar.get_x()+bar.get_width()/2,value+10,f'{value:.0f}',ha='center',fontsize=9)
    ax.set_xticks(x,['分支0 / session-0-r12','分支1 / session-1-r9','分支2 / session-2-r8'])
    ax.set_ylabel('分支启动到汇合完成（秒）');ax.set_ylim(0,max(bar.get_height() for bar in ax.patches)*1.18)
    fig.legend(loc='upper center',ncol=5,frameon=False,bbox_to_anchor=(.53,.99),fontsize=10)
    fig.subplots_adjust(top=.80,bottom=.17,left=.08,right=.99)
    save(fig,'02-three-branch-joins')
    fig,ax=plt.subplots(figsize=(10,2.9));bottom=np.zeros(2)
    for key,label,color in [('host-compression.jsonl','Host trace','#357eb2'),('residency.jsonl','residency','#39a48f'),('prefetch-timing.jsonl','prefetch timing','#dc9a50')]:
        vals=np.array([result['log_file_bytes'][a][key]/2**20 for a in ['full-v1','full-v2']])
        ax.barh([1,0],vals,left=bottom,color=color,label=label,height=.48)
        bottom+=vals
    ax.set_yticks([1,0],['Full-v1 历史','Full-v2 健康失败']);ax.set_xlabel('三个原始 trace 文件（MiB）')
    ax.set_xlim(0,max(bottom)*1.12)
    for yy,v in zip([1,0],bottom):ax.text(v+10,yy,f'{v:.1f}',va='center',fontsize=11)
    fig.legend(loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.57,1.01),fontsize=11)
    fig.subplots_adjust(top=.75,bottom=.24,left=.17,right=.98)
    save(fig,'03-log-composition')
    fig,ax=plt.subplots(figsize=(10,2.45));v=[result['metrics'][a]['token_bearing_SSE_chunk_gaps']['max_s'] for a in ARMS]
    ax.bar(np.arange(5),v,color=[COLORS[a] for a in ARMS],width=.6)
    ax.set_xticks(np.arange(5),labels);ax.set_ylabel('秒');ax.set_ylim(0,max(v)*1.3)
    for i,z in enumerate(v):ax.text(i,z+2,f'{z:.2f}',ha='center',fontsize=11)
    ax.set_title('最大客户端输出包间隔（不是全机停顿）',fontsize=13,pad=12)
    fig.subplots_adjust(left=.07,right=.99,top=.78,bottom=.22)
    save(fig,'04-max-output-packet-gap')


def create_pdf(result, analyses, configs, index):
    pdfmetrics.registerFont(TTFont('CN',FONT))
    styles={name:ParagraphStyle(name,fontName='CN',fontSize=size,leading=leading,
        textColor=colors.HexColor(color),wordWrap='CJK') for name,size,leading,color in [
        ('body',10.3,16,'#24384a'),('small',8.8,13,'#536573'),('tiny',7.3,10.7,'#536573'),
        ('cell',9.0,13,'#263d4a'),('cellsmall',8.2,11.8,'#263d4a'),('red',11.5,17,'#ae413c')]}
    c=Canvas(str(PDF),pagesize=A4,pageCompression=1)
    c.setTitle('OmniKVS H20 Full-v2 复测报告 - 健康失败的完整观测')
    c.setAuthor('OmniKVS execution review');c.setSubject('BF16 inference; INT4 cache; one completed Full-v2 run; no GPU rerun')
    W,H=A4;L=42;R=W-42;CW=R-L;layout=[];page_no=0
    def p(text,y,style='body',x=L,w=CW,gap=8):
        block=Paragraph(text,styles[style]);_,h=block.wrap(w,1000)
        assert y-h>=52,(page_no,text[:30],y,h)
        block.drawOn(c,x,y-h);layout.append(dict(page=page_no,kind='paragraph',top=y,bottom=y-h,x=x,width=w,text=text))
        return y-h-gap
    def page(title,subtitle=''):
        nonlocal page_no
        if page_no:c.showPage()
        page_no+=1
        c.setFillColor(colors.HexColor('#1e4a60'));c.setFont('CN',21);c.drawString(L,H-54,title)
        c.setFont('CN',8.5);c.setFillColor(colors.HexColor('#617681'));c.drawString(L,H-74,subtitle)
        c.setStrokeColor(colors.HexColor('#dce5e9'));c.line(L,H-86,R,H-86)
        c.setFont('CN',8.2);c.drawString(L,31,'OmniKVS · 224 / TP8 · 2026-12-04 · 复测报告')
        c.drawRightString(R,31,f'{page_no} / 6')
    def table(rows,widths,y,small=False,highlight=None):
        st=styles['cellsmall' if small else 'cell']
        data=[[Paragraph(escape(str(v)),st) for v in row] for row in rows]
        t=Table(data,colWidths=widths,hAlign='LEFT')
        rules=[('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e7f0f4')),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f6f8fa')]),
            ('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),6),
            ('BOTTOMPADDING',(0,0),(-1,-1),6),('LINEBELOW',(0,0),(-1,0),.5,colors.HexColor('#b2c6cf'))]
        if highlight is not None:rules.append(('BACKGROUND',(0,highlight),(-1,highlight),colors.HexColor('#fff0ed')))
        t.setStyle(TableStyle(rules));_,h=t.wrap(CW,1000);assert y-h>=52,(page_no,'table',h,y)
        t.drawOn(c,L,y-h);layout.append(dict(page=page_no,kind='table',top=y,bottom=y-h,width=sum(widths)))
        return y-h-12
    def pic(name,y,h):
        from PIL import Image
        path=FIG/(name+'.png');im=Image.open(path);w=min(CW,h*im.width/im.height);hh=w*im.height/im.width
        assert y-hh>=52
        c.drawImage(str(path),L+(CW-w)/2,y-hh,w,hh,mask='auto')
        layout.append(dict(page=page_no,kind='image',top=y,bottom=y-hh,width=w))
        return y-hh-8

    page('Full-v2 未达到本轮目标','同冻结220请求 / BF16推理与INT4缓存 / 新Full-v2 + 锁定的三条基线')
    y=p('唯一正式轮完整结束，但出现<b>1次 retraction（撤回后重新排队）</b>，健康检查未通过。220/220请求和120009个输出token全部保留，未扣除故障等待。',H-105,'red')
    rows=[['方法 / 角色','吞吐\ntoken/s','首字P50\n秒','首字P95\n秒','完成P50\n秒','完成P95\n秒','retract']]
    for arm in ARMS:
        m=result['metrics'][arm];rows.append([LABEL[arm],f"{m['output_tokens_per_makespan_s']:.2f}",f"{m['ttft']['p50_s']:.2f}",f"{m['ttft']['p95_s']:.2f}",f"{m['jct']['p50_s']:.2f}",f"{m['jct']['p95_s']:.2f}",1 if arm=='full-v2' else 0])
    y=table(rows,[99,67,67,67,67,78,CW-445],y,small=True,highlight=4)
    y=p('* Full-v2：本轮健康检查未通过，不能据此宣布Full胜出。† Full-v1：历史参照，不替换本轮Full-v2。Raw、Naive、Strong-GG均逐字复用c23e9dd。',y,'small')
    y=pic('01-throughput-tail-latency',y,215)
    y=p('Full-v2相对Strong-GG：吞吐低13.78%，TTFT P95高137.99%，JCT P95高120.57%；相对Full-v1吞吐低10.87%。首字中位数5.61s和完成中位数17.97s也未达到5.3s / 15s目标。',y)
    p('吞吐 = 120009输出 / 955.477922s整窗；整窗从首条实际提交到最后DONE，包含依赖与工具等待。TTFT为客户端首输出等待，JCT为请求提交到DONE；P50/P95按同一线性分位定义。单轮实测没有统计显著性或生成质量结论。',y,'small')

    page('比较条件与实际执行参数','全部正式测量在同一224节点；短窗和正式KV / Host / SSD状态独立')
    rows=[['项目','实际值 / 范围'],
        ['模型与计算','Qwen3.5-122B-A10B；bfloat16；TP8，DP/EP/PP均1；12层全注意力 + 36层GDN'],
        ['推理后端','隔离SGLang 0.5.21；全注意力由FA3接管，GDN prefill/decode为FlashInfer。CLI保留triton外壳，实际挂载与helper哈希另存'],
        ['冻结输入','220请求；70个闭合源窗口、3个分支汇合、24个长回访；14226624输入位置；到达缩放0.55，依赖/工具等待不缩放'],
        ['生成参数','seed42；temperature0；ignore_eos=true；每RID max_new_tokens按冻结输入；合计120009输出'],
        ['GPU / 并发预算','native KV393216 token；recurrent197；context262144；max running64；prefill chunk4096；page256；mem fraction0.80'],
        ['Host / SSD预算','Host总cap10240MiB/rank；hicache-size8；SSD96GiB。Full/Strong raw暂存384MiB、恢复256MiB，未填回扩大留存池'],
        ['Full-v2滚动策略','GG物理驻留cap：floor(384MiB×70%/(2×409600B))×256=88064 token（K/V两份）；在线剩余输出≤384且估计额外时间≤10s'],
        ['Full-v2等待策略','HOLD/MAX_HOLD12s；队头18s或3次实际录取绕行后drain；保留备份、CRC、持久化和TP投票'],
        ['硬件','8×H20（每卡97871MiB，SM9.0）；双路Xeon Platinum8469C，192逻辑CPU；Host1.2TiB；本地三NVMe / LVM / ext4'],
        ['软件 / 线程','Torch2.13.0，CUDA13.0，Triton3.7.1，NCCL2.29.7，driver550.127.08；每rank codec4线程，CPU160-191按rank分区']]
    y=table(rows,[96,CW-96],H-104,small=True)
    y=p('本项范围是<b>BF16推理 + INT4缓存</b>。Full和Strong-GG采用GG INT4缓存；各方法缓存路径按其实际配置保留。没有训练、反向、优化器或loss测量，也没有FP4训练和模型质量实验。合成token ID保留源长度、前缀及依赖，不是原始自然语言。',y,'small')
    y=p('源码有效范围：v07只改变Full的有效行为。Raw / Naive / Strong-GG的CPU物化对照分别5180 / 5182 / 5150个有效文件哈希、命令、环境、profile全等；三条完整基线直接复用。源包有7处变化，完整proof与所有命令/env/逐rank预算在配套JSON。',y,'small')
    p('编译缓存只复制同臂编译产物，由正常Triton key查找；正式仍为空历史缓存。实际正式窗新增6个PTX/CUBIN文件（3对key），未改写；首次使用成本全部计入，不按估计扣JIT。软件版本沿实际隔离预检收据复用，未追加GPU预检。',y,'small')

    page('三个分支汇合：完整依赖过程','柱高从分支首条启动到汇合请求DONE；保留工具等待和原依赖delay')
    y=pic('02-three-branch-joins',H-101,270)
    rows=[['汇合RID','Full-v2分支跨度 / s','Strong-GG分支跨度 / s','Full-v2依赖ready到首包 / s']]
    for rid,item in sorted(result['branch_joins']['full-v2'].items()):
        rows.append([rid,f"{item['branch_start_to_join_end_s']:.3f}",f"{result['branch_joins']['strong-gg'][rid]['branch_start_to_join_end_s']:.3f}",f"{item['last_dependency_ready_to_first_s']:.3f}"])
    y=table(rows,[131,119,127,CW-377],y,small=True)
    y=p('四方法使用同一RID集合、同一依赖闭包和相同的计划到达。前序请求的完成时间不同，会改变后继实际可提交时刻；图中的整段跨度、依赖ready到首包以及汇合本身JCT分别记录，不能互相替代。',y)
    y=p('Full-v2的三个分支跨度为761.038s、575.235s、282.167s。图内还保留Full-v1历史条，作为同冻结输入的参照；没有把短窗或排除的过载轮加入主表。',y)
    p('逐分支15行在branch_join_metrics.csv；逐请求1100行包含四个本轮方法角色和Full-v1历史，共5×220。所有输出SSE、客户端包时钟、到达、依赖和终态均可追溯，失败RID未删除。',y,'small')

    page('实际机制、票据与日志','精确事件census、独立RID和物理终态分开计量；不把8rank总数当请求数')
    rows=[['证据','本轮Full-v2实际观测'],
        ['rolling准入 / 绑定','18个独立RID；每RID全部8rank，共144准入、144绑定'],
        ['rolling生命周期','每rank 18 = 10释放 + 8提升至native；提升路径实际释放私有lease，逐PID/RID守恒'],
        ['CPU准备','每rank63次、59个RID；4个RID各2次。Full-v1为240次、64个RID；RID重复不等于同ticket无效重做'],
        ['额度 / 取消','8rank合计491 parked - 467 reacquired = 24；对应3RID×8的fresh_source_identity_changed取消，不能认作泄漏'],
        ['队头 / backfill','队头drain实际11个RID×8；backfill实际43个RID×8。短窗未触发队头阈值，正式本轮确实触发'],
        ['原ACK / 帧身份','全部8rank通过；每rank369个closed ticket、62300 frame、2070/2070 final ACK匹配，无原规则替换'],
        ['日志完整性','8rank新鲜终态census与展开Host日志逐事件一致；pending0、write_errors0；8rank预算drain和进程退出均有收据'],
        ['debt / fallback口径','补充审计：具名debt_lost emit=0，终态serial_publication_debt=0；每rank仍有11次capacity_suffix、4次empty，不是从未产生debt。泛用fallback为unknown']]
    y=table(rows,[100,CW-100],H-104,small=True)
    y=pic('03-log-composition',y,172)
    v1,v2=result['log_file_bytes']['full-v1'],result['log_file_bytes']['full-v2']
    y=p(f"Host trace从{v1['host-compression.jsonl']/2**20:.1f}降到{v2['host-compression.jsonl']/2**20:.1f}MiB；prefetch从{v1['prefetch-timing.jsonl']/2**20:.1f}增至{v2['prefetch-timing.jsonl']/2**20:.1f}MiB，residency从{v1['residency.jsonl']/2**20:.1f}增至{v2['residency.jsonl']/2**20:.1f}MiB。紧凑frame日志保存身份/时间并由真实reader展开后执行原ACK；文件变小不能直接解释为CPU工作或故障减少。",y,'small')
    p('具名debt结论来自完整Host writer census及终态账，原QC仍保留unknown字段。紧凑帧未保留所有transport指标，不能宣称全局fallback为零；合法native路线、提升和FlashInfer常规CP提示不计作运行故障。',y,'small')

    page('缓存采用与一次真实回退','缓存采用按请求meta累计token次数；最大包间隔是单请求观测')
    rows=[['方法','GPU采用','Host采用','SSD采用','SSD占比']]
    for arm in ARMS:
        v=result['cache_by_arm'][arm];t=v['cache_tokens']
        rows.append([LABEL[arm],f"{t['device']:,}",f"{t['host']:,}",f"{t['storage']:,}",f"{v['ssd_fraction_of_adopted_cache_tokens']*100:.2f}%"])
    y=table(rows,[103,110,110,110,CW-433],H-103,small=True,highlight=4)
    y=p('采用量包含回访重用，不是唯一token或物理字节。Full-v2 SSD峰值84.91GiB，SSD错误收据为空；这些事实不抵消1次retraction，也不能据采用量更高推定性能更好。',y,'small')
    y=p('<b>session-39-r12：</b>native KV池容量检查失败后撤回并重新排队，不是整卡HBM OOM。客户端第42个输出token后出现零token包，retractions从0变1；第43个token恢复前相隔115.805935s。累计queue从92.077481增到207.500931s（增加115.423450s）。',y,'red')
    y=p('此前1.378729s，另一个请求session-1-r7-2从private提升native，分配32256 token后只余256 token growth reserve。该提升实现与v06字节/AST相同，reserve由在线估计得到，不是所有剩余输出的完整保证。日志支持时间和容量关联，尚不能确定它是唯一根因。',y)
    y=p('同一等待区间有108个该RID等待快照，同时其他请求继续执行；因此115.81s不是GPU全机停止。一次合体修改无法拆分rolling、等待、CPU复用和日志精简各自的因果贡献，也没有反事实证明总退化中有多少来自该提升。',y,'small')
    pic('04-max-output-packet-gap',y,157)

    page('核验边界与可复核交付','数据完整性与运行健康分别记录；历史、开发与失败原档均保留')
    short=read(WORK/'receipts/h20-20261204-full-v2-short-v01--full-v2-short-v01/verified.json')
    source=read(WORK/'SOURCE_V07_FULL_V2_MANIFEST.json')
    refs=[('Full-v2正式 / 561 payload',result['archive_sha256'],str(result['archive_bytes'])+' B'),
          ('合体短窗 / 136 payload',short['sha256'],str(short['bytes'])+' B'),
          ('v07源包',source['archive_sha256'],str(source['archive_bytes'])+' B'),
          ('冻结220输入',result['wire_sha256'],'到达缩放0.55'),
          ('Raw基线',read(FORMAL/'LOCKED_INPUTS_AND_BASELINES.json')['baselines']['raw']['archive_sha256'],'c23e9dd复用'),
          ('Naive基线',read(FORMAL/'LOCKED_INPUTS_AND_BASELINES.json')['baselines']['naive']['archive_sha256'],'c23e9dd复用'),
          ('Strong-GG基线',read(FORMAL/'LOCKED_INPUTS_AND_BASELINES.json')['baselines']['strong-gg']['archive_sha256'],'c23e9dd复用'),
          ('Full-v1历史',read(FORMAL/'LOCKED_INPUTS_AND_BASELINES.json')['full_v1_retained']['archive_sha256'],'历史，不是本轮主行')]
    rows=[['对象','SHA256（完整值；分两行）','范围']]
    for name,h,status in refs:rows.append([name,h[:32]+'\n'+h[32:],status])
    y=table(rows,[128,263,CW-391],H-103,small=True)
    y=p('正式校验：whole SHA与561个payload全验；220份原SSE、输出token数、包字节offset/单调时钟、到达/依赖全验；8rank新鲜物理排空/预算、rank进程退出、holder恢复全验。原ACK和精确census通过，但1次retraction健康失败，性能目标全部未达到。执行入口沿用purpose=development，本稿独立QC没有冒充原自动formal qualification通过。',y,'small')
    y=p('短窗为10/10、4596输出、零retraction，两reader全部8rank真实准入/绑定/释放。短窗未保存每PID操作系统退出查询，不补造；正式另有退出收据。短窗不是正式比较行；其头18s / 3绕行阈值仅CPU边界验证，正式触发数另列第4页。',y,'small')
    y=p('local_data_index.json聚合原18份 + 新短窗 + 新正式，共20份归档，逐payload原始哈希保留，并明确Full-v1历史与Full-v2健康失败。actual_configurations_full.json保存所有实际命令/env/profile/host和硬件；source_scope_proof.json保存基线有效范围证明。',y,'small')
    p('summary_metrics.csv / per_request_metrics.csv / branch_join_metrics.csv / cache_metrics.csv / mechanism_census.csv / log_file_sizes.csv可直接复算。REVIEW_DRAFT.json记录报告生成与逐页视觉检查；独立文档复核另记。旧PDF、旧数据、三基线和Full-v1均保留；没有新增GPU、改算法或按排序重跑。',y,'small')
    assert page_no==6
    c.save();write(OUT/'layout_boxes.json',layout)


def main():
    result,analyses,configs,index=prepare_exports()
    figures(result)
    create_pdf(result,analyses,configs,index)
    readme='''Full-v2 中文复测报告（运行健康失败的完整观测；文档复核另记）

主结论：Full-v2未达到本轮目标，1次真实retraction导致健康失败。
唯一正式220/220、120009输出完整保留，三条基线复用；Full-v1仅历史。
本目录只做本地报告，无GPU、算法改动或新实验。

先看中文PDF；summary_metrics.csv为5行总表（含历史）；
per_request_metrics.csv为5×220完整逐请求，branch_join_metrics.csv为15行；
cache_metrics.csv、mechanism_census.csv、log_file_sizes.csv分别对应采用/事件/体积。
actual_configurations_full.json含实际所有命令/env/profile/host、硬件与软件收据；
configuration_index.json给出当前Full-v2原配置绝对路径及SHA。
source_scope_proof.json记录v07的Full有效变化与三基线物化全等证明。
local_data_index.json聚合原18份和新2份归档，核验成功不等于实验通过。
evidence/为独立QC、原ACK、短窗、source范围和Astra只读诊断证据。
所有数据来源于本地完整SHA+逐payload校验原档；详见原始manifest。

本文只研究BF16推理与INT4缓存；没有FP4训练、loss或生成质量比较。
客户端SSE输出包间隔不是GPU逐token时间或全机停顿。
未知项不按零计；CPU同RID重复不自动解释为无效ticket重做。
一次合体运行不能拆各项修改的因果贡献；性能差不触发重跑。
'''
    (OUT/'README_中文.txt').write_text(readme)
    write(OUT/'REVIEW_DRAFT.json',dict(status='稿件已生成，等待逐页视觉检查及根侧独立审阅',
        PDF=str(PDF),PDF_sha256=digest(PDF),pages_expected=6,health_pass=False,retractions=1,
        root_independent_acceptance=False,baseline_GPU_reruns=0,Full_v2_formal_GPU_runs=1,
        original_archive_sha256=result['archive_sha256'],source_archive_sha256=result['source_archive_sha256'],
        visual_review_complete=False,created_epoch=time.time()))
    print(json.dumps(dict(PDF=str(PDF),sha256=digest(PDF),pages_expected=6,output=str(OUT)),ensure_ascii=False))


if __name__=='__main__':main()
