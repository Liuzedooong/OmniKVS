"""Draw measured report figures; no forecast, new experiment, or gate change."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    args = parser.parse_args()
    source = args.input / 'DELIVERY_RESULT.json'
    data = json.loads(source.read_text())
    records = data['method_results']
    out = args.input / 'figures'
    out.mkdir(exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(args.input / 'tmp/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib import font_manager
    font_manager.fontManager.addfont('/System/Library/Fonts/Supplemental/Arial Unicode.ttf')
    plt.rcParams.update({'font.family': 'Arial Unicode MS', 'font.size': 12,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.unicode_minus': False, 'svg.fonttype': 'path'})
    order = [a for a in ['raw', 'naive', 'strong-gg', 'full-v9'] if a in records]
    label = {'raw': 'Raw', 'naive': 'Naive', 'strong-gg': 'Strong-GG', 'full-v9': 'Full-v9'}
    colour = {'raw': '#82909d', 'naive': '#3a9b83', 'strong-gg': '#3c75a4', 'full-v9': '#c97042'}
    saved = []

    def save(fig, name):
        fig.tight_layout(pad=1.6)
        for extension in ['png', 'svg']:
            path = out / (name + '.' + extension)
            fig.savefig(path, dpi=190, bbox_inches='tight')
            if extension == 'svg':
                path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
            saved.append(path)
        plt.close(fig)

    def grid(ax):
        ax.grid(axis='y', alpha=.16)
        ax.set_axisbelow(True)

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 4.1))
    values = [records[a]['metrics']['output_tokens_per_makespan_s'] for a in order]
    bars = axes[0].bar([label[a] for a in order], values, color=[colour[a] for a in order], width=.6)
    axes[0].bar_label(bars, fmt='%.2f', padding=4, color='#213547',fontsize=10.5)
    axes[0].tick_params(axis='x',labelsize=10)
    for tick in axes[0].get_xticklabels():tick.set_rotation(20);tick.set_horizontalalignment('right')
    axes[0].set_title('完整负载吞吐（越高越好）')
    axes[0].set_ylabel('输出 token / 秒')
    axes[0].set_ylim(0, max(values)*1.2)
    if 'strong-gg' in records and 'throughput_at_least15percent' in data['Full_performance_gate']['conditions']:
        target = records['strong-gg']['metrics']['output_tokens_per_makespan_s']*1.15
        axes[0].axhline(target, color='#a73f36', ls='--', label='原定吞吐目标：+15%')
        axes[0].legend(frameon=False, fontsize=10.5)
    grid(axes[0])
    for ax, metric, title in zip(axes[1:], ['ttft', 'jct'], ['首字等待', '请求完成时间']):
        width = .75 / len(order)
        for i, arm in enumerate(order):
            values = [records[arm]['metrics'][metric][q] for q in ['p50_s', 'p95_s']]
            bars = ax.bar([j-.375+width/2+i*width for j in range(2)], values,
                width=width, color=colour[arm], label=label[arm])
            ax.bar_label(bars, fmt='%.1f', padding=3, fontsize=8.5, rotation=90)
        ax.set_xticks([0,1], ['P50', 'P95'])
        ax.set_ylabel('秒')
        ax.set_title(title+'（越低越好）')
        ax.set_ylim(0, ax.get_ylim()[1]*1.14)
        ax.legend(frameon=False, fontsize=10.5)
        grid(ax)
    save(fig, '01_throughput_and_latency')

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
    base = [0.0] * len(order)
    for field, title, color in [('device', 'GPU', '#3c75a4'), ('host', 'Host', '#c97042'),
                                 ('storage', 'SSD', '#3a9b83')]:
        values = [records[a]['cache_tokens'][field]/1e6 for a in order]
        axes[0].bar([label[a] for a in order], values, bottom=base, label=title, color=color, width=.58)
        base = [b+v for b,v in zip(base,values)]
    axes[0].set_ylim(0, max(base)*1.22)
    for i, value in enumerate(base):
        axes[0].text(i,value+.08,f'{value:.3f}',ha='center')
    axes[0].legend(frameon=False, ncol=3)
    axes[0].set_ylabel('各请求命中 token 累计 / 百万')
    axes[0].set_title('实际采用的缓存：GPU / Host / SSD')
    values = [records[a]['SSD_deleted_bytes']/1e9 for a in order]
    bars = axes[1].bar([label[a] for a in order], values, color=[colour[a] for a in order], width=.58)
    axes[1].bar_label(bars, fmt='%.2f', padding=4)
    axes[1].axhline(2147483648/1e9, color='#a73f36', ls='--', label='原定删除目标：不超过 2 GiB')
    axes[1].set_ylim(0,max(values)*1.2)
    axes[1].set_ylabel('被删除文件的逻辑大小 / GB')
    axes[1].set_title('SSD cleaner 删除量（越低越好）')
    axes[1].legend(frameon=False, fontsize=9)
    for ax in axes: grid(ax)
    save(fig, '02_cache_and_cleaner')

    joins = list(records[order[0]]['metrics']['joins'])
    assert all(set(records[a]['metrics']['joins'])==set(joins) for a in order)
    fig, ax = plt.subplots(figsize=(9.7, 3.6))
    width = .76/len(order)
    for i, arm in enumerate(order):
        values = [records[arm]['metrics']['joins'][j]['branch_start_to_join_end_s'] for j in joins]
        bars = ax.bar([j-.38+width/2+i*width for j in range(len(joins))], values,
            width=width, color=colour[arm], label=label[arm])
        ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=9,rotation=90)
    ax.set_xticks(range(len(joins)), [j.replace('session-', '分支组 ').replace('-r', ' / 汇合 r') for j in joins])
    ax.set_ylim(0,ax.get_ylim()[1]*1.12)
    ax.set_ylabel('分支启动到汇合结束 / 秒')
    ax.set_title('三组并行分支：全组完成时间（含依赖与工具等待）')
    ax.legend(frameon=False)
    grid(ax)
    save(fig, '03_branch_groups')
    with (args.input/'full_vs_baselines_per_request.csv').open(newline='') as stream:
        paired=[row for row in csv.DictReader(stream) if row['baseline']=='strong-gg']
    assert len(paired)==220
    fig,axes=plt.subplots(1,2,figsize=(9.8,4.4))
    for ax,metric,title in zip(axes,['ttft','jct'],['首字等待','请求完成时间']):
        x=[float(row['baseline_'+metric+'_s']) for row in paired]
        y=[float(row['full_'+metric+'_s']) for row in paired]
        upper=max(x+y)*1.05
        ax.scatter(x,y,s=22,alpha=.6,color=colour['full-v9'],edgecolors='none')
        ax.plot([0,upper],[0,upper],ls='--',color='#82909d',lw=1.2)
        ax.set(xlim=(0,upper),ylim=(0,upper),xlabel='Strong-GG / 秒',ylabel='Full-v9 / 秒',
               title=title+'：逐请求对比')
        ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.15)
    save(fig,'04_full_vs_strong_paired_requests')
    (out / 'FIGURE_MANIFEST.json').write_text(json.dumps(dict(
        source=str(source),source_sha256=sha256(source.read_bytes()).hexdigest(),
        measured_methods=order,report_role=data['report_role'],final_acceptance=data['analysis_final_acceptance_received'],
        definitions=dict(cache='Sum of adopted cached token positions across requests; repeated history counted per request.',
            cleaner='Native removed-file logical bytes, not cumulative SSD physical writes.',
            branch='First branch request start to join completion; separate from join request latency.'),
        files={p.name:sha256(p.read_bytes()).hexdigest() for p in saved}),ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(figures=str(out),files=[p.name for p in saved]),ensure_ascii=False))


if __name__ == '__main__':
    main()
