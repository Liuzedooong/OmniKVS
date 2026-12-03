"""Make Full/Strong evidence browsable without modifying original archives."""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parents[1] / 'outputs/omnikvs-h20-fa3-four-arm-20261203'
BASE = OUT / 'detailed-logs'


def purpose(name):
    lookup = {
        'server.log': '服务生命周期、prefill/decode批次、队列、走核和异常；时间为原日志时区',
        'outputs.json': '156请求客户端单调时钟、TTFT、完成、token与服务端最终归因',
        'replay-arrivals.json': '名义到达、因果依赖和工具等待；不是GPU排队时间',
        'requests.json': '冻结请求合同、上下文长度、输出长度、父依赖',
        'rev16-metrics.jsonl': '8 rank运行与提交指标；需按rank/请求身份去重',
        'rev17-telemetry.jsonl': '完整细粒度运行、后端和内存遥测；未抽样替代原档',
        'rev18-ssd.jsonl': 'SSD写入、读取、索引、清理及错误',
        'rev19-scheduler.jsonl': '调度观察事件、墙钟和单调时钟锚点',
        'host-compression.jsonl': 'Host压缩、恢复、CPU codec和完成身份',
        'prefetch-timing.jsonl': '预取、restore credit、Full策略/联合计划等事件；事件名和数值单位以源记录为准',
        'placement-policy.jsonl': '放置、容量和策略决策',
        'residency.jsonl': 'GPU/Host历史驻留和页状态',
        'transfers.jsonl': 'Host/设备转移和完成事件',
        'quiescence.jsonl': '挂起任务与排空；不能把所有空隙归为调度故障',
        'chunk-publication-consumers.jsonl': 'Full分块发布、消费者与版本关联',
        'prices.json': 'Full正式实际使用价格；与补测原始拟合分列',
        'triton-replay.json': '编译缓存文件前后清单；文件新增不等于JIT时长',
        'physical-drain.json': '服务退出后设备与资源排空收据',
    }
    if name in lookup:
        return lookup[name]
    if name.startswith('rank-'):
        return '逐rank实际启动/运行身份、配置、GPU与源代码收据'
    return '原始配置、控制器、源码/验证收据或SSE；用途由文件名与源记录确定'


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    index = json.loads((ROOT/'four-arm-valid-fa3-v05-index/INDEX.json').read_text())
    archive_manifest = json.loads((ROOT/'upload-staging/UPLOAD_ARCHIVE_MANIFEST.json').read_text())
    specs = {
        'full': ROOT/'price224-fa3-v01-r2/full156-harness-r1-MANIFEST.json',
        'strong-gg': ROOT/'agent230/fa3-v05-20261203/strong-and-preflight-harness-r1-MANIFEST.json',
    }
    small_logs = {'server.log', 'rev19-scheduler.jsonl', 'rev16-metrics.jsonl',
                  'transfers.jsonl', 'placement-policy.jsonl'}
    catalog, packaged, summaries = [], [], {}
    for arm in index['arms']:
        label = arm['arm']
        if label not in specs:
            continue
        lane = Path(arm['lane_local'])
        manifest = json.loads(specs[label].read_text())
        archive = next(r for r in archive_manifest['archives']
                       if ('full156-harness-r1' in r['target_relative'] if label == 'full'
                           else 'strong-and-preflight-harness-r1' in r['target_relative']))
        dest = BASE / label
        dest.mkdir(exist_ok=True)
        shutil.copy2(specs[label], dest/'ORIGINAL_ARCHIVE_FILE_MANIFEST.json')
        lane_entries = []
        for f in manifest['files']:
            item = {'arm': label, 'archive_in_data_branch': archive['target_relative'],
                    'archive_sha256': archive['sha256'], 'member': f['path'],
                    'bytes': f['bytes'], 'sha256': f['sha256'],
                    'is_valid_formal_lane': f['path'].startswith(arm['lane_remote_relative'].rstrip('/') + '/'),
                    'purpose': purpose(Path(f['path']).name)}
            catalog.append(item)
            if item['is_valid_formal_lane']:
                lane_entries.append(item)
        for file in sorted(lane.rglob('*')):
            if not file.is_file():
                continue
            rel = file.relative_to(lane)
            if not (str(rel) in small_logs or rel.parts[0] == 'metrics'):
                continue
            raw = file.read_bytes()
            target = dest / (str(rel) + '.gz')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
            h = hashlib.sha256(raw).hexdigest()
            original_entry = next(x for x in lane_entries
                                  if x['member'].endswith('/' + str(rel)))
            assert h == original_entry['sha256']
            assert hashlib.sha256(gzip.decompress(target.read_bytes())).hexdigest() == h
            packaged.append({'arm': label, 'path': str(target.relative_to(OUT)),
                             'original_member': original_entry['member'],
                             'original_bytes': len(raw), 'original_sha256': h,
                             'packaged_bytes': target.stat().st_size,
                             'packaged_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
                             'lossless': True})
        summaries[label] = {'all_archive_members': len(manifest['files']),
                            'valid_formal_lane_members': len(lane_entries),
                            'valid_lane_uncompressed_bytes': sum(x['bytes'] for x in lane_entries),
                            'complete_archive_bytes': archive['bytes'],
                            'archive_path_in_data_branch': archive['target_relative'],
                            'archive_sha256': archive['sha256'],
                            'formal_lane_prefix': arm['lane_remote_relative']}
    with (BASE/'FULL_STRONG_FILE_CATALOG.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(catalog[0]))
        writer.writeheader(); writer.writerows(catalog)
    record = {'original_logs_complete_and_unmodified': True,
              'data_branch_commit': 'f1ab040753f83ce9edda5f11d85b16dbcd030a4a',
              'arms': summaries, 'small_original_log_copies': packaged,
              'all_huge_original_traces_retained_in_LFS': True,
              'small_log_copies_do_not_replace_full_archives': True}
    (BASE/'INDEX.json').write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n')
    (BASE/'README.md').write_text('''# Full / Strong-GG 原始日志详细入口

两组均为有效完整的156请求正式轮。本目录提供逐文件目录、原始SHA，以及可单独下载的无损gzip日志，方便先看问题而不必一次下载全部4.46GB数据。

- `FULL_STRONG_FILE_CATALOG.csv`列出两份原归档的所有成员、字节数、SHA和用途；`is_valid_formal_lane`区分正式服务日志与预检/控制器资料。
- 每组`server.log.gz`包含完整服务日志，`rev19-scheduler.jsonl.gz`包含完整调度观察，`rev16-metrics.jsonl.gz`包含逐rank指标；`placement-policy.jsonl.gz`、`transfers.jsonl.gz`与`metrics/`也全部无损保留。
- 大体积`rev17-telemetry.jsonl`、Host压缩、prefetch、驻留、SSD、quiescence、SSE等没有删除或采样替代，仍完整保存在[独立数据分支](https://github.com/Liuzedooong/OmniKVS/tree/h20-tp8-logs-20261203)。`INDEX.json`给出确切归档和正式服务目录前缀。
- 请求合同、156条请求的完整输出/时间表、到达、启动配置在上级`journals/`；四组逐请求横表在上级`per_request_metrics.csv`。
- 本次Strong早先300秒客户端超时失败独立归档，不拼入这次156请求；Full价格失败、修复和真实价格亦保留在数据分支与上级价格目录。

事件时间需按原记录的wall_ns/time_unix_ns/monotonic_ns分别解释；服务日志显示的小时并非一律北京时间。多rank相同逻辑事件不能直接累加成独立请求。CPU观察到ready的延迟不能当作纯GPU算子时间；活跃decode采样速率不能代替包含停顿的完整请求速率。缺少的精确GPU阶段计时如实记录，不补造。
''')
    shutil.copy2(Path(__file__), OUT/'analysis-code'/Path(__file__).name)
    print(json.dumps({'members': len(catalog), 'packaged_logs':len(packaged),
                      'gzip_bytes':sum(x['packaged_bytes'] for x in packaged),
                      'arms': summaries}, ensure_ascii=False))


if __name__ == '__main__':
    main()
