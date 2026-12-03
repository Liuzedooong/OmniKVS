"""Finish the local diagnosis from existing extracts; no experiment or large-log scan."""
from pathlib import Path
import csv
import datetime as dt
import hashlib
import json
import math

D = Path(__file__).resolve().parent
L = D.parent
F = L / 'price224-fa3-v01-r2/archive/runs/fa3-fi-v05-full-priced224-harness-r1/full-replay'
E = D / 'verified-effective-source'


def read(path):
    return json.loads(Path(path).read_text())


def dump(name, value):
    (D / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def iso(epoch, hours=0):
    return dt.datetime.fromtimestamp(epoch, dt.timezone(dt.timedelta(hours=hours))).isoformat()


def table(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (D / name).open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def anchor(name, start, end, meaning):
    path = E / name
    return dict(path=str(path), line_start=start, line_end=end, sha256=digest(path), meaning=meaning)


timeline = read(D / 'request_timeline.json')
system = read(L / 'four-arm-valid-fa3-v05-index/SYSTEM_EVIDENCE.json')
assert set(timeline) == {'naive', 'strong-gg', 'full'}
assert all(len(v) == 156 for v in timeline.values())
with (D / 'same_input_prefill_comparison.csv').open() as f:
    comparison = list(csv.DictReader(f))
with (D / 'generation_rolling_overlap.csv').open() as f:
    overlaps = {row['request']: row for row in csv.DictReader(f)}
with (D / 'rolling_owner_intervals.csv').open() as f:
    owners = list(csv.DictReader(f))

command = read(F / 'command.json')
prices = read(F / 'prices.json')
env = command['env']
missing_keys = ['OSDI_ORDINARY_PRIVATE_PRICE', 'OSDI_ORDINARY_PRIVATE_PRICE_SHA256',
                'OSDI_HISTORY_PLAN_PRICE', 'OSDI_HISTORY_PLAN_PRICE_SHA256']
assert all(not env.get(k) for k in missing_keys)
assert env['OSDI_FULL_HISTORY_TP_SIZE'] == '8'
assert env['OSDI_H20_WAIT_PRICES'] == '/run/osdi/prices.json'
assert env['OSDI_HISTORY_PLAN_MODE'] == 'joint'
joint = read(D / 'joint_plan_evidence.json')
events = joint['events']
assert len(events) == 24
assert {r['rid'] for r in events} == {'smoke-session-7-r2-1'}
for event in ['history_plan_quote', 'history_plan_submit', 'history_plan_executed']:
    rows = [r for r in events if r['event'] == event]
    assert len(rows) == 8 and {r['tp_rank'] for r in rows} == set(range(8))
    assert all(r['price_status'] == 'no_tp2_price' and r['action'] == 'native' for r in rows)
    if event == 'history_plan_quote':
        assert all(r['evidence'] is None and r['default'] == 'native'
                   and r['selector']['bounds'] == {'rolling': None, 'native': None}
                   and r['selector']['reason'] == 'incomparable_or_tied_work' for r in rows)
    else:
        assert all(r['actual'] == 'native' for r in rows)

sample = read(D / 'full-residency.jsonl.schema.json')['examples']['missing_suffix_wait_for_native_cost']
w = sample['record']
assert w['native_step_source'] == 'proxy' and w['active_mapped_tokens'] == 0
recalculated = {
    'native_step_s': prices['native_step_s'],
    'wait_s': w['peer_remaining_steps'] * prices['native_step_s'],
    'restore_pause_s': prices['restore_fixed_s'] + w['missing_tokens'] * prices['restore_s_per_token'],
    'rolling_focal_completion_s': w['candidate_remaining_steps'] *
        (prices['native_step_s'] + w['missing_tokens'] * prices['mapped_extra_s_per_token']),
}
assert all(math.isclose(v, w[k], rel_tol=1e-12, abs_tol=1e-12) for k, v in recalculated.items())

anchors = [
    anchor('rolling_capacity_cost.py', 5, 14, 'OSDI_H20_WAIT_PRICES loads the four scalar coefficients'),
    anchor('ceiling_guard.py', 4, 10, 'Imports those coefficients from rolling_capacity_cost'),
    anchor('ceiling_guard.py', 282, 307, 'Native-capacity wait decision and its actual trace events'),
    anchor('ceiling_guard.py', 334, 369, 'Common-endpoint wait/rolling cost estimates use scalar coefficients'),
    anchor('ceiling_guard.py', 372, 378, 'Native step coefficient is the initial proxy; later live cadence may replace it'),
    anchor('progress_runtime.py', 14, 24, 'TP size 8 uses the legacy-named TP2 paired-price sources'),
    anchor('tp2_prices.py', 14, 19, 'Separate admission/cohort paired-price environment variables and horizons'),
    anchor('tp2_prices.py', 127, 163, 'Paired-price metadata and rows schema differs from four scalar coefficients'),
    anchor('tp2_prices.py', 167, 199, 'Absent paired-price path/seal disables the source and returns no_tp2_price'),
    anchor('progress_runtime.py', 139, 174, 'No paired bounds/evidence; uses the native incumbent in the observed quote'),
    anchor('history_plan.py', 75, 123, 'No evidence yields null bounds and incomparable_or_tied_work fallback'),
]
source_verification = read(E / 'SOURCE_VERIFICATION.json')
assert all(x['matched_formal_mounts_effective'] for x in source_verification['files'])
price_diagnosis = {
    'status': 'proven_configuration_and_integration_gap',
    'conclusion_zh': '四系数价格已接入容量等待成本；联合 admission 配对价格未接入，唯一联合计划按 native 默认执行。',
    'formal_prices': {'path': str(F / 'prices.json'), 'sha256': digest(F / 'prices.json'), 'values': prices},
    'formal_command': {'path': str(F / 'command.json'), 'sha256': digest(F / 'command.json'),
                       'relevant_env': {k: v for k, v in env.items() if any(q in k for q in ['PRICE', 'HISTORY_PLAN', 'JOINT_HISTORY', 'TP_SIZE'])},
                       'unset_paired_price_variables': missing_keys},
    'scalar_price_path': {'entry': 'OSDI_H20_WAIT_PRICES -> rolling_capacity_cost._prices -> ceiling_guard.WAIT_PRICES',
                          'purpose': 'Estimate a bounded wait for native capacity versus rolling cost at a common completion horizon',
                          'observed_use': {'source': joint['source'], 'source_line': sample['line'], 'event': w,
                                           'recalculated_from_formal_prices': recalculated,
                                           'matches_logged_estimates': True,
                                           'boundary': 'These values are planner estimates, not measured request GPU durations.'}},
    'joint_price_path': {'entry': {'admission': 'OSDI_ORDINARY_PRIVATE_PRICE + OSDI_ORDINARY_PRIVATE_PRICE_SHA256',
                                  'cohort': 'OSDI_HISTORY_PLAN_PRICE + OSDI_HISTORY_PLAN_PRICE_SHA256'},
                         'required_schema': ['osdi_tp2_paired_ms_v1', 'osdi_tp2_paired_ms_v2'],
                         'required_metadata': ['site', 'horizon', 'worker_geometry_sha256', 'kernel_seed_sha256',
                                               'shard', 'orders', 'devices', 'caps', 'rows'],
                         'required_row_fields': ['shape', 'alternatives', 'default', 'source_receipts'],
                         'four_coefficients_are_not_accepted_as_a_paired_price_book': True,
                         'observed_request': 'session-7-r2-1', 'ranks': list(range(8)),
                         'quote_submit_execute_event_counts': [8, 8, 8],
                         'price_status': 'no_tp2_price', 'action': 'native',
                         'selector_reason': 'incomparable_or_tied_work', 'evidence': None,
                         'rank0_events': [r for r in events if r['tp_rank'] == 0]},
    'scientific_scope_zh': '本轮可描述为实测四系数参与等待成本估算；不能宣称实测配对价格驱动了联合计划优化。此接入缺口已证实，但其对全程慢速的因果贡献和改好后的性能未测得。',
    'source_anchors': anchors, 'effective_source_identity': source_verification,
}
dump('joint_price_path_diagnosis.json', price_diagnosis)

# Focused rows are subsets of already-built request tables; no new log scan.
focus_ids = ['session-17-r61', 'session-13-r43', 'session-14-r5', 'session-7-r2-11',
             'session-20-r51', 'session-23-r15', 'session-18-r16']
focus = []
for name in focus_ids:
    for arm in ['naive', 'strong-gg', 'full']:
        r = dict(timeline[arm][name])
        r['first_response_utc'] = iso(r['first_response_epoch_s'])
        r['finished_utc'] = iso(r['finished_epoch_s'])
        r['receive_beijing'] = iso(r['receive_epoch_s'], 8)
        r['first_response_beijing'] = iso(r['first_response_epoch_s'], 8)
        r['finished_beijing'] = iso(r['finished_epoch_s'], 8)
        r['submitted_prefill_source'] = str(Path(system['arms'][arm]['lane']) / 'rev16-metrics.jsonl')
        focus.append(r)
table('focus_request_evidence.csv', focus)

gen_cases = []
for name in ['session-14-r5', 'session-7-r2-11']:
    o = overlaps[name]
    f = timeline['full'][name]
    s = timeline['strong-gg'][name]
    n = timeline['naive'][name]
    gen_cases.append(dict(request=name, rid=f['rid'], output_tokens=f['output_tokens'],
                          first_response_utc=iso(f['first_response_epoch_s']), finished_utc=iso(f['finished_epoch_s']),
                          first_response_beijing=iso(f['first_response_epoch_s'], 8), finished_beijing=iso(f['finished_epoch_s'], 8),
                          full_client_generation_window_s=f['client_generate_window_s'],
                          strong_client_generation_window_s=s['client_generate_window_s'],
                          naive_client_generation_window_s=n['client_generate_window_s'],
                          own_rolling_owner=o['own_rolling_owner'] == 'True',
                          own_rolling_intersection_s=float(o['own_rolling_intersection_s']),
                          any_rolling_owner_intersection_s=float(o['any_rolling_owner_intersection_s']),
                          generation_outside_observed_rolling_s=float(o['remaining_generation_outside_observed_rolling_s']),
                          overlapping_rolling_owners=json.loads(o['overlapping_rolling_owners']),
                          interpretation='Concurrent owner lifetime overlap, not the marginal cost of rolling or pure GPU execution time.'))
dump('generation_tail_findings.json', {'cases': gen_cases, 'rolling_owner_count': len(owners),
                                     'owner_intervals': str(D / 'rolling_owner_intervals.csv'),
                                     'raw_selected_events': str(D / 'priority_generation_requests_residency.json'),
                                     'limitation_zh': '同一请求跨组实际到达、在途集合与缓存轨迹不同；没有同一 forward 的精确 GPU 分段计时，不能用窗口重叠计算 rolling 额外耗时。'})

hbm = system['arms']['full']['hbm_by_rank']
physical_boundary = dict(
    source=str(L / 'four-arm-valid-fa3-v05-index/SYSTEM_EVIDENCE.json') + '#arms.full.hbm_by_rank',
    minimum_sampled_free_MiB=min(v['in_window_min_sampled_free_bytes'] for v in hbm.values()) / 2**20,
    maximum_cumulative_allocated_peak_MiB=max(v['in_window_max_cumulative_peak_allocated_bytes'] for v in hbm.values()) / 2**20,
    interpretation_zh='逻辑 native 页池、GG slab、credit 或准入限制不等于整卡 HBM 耗尽；free 是采样最小值，allocated peak 为累计峰值，不能视作同时刻配对测量。')

proven = [
    {'id': 'joint_price_not_connected', 'statement_zh': price_diagnosis['conclusion_zh'], 'evidence': 'joint_price_path_diagnosis.json'},
    {'id': 'queue_dominated_tail', 'statement_zh': 'Full session-17-r61 与 session-13-r43 的主要等待发生在首次 forward 前；它们自身实际提交预填充仅 896 与 192 tokens。', 'evidence': 'focus_request_evidence.csv'},
    {'id': 'generation_tail', 'statement_zh': 'Full session-14-r5 和 session-7-r2-11 的首字后生成窗口分别为 615.724 与 401.775 秒，不能仅用 TTFT 排队解释。', 'evidence': 'generation_tail_findings.json'},
    {'id': 'extra_prefill', 'statement_zh': '同一输入的 session-20-r51、session-23-r15、session-18-r16，Strong 比 Naive 分别多提交 210944、190976、176128 prefill tokens；Naive 在这些请求采用相应 host cache，Strong 采用缓存为零。', 'evidence': 'same_input_prefill_comparison.csv'},
    {'id': 'logical_pool_promotion_pressure', 'statement_zh': 'Full session-7-r2-11 的 owner 窗口记录 803 次 native_pages_even_with_victims_insufficient，生成 805 tokens 后 promoted；该次 stock handoff 的 outstanding_upload_credit_bytes=0。仅证明此窗口的逻辑 native 页池受限及该时点 credit 状态。', 'evidence': 'rolling_owner_evidence.json'},
]
correlations = [
    {'id': 'rolling_and_slow_generation', 'statement_zh': 'Full 两个慢生成窗口分别与任一 rolling owner 生命周期重叠 341.282 和 339.794 秒；窗口外仍有 274.441 和 61.981 秒。重叠不是 rolling 造成的额外耗时。', 'evidence': 'generation_tail_findings.json'},
    {'id': 'cache_and_queue', 'statement_zh': 'Strong 额外 prefill 与较低缓存采用量、较长排队及更多在途请求同现；完成驱动的依赖到达也改变了缓存轨迹，不能据此单独认定缓存实现错误。', 'evidence': ['same_input_prefill_comparison.csv', 'dependency_gates.csv']},
    {'id': 'jit_and_logs', 'statement_zh': 'JIT 产物时间戳与请求窗口交集、batch 日志间隔仅是关联观察，无法给出编译耗时或 GPU idle/deadtime。', 'evidence': ['jit_artifact_associations.csv', 'server_batch_log_gaps.csv']},
]
unresolved = [
    '尚不能把 Full 首字后低速精确分解为 mapped attention、恢复、调度、其他并发请求、JIT、同步或 CPU 开销。',
    '尚未定位 Strong 对特定相同输入丢失可采用 host cache 的具体链路：日志结果不足以区分生命周期、淘汰、发布时机或匹配条件。',
    '未测得补上联合配对价格后的收益；本轮联合价格缺口的具体性能代价未知。',
    '没有覆盖同一 forward 全部组件的精确 GPU 计时；forward→prefill_finished 是服务侧墙钟窗口，不能当纯预填充 GPU 时间。',
    '8 rank 同时出现相同 native 回退已验证；已有稀疏日志与 JIT 产物不支持“无 rank 失衡/无后端 stall”或“HBM 满”等更强断言。',
]

lines = [
    'Full 与 Strong-GG 性能诊断补充记录（2026-12-03）', '',
    '本记录使用已完成、完整本地核验的正式原始归档及既有逐请求提取；仅补充可复查细节。未改生产代码、未开展新实验、未下载数据、未修改 Git。', '',
    '一、已证实：联合计划价格未接入',
    '正式 prices.json 含四个实测系数及 evidence 引用：',
]
for k in ['native_step_s', 'mapped_extra_s_per_token', 'restore_fixed_s', 'restore_s_per_token']:
    lines.append(f'  {k} = {prices[k]}')
lines += [
    '该文件 SHA256：' + digest(F / 'prices.json'),
    '正式 command.json:125 设置 OSDI_H20_WAIT_PRICES=/run/osdi/prices.json。rolling_capacity_cost.py:8–14 读入，ceiling_guard.py:4–10 导入，:334–369 用于等待 native 容量与 rolling 的共同完成窗口成本估算。',
    f"真实使用证据：residency.jsonl:{sample['line']}，{w['rid']}，{iso(w['wall_ns']/1e9)}；native_step_s 与价格一致，restore_pause_s={w['restore_pause_s']:.12f} = restore_fixed_s + {w['missing_tokens']} × restore_s_per_token，rolling_focal_completion_s 也与 mapped 系数相符。这些是预测值，不是请求 GPU 实测耗时。",
    '另一套联合规划器：progress_runtime.py:19–24 将 TP=8 纳入名为 TP2 的路径。tp2_prices.py:16 指定 admission 使用 OSDI_ORDINARY_PRIVATE_PRICE、cohort 使用 OSDI_HISTORY_PLAN_PRICE，并各自要求 _SHA256（:167–179）；正式 env 四个变量均未设置。它要求 paired_ms schema、site/horizon、硬件/内核/预算身份及 shape/alternatives/source_receipts 等 rows（:127–163），四系数文件不是这一 schema，二者没有自动转换接线。',
    '唯一联合计划请求 session-7-r2-1，8 rank 各一套 quote→submit→executed，共 24 条；均 no_tp2_price / native。rank0 原始日志行 6494/6514/6594；quote 为 evidence=null、native/rolling bounds=null、default=native、selector.reason=incomparable_or_tied_work。tp2_prices.py:198–199 和 history_plan.py:75–123 对应此实际退回。',
    '结论：这是已证实的配置/接入缺口；本轮可以说“实测四系数参与等待成本”，不能说“实测配对价格驱动联合计划优化”。也不能说四系数完全没有被使用。补上此缺口是否改善整体性能，本轮未测。',
    '上述五份源码位于 verified-effective-source/；全部逐 SHA 与正式 mounts.json.effective 匹配。ceiling/rolling 的 FA3 适配仅在本地还原为证据副本，原运行与原源码均未改变。', '',
    '二、已证实：首字前排队与首字后生成分别变慢',
]
for name in ['session-17-r61', 'session-13-r43']:
    r = timeline['full'][name]
    lines.append(f"Full {name}：接收 {iso(r['receive_epoch_s'])}；queue={r['server_queue_reported_s']:.3f}s，forward→prefill_finished={r['server_forward_to_prefill_finished_s']:.3f}s，提交 prefill={r['submitted_prefill_tokens']} tokens，TTFT={r['client_ttft_s']:.3f}s，首字后窗口={r['client_generate_window_s']:.3f}s，JCT={r['client_jct_s']:.3f}s。慢主要位于首次 forward 之前，不能归为该请求长 prefill。")
for g in gen_cases:
    lines.append(f"Full {g['request']}：{g['first_response_utc']} 至 {g['finished_utc']}，输出 {g['output_tokens']} tokens；首字后窗口 Full={g['full_client_generation_window_s']:.3f}s、Strong={g['strong_client_generation_window_s']:.3f}s、Naive={g['naive_client_generation_window_s']:.3f}s。与任一 rolling owner 重叠 {g['any_rolling_owner_intersection_s']:.3f}s，窗口外仍有 {g['generation_outside_observed_rolling_s']:.3f}s；自身 rolling 交集 {g['own_rolling_intersection_s']:.3f}s。")
lines += [
    'session-14-r5 自身不是 rolling owner。session-7-r2-11 在 Full residency.jsonl:17335 admitted，:24487 的 owner 窗口记有 803 次 native_pages_even_with_victims_insufficient，:24492 于生成 805 tokens 后 promoted；:24463 handoff 时 outstanding_upload_credit_bytes=0。mixed-page 步观察 806 条（首行 17496，末行 24450），不能把观察条数或 owner 生命周期等同每个 GPU kernel 的累计耗时。',
    '重叠只能证明同一时段机制共存，不能将 341s/340s 当作 rolling 的额外代价；跨组实际并发和缓存轨迹不同。', '',
    '三、已证实：Strong 在部分相同输入上多做 prefill',
]
for name in ['session-20-r51', 'session-23-r15', 'session-18-r16']:
    n, s = timeline['naive'][name], timeline['strong-gg'][name]
    lines.append(f"{name}（input={s['prompt_tokens']}, output={s['output_tokens']}）：Strong/Naive 提交 prefill={s['submitted_prefill_tokens']}/{n['submitted_prefill_tokens']}，差 {s['submitted_prefill_tokens']-n['submitted_prefill_tokens']}；采用 host cache={s['cache_host_tokens']}/{n['cache_host_tokens']}；接收时在途请求={s['server_outstanding_at_receive']}/{n['server_outstanding_at_receive']}；queue={s['server_queue_reported_s']:.3f}/{n['server_queue_reported_s']:.3f}s；forward→prefill_finished={s['server_forward_to_prefill_finished_s']:.3f}/{n['server_forward_to_prefill_finished_s']:.3f}s。")
lines += [
    '这说明计算量确实不同，不能把两组同 prompt 长度视作同实际 prefill 工作量。冻结输入与依赖规则相同，但依赖完成时间不同导致到达及缓存轨迹不同；尚未定位具体的缓存失效/淘汰/发布/匹配原因，不宣称已找到缓存代码 bug。', '',
    '四、资源与计时边界',
    f"Full 全部 8 rank 的计时窗最低采样 free={physical_boundary['minimum_sampled_free_MiB']:.3f} MiB；累计 allocated 峰值最大={physical_boundary['maximum_cumulative_allocated_peak_MiB']:.3f} MiB。逻辑 native 页池/GG slab/credit/准入限制与整卡物理 HBM 不同，不能写成 HBM 已满；两数也不是同时刻的一对测量。",
    '服务端 receive/forward/prefill_finished/response/finished 是墙钟阶段标记；client TTFT/JCT/生成窗口用 monotonic 时间。服务侧阶段不一定精确拼成客户端 JCT，各阶段分位数更不能相加。server_outstanding 是服务在途区间计数，不是实际 GPU batch 大小。',
    'server_batch_windows.csv 的 throughput 是原 server 日志的批次采样值，时间戳仅秒级；server_batch_log_gaps.csv 是限频 batch 日志间隔，不是已证明的 GPU idle。jit_artifact_associations.csv 是新 JIT 产物 mtime 与请求交集，不能据此推算编译耗时或 GPU stall。',
    '未有同一 forward 的完整 GPU 分段计时，无法把 Full 长生成尾精确归到 mapped attention、恢复、调度、JIT、其他请求或 CPU。8 rank 的 native 回退一致，但不能由此排除 rank/backend 的所有性能问题。', '',
    '五、复查入口与字段',
    'joint_price_path_diagnosis.json：两套价格路径、缺失环境变量、四系数真实使用、24 条联合事件与精确源码锚点。',
    'request_timeline.csv/json：三组各 156 请求；排队、TTFT、服务阶段、生成、JCT、依赖到达和在途数。focus_request_evidence.csv 提取本记录 7 个请求的三组对应行，附 UTC/北京时间及原文件位置。',
    'same_input_prefill_comparison.csv：156 个同输入请求的实际提交 prefill、采用 cache 与阶段时间；submitted_first_source_line 对应各组 rev16-metrics.jsonl，原 prefill 提取来自 SYSTEM_EVIDENCE.json 的 rank0 by_request_rank（各 rank 原始证据仍在完整归档）。',
    'dependency_gates.csv：依赖父请求、start/first/end 门及延迟；用于解释完成驱动的实际到达差异。',
    'generation_tail_findings.json / generation_rolling_overlap.csv / rolling_owner_intervals.csv：慢生成窗口与 owner 生命周期交集；原行见 rolling_owner_evidence.json 和 priority_generation_requests_residency.json。',
    'provenance.json：已完整核验的原始归档路径。DIAGNOSTIC_COMPLETE.json：已证实/关联/未定位、源码锚点、交付文件 SHA256。完整原日志目录及无损快入口由主报告维护，本目录不重复压缩。',
]
(D / '问题记录_中文.txt').write_text('\n'.join(lines) + '\n')

dump('diagnostic_findings.json', dict(proven=proven, correlations=correlations, unresolved=unresolved,
                                     physical_memory_boundary=physical_boundary, source_anchors=anchors))
generated = []
for p in sorted(D.rglob('*')):
    if not p.is_file() or p.name == 'DIAGNOSTIC_COMPLETE.json' or '__pycache__' in p.parts:
        continue
    generated.append(dict(path=str(p), relative_path=str(p.relative_to(D)), bytes=p.stat().st_size, sha256=digest(p)))
completion = dict(
    status='complete', completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
    scope='Local evidence supplement for completed Full and Strong-GG; finalization reuses existing extracts and verifies price source paths.',
    new_gpu_experiments=0, new_downloads=0, git_changes=0, original_logs_modified=False,
    completion_does_not_mean_performance_root_cause_fully_identified=True,
    proven=proven, correlations=correlations, unresolved=unresolved,
    physical_memory_boundary=physical_boundary, source_anchors=anchors,
    focused_artifacts=['问题记录_中文.txt', 'joint_price_path_diagnosis.json', 'diagnostic_findings.json',
                       'focus_request_evidence.csv', 'generation_tail_findings.json',
                       'request_timeline.csv', 'same_input_prefill_comparison.csv'],
    validation={'request_timeline_rows': sum(len(x) for x in timeline.values()),
                'same_input_comparison_rows': len(comparison), 'focus_request_rows': len(focus),
                'full_rolling_overlap_rows': len(overlaps), 'history_plan_events': len(events),
                'history_plan_ranks': 8, 'formal_effective_source_sha_matches': len(source_verification['files']),
                'four_coefficient_runtime_estimate_matches': True},
    generated_files=generated)
dump('DIAGNOSTIC_COMPLETE.json', completion)
print(json.dumps({'status': completion['status'], 'files': len(generated),
                  'validation': completion['validation'], 'physical_memory': physical_boundary,
                  'note': str(D / '问题记录_中文.txt')}, ensure_ascii=False, indent=2))
