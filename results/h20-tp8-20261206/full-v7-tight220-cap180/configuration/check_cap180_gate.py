"""Six CPU contracts for the exact Path2 numerical and preserved-health gates."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from cap180_gate import CAP_BYTES, DELETE_LIMIT, conditions

HERE=Path(__file__).resolve().parent


def main():
    checks=[]
    def check(name,value):
        checks.append(dict(name=name,passed=bool(value)));assert value,name
    health=dict(complete_local_archive_verified=True,original_SSE_clocks_DAG_and_exit_verified=True,
        physical_SSD_budget_healthy=True,Full_original_ACK_and_complete_census=True,
        Full_v5_source_backed_mechanisms=True,named_and_terminal_debt_zero=True,
        final_tick_coverage_complete=True)
    strong=dict(elapsed_ns=230,retractions=0,SSD_peak_bytes=CAP_BYTES,
        SSD_deleted_bytes=DELETE_LIMIT*10,profile={'ssd_gib':180},wire_sha256='CPU_fixture',
        metrics={key:{'p50_s':10,'p95_s':20} for key in ['ttft','jct']},
        gate=dict(pass_for_next_arm=True,experiment='tight220-cap180'))
    full=deepcopy(strong);full.update(elapsed_ns=200,SSD_deleted_bytes=DELETE_LIMIT)
    full['metrics']={key:{'p50_s':9,'p95_s':19} for key in ['ttft','jct']}
    def eval_full(f=full,h=health,s=strong):return conditions('full-v7',h,f,s)
    def passed(row):return all(row.values())
    s_conditions=conditions('strong-gg',{},strong)
    fails=[]
    for key,value in [('retractions',1),('SSD_peak_bytes',CAP_BYTES+1),('SSD_deleted_bytes',0),('SSD_deleted_bytes',None)]:
        row=deepcopy(strong);row[key]=value;fails.append(not passed(conditions('strong-gg',{},row)))
    check('Strong_requires_zero_known_retractions_exact180GiB_peak_and_positive_real_deletion',passed(s_conditions) and all(fails))
    before=deepcopy((health,full,strong));result=eval_full()
    check('Full_exact15percent_and2GiB_and90percent_boundary_passes_without_mutating_health',
        passed(result) and (health,full,strong)==before and full['elapsed_ns']*6>strong['elapsed_ns']*5)
    f=deepcopy(full);f['elapsed_ns']+=1
    check('throughput_uses_exact_integer23_to20_not_rounded_display_or20percent_goal',not eval_full(f)['throughput_at_least15percent'])
    f=deepcopy(full);f['SSD_deleted_bytes']+=1
    s=deepcopy(strong);s['SSD_deleted_bytes']-=1
    zero=deepcopy(strong);zero['SSD_deleted_bytes']=0
    check('deletion_requires_both_absolute2GiB_and_exact90percent_with_positive_Strong_denominator',
        not eval_full(f)['SSD_deleted_at_most2GiB']
        and not eval_full(s=s)['SSD_deletion_reduction_at_least90percent']
        and not eval_full(s=zero)['SSD_deletion_reduction_at_least90percent'])
    variants=[]
    for key in ['ttft','jct']:
        for quantile in ['p50_s','p95_s']:
            f=deepcopy(full);f['metrics'][key][quantile]=strong['metrics'][key][quantile]
            variants.append(not passed(eval_full(f)))
    f=deepcopy(full);f['metrics']['ttft']['p95_s']=None;variants.append(not passed(eval_full(f)))
    check('all_four_latency_equalities_and_unknown_latencies_fail',all(variants))
    variants=[]
    for key in health:
        h=dict(health);h[key]=False;variants.append(not passed(eval_full(h=h)))
    f=deepcopy(full);f['retractions']=None;variants.append(not passed(eval_full(f)))
    f=deepcopy(full);f['SSD_peak_bytes']=CAP_BYTES+1;variants.append(not passed(eval_full(f)))
    for arm in ['naive','raw']:
        original={'original_archive_and_QC':False}
        variants.append(not passed(conditions(arm,original,full)))
        variants.append(conditions(arm,{},full)=={'physical_SSD_peak_at_most180GiB':True})
    check('original_archive_physical_ACK_census_debt_tick_and_source_conditions_never_waived',all(variants))
    record=dict(schema='cap180_precise_gate_CPU_v1',passed=all(c['passed'] for c in checks),
        checks_total=len(checks),checks=checks,GPU_runs=0,full_QC_runs=0,synthetic_fixtures_only=True,
        gate_module_sha256=sha256((HERE/'cap180_gate.py').read_bytes()).hexdigest())
    (HERE/'CPU_CAP180_GATE.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(passed=record['passed'],checks=record['checks_total'])))


if __name__=='__main__':main()
