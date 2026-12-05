"""Package manually reviewed report artifacts; does not grant acceptance."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time
import zipfile

HERE=Path(__file__).resolve().parent

def read(p):return json.loads(Path(p).read_text())
def digest(p):return sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    a=p.parse_args();out=a.input.resolve()
    generated=read(out/'PDF_GENERATED.json');review=read(out/'REPORT_ACCEPTANCE.json')
    data=read(out/'DELIVERY_RESULT.json');pdf=Path(generated['pdf'])
    assert data['all_four_present']
    assert review['document_accepted'] is True and review['scientific_review_complete'] is True
    assert review['root_visual_pages']==list(range(1,generated['pages']+1))
    assert review['PDF_sha256']==digest(pdf)==generated['sha256']
    assert review['overall_task_accepted']==data['analysis_final_acceptance_received']
    rows=['|方法|吞吐 tok/s|总耗时 s|TTFT P50 / P95 s|JCT P50 / P95 s|回退|',
          '|---|---:|---:|---:|---:|---:|']
    for arm in ['raw','naive','strong-gg','full-v9']:
        r=data['method_results'][arm];m=r['metrics']
        rows.append(f"|{arm}|{m['output_tokens_per_makespan_s']:.6f}|{m['makespan_s']:.6f}|"
            f"{m['ttft']['p50_s']:.6f} / {m['ttft']['p95_s']:.6f}|"
            f"{m['jct']['p50_s']:.6f} / {m['jct']['p95_s']:.6f}|{r['retractions']}|")
    state='已获分析侧最终DONE' if data['analysis_final_acceptance_received'] else '候审：等待分析侧明确Verdict: DONE'
    text=(f'# H20 TP8 tight220 / CAP180 四组报告\n\n状态：{state}。\n\n'
        f'[中文PDF]({pdf.name}) · [全部实际配置](actual_configurations_full.json) · '
        '[本地原档索引](local_data_index.json) · [方法相对变化](method_comparisons.csv)\n\n'
        +'\n'.join(rows)+'\n\n'
        '统一Node224八张H20、Qwen3.5-122B-A10B、FA3+FlashInfer、冻结220请求/120009输出token；'
        'wire=f39d9ccec0ac1ad47dd8b6eb06d3af0255d0a5db206820f08fdf3f594ba856bd。'
        'GPU KV393216/rank、Mamba197/rank、Host10240MiB/rank（hicache实参8）、SSD180/140/96GiB。\n\n'
        'Raw/Naive/Strong-GG保持原版源码；Full-v9内部AGED-SPF alpha2048，CLI仍为fcfs，'
        '不能宣称四臂内部调度相同。Full-v9 rolling本轮精确准入0，不能将组合收益归因rolling。'
        '原Full Gate14/16，SSD两项false原样保留；分析侧Round18锁定Full，不等于原目标全部完成。\n\n'
        '每方法一轮组合实现，没有独立因果消融、重复显著性或留出负载验证；固定输出token重放不验证文本质量。'
        '客户端SSE chunk间隔不是逐token/kernel时间。cleaner删除量是删除文件逻辑大小，不是物理写入量。\n\n'
        'Full-v5至v8、CAP56/CAP76/旧0.55和230数据仅作历史，不混入四臂主表。'
        'COUNTER_SCOPE_NOTE解释正式220与队列221；SOURCE_METADATA_NOTE记录历史决策JSON的陈旧展示字段，实际源码以READY和SHA为准。\n\n'
        '全部原包已先落地Mac并核整包/payload SHA，再独立QC；完整原档及全部分析已各自LFS发布，'
        '准确Git commit/本地路径见local_data_index.json。本目录包含逐页渲染和人工视觉验收记录。\n')
    (out/'README_中文.md').write_text(text)
    code=out/'report_code';code.mkdir(exist_ok=True)
    for name in ['assemble_four_arm.py','plot_four_arm.py','build_report.py','package_reviewed_report.py','publish_four_arm_report.py','run_with_git_transport.py']:
        shutil.copyfile(HERE/name,code/name)
    names=[]
    for file in out.rglob('*'):
        if not file.is_file():continue
        rel=file.relative_to(out)
        if rel.parts[0] in {'tmp','accepted-release'}:continue
        if file.suffix=='.zip' or file.name in {'ARTIFACT_MANIFEST.json','REPORT_LOCAL_READY.json'}:continue
        names.append(str(rel))
    files={name:dict(bytes=(out/name).stat().st_size,sha256=digest(out/name)) for name in sorted(names)}
    manifest=dict(schema='reviewed_four_arm_report_artifacts_v1',epoch=time.time(),
        PDF=pdf.name,PDF_sha256=digest(pdf),files=files,
        document_accepted=True,overall_task_accepted=data['analysis_final_acceptance_received'])
    write(out/'ARTIFACT_MANIFEST.json',manifest)
    bundle=out/('OmniKVS-H20-四组报告与可复查数据-'+('已验收' if data['analysis_final_acceptance_received'] else '候审')+'.zip')
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name in sorted(names)+['ARTIFACT_MANIFEST.json']:z.write(out/name,arcname=name)
    write(out/'REPORT_LOCAL_READY.json',dict(epoch=time.time(),PDF=str(pdf),PDF_sha256=digest(pdf),
        bundle=str(bundle),bundle_sha256=digest(bundle),
        artifact_manifest_sha256=digest(out/'ARTIFACT_MANIFEST.json'),
        root_visual_pages=review['root_visual_pages'],document_accepted=True,
        overall_task_accepted=data['analysis_final_acceptance_received']))
    print(json.dumps(dict(PDF=str(pdf),bundle=str(bundle),files=len(files)),ensure_ascii=False))

if __name__=='__main__':main()
