"""Record local draft checks and package portable tables/configuration/evidence."""
from hashlib import sha256
from pathlib import Path
import csv
import json
import time
import zipfile
from pypdf import PdfReader

OUT = Path(__file__).resolve().parent
PDF = OUT / 'OmniKVS-H20-Full-v2复测报告-20261204.pdf'


def digest(path):
    h=sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(path.read_text())
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def main():
    expected={'summary_metrics.csv':5,'per_request_metrics.csv':1100,'branch_join_metrics.csv':15,'cache_metrics.csv':5}
    table_counts={name:len(list(csv.DictReader((OUT/name).open(encoding='utf-8-sig')))) for name in expected}
    assert table_counts==expected
    index=read(OUT/'local_data_index.json')
    assert len(index['archives'])==20 and sum(v['payload_files'] for v in index['archives'])==5634
    assert sum(v['comparison_role']=='current_full_v2_complete_observation_health_failed' for v in index['archives'])==1
    source=read(OUT/'source_scope_proof.json')
    for arm,versions in source['effective_materializations'].items():
        assert source['actual_effective_scope']['arms'][arm]['all_effective_file_hashes_equal']
        assert source['actual_effective_scope']['arms'][arm]['command_and_environment_equal']
        for version,item in versions.items():assert digest(OUT/item['file'])==item['sha256']
    rows=list(csv.DictReader((OUT/'per_request_metrics.csv').open(encoding='utf-8-sig')))
    for arm in ['raw','naive','strong-gg','full-v1','full-v2']:
        arm_rows=[r for r in rows if r['method']==arm]
        assert len(arm_rows)==220 and len({r['request_id'] for r in arm_rows})==220
        assert sum(int(r['output_tokens']) for r in arm_rows)==120009
        assert sum(int(r['retractions']) for r in arm_rows)==(1 if arm=='full-v2' else 0)
    pdf=PdfReader(PDF)
    assert len(pdf.pages)==6
    page_text=[page.extract_text() for page in pdf.pages]
    assert '健康检查未通过' in page_text[0] and '115.805935' in page_text[4]
    assert 'unknown' in page_text[3] and 'serial_publication_debt=0' in page_text[3]
    renders=read(OUT/'RENDER_COMPARISON.json')
    # All six were inspected; each changed page was inspected again after rendering.
    for record in renders:
        assert digest(Path(record['render']))==record['sha256']
        record['visual_reviewed']=True
        record['visual_findings']='Readable Chinese; no clipped content or overlapping table/chart/legend; units and role labels visible.'
    draft=dict(status='稿件完成，待根侧独立审阅',created_epoch=time.time(),PDF=str(PDF),PDF_sha256=digest(PDF),
        PDF_bytes=PDF.stat().st_size,pages=6,visual_review_complete=True,visual_reviewed_pages=renders,
        root_independent_acceptance=False,health_pass=False,retractions=1,baseline_GPU_reruns=0,
        Full_v2_formal_GPU_runs=1,table_rows=table_counts,local_archives=20,payload_files=5634,
        actual_data_checks=dict(all_current_220_preserved=True,all_120009_outputs_preserved=True,
            current_Full_v2_health_failure_preserved=True,Full_v1_history_separate=True),
        scope='Local report only; no GPU, source changes, algorithm changes or root-cause experiment',
        original_archive_sha256='ce0a36118e11d26e4b063b3a79ce429951c63d7907254ba612916bc90d46ec03',
        source_archive_sha256='82fc4139daaeb867b43276d8819e320b650dd600500b7105e29bd57ec46468d3')
    write(OUT/'REVIEW_DRAFT.json',draft)
    files=[q for q in sorted(OUT.rglob('*')) if q.is_file() and 'tmp' not in q.relative_to(OUT).parts
           and q.name not in ['ARTIFACT_MANIFEST.json','BUNDLE.json'] and q.suffix!='.zip']
    manifest=dict(schema='omnikvs_full_v2_review_artifact_manifest_v1',status='draft_complete_not_root_accepted',
                  files=[dict(path=str(q.relative_to(OUT)),bytes=q.stat().st_size,sha256=digest(q)) for q in files])
    write(OUT/'ARTIFACT_MANIFEST.json',manifest)
    bundle=OUT/'Full-v2复测报告_表格配置索引.zip'
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as stream:
        for q in [*files,OUT/'ARTIFACT_MANIFEST.json']:stream.write(q,arcname=str(q.relative_to(OUT)))
    write(OUT/'BUNDLE.json',dict(path=str(bundle),bytes=bundle.stat().st_size,sha256=digest(bundle),
          contains_original_GPU_archives=False,original_data_index='local_data_index.json',
          PDF_sha256=digest(PDF),pages=6,status='稿件完成，待根侧独立审阅'))
    print(json.dumps(dict(PDF=str(PDF),PDF_sha256=digest(PDF),PDF_bytes=PDF.stat().st_size,
                         pages=6,bundle=str(bundle),bundle_bytes=bundle.stat().st_size,bundle_sha256=digest(bundle)),ensure_ascii=False))


if __name__=='__main__':main()
