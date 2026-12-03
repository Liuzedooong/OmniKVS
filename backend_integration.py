"""Apply the pinned reference to an exclusively materialized worker, before resealing."""
from pathlib import Path
import hashlib,json,shutil,sys
HERE=Path(__file__).resolve().parent
REF=HERE/'backend-study/fa3-flashinfer'
sys.path.insert(0,str(REF))
import patch_worker as p
update_server_args=p.update_server_args

def patch_materialized(work, arm, destination):
    site=work/'env/sglang/lib/python3.12/site-packages/sglang/srt'
    launch=work/'worker/launch-sources'
    edits=[]
    if arm=='full':
        edits += [(site/'layers/attention/triton_backend.py',p.patch_full_triton_backend),
                  (site/'model_executor/runner/decode_cuda_graph_runner.py',p.patch_full_decode_runner),
                  (launch/'resident/triton_backend.py',p.patch_full_triton_backend),
                  (launch/'decode-graph/decode_cuda_graph_runner.py',p.patch_full_decode_runner),
                  (launch/'multi_worker.py',p.patch_full_multi_worker),
                  (launch/'rolling_private.py',p.patch_full_rolling_private),
                  (launch/'ceiling_guard.py',p.patch_full_ceiling_guard),
                  (launch/'rolling_capacity_cost.py',p.patch_full_rolling_capacity_cost),
                  (site/'managers/scheduler.py',p.patch_full_scheduler)]
    else:
        edits += [(site/'layers/attention/triton_backend.py',p.patch_stock_triton_backend),
                  (site/'model_executor/runner/decode_cuda_graph_runner.py',p.patch_stock_decode_runner)]
    edits += [(site/'model_executor/runner/prefill_cuda_graph_runner.py',p.patch_prefill_runner),
              (site/'layers/attention/linear/gdn_backend.py',p.patch_gdn_backend),
              (site/'layers/attention/linear/kernels/gdn_flashinfer.py',p.patch_gdn_flashinfer)]
    hashes=[]
    for path,fn in edits:
        old=path.read_text();new=fn(old);compile(new,str(path),'exec')
        path.write_text(new)
        hashes.append({'path':str(path.relative_to(work)),'patcher':fn.__name__,
                       'before_sha256':hashlib.sha256(old.encode()).hexdigest(),
                       'after_sha256':hashlib.sha256(new.encode()).hexdigest()})
    target=work/'worker/backend-study';target.mkdir(exist_ok=False)
    for name in ['backend_study_fa3.py','backend_study_gdn_decode.py','backend_study_gdn_prefill.py']:
        shutil.copyfile(REF/name,target/name)
    record={'reference':'fc8132b288ec69d19f6bf565d4bd1d5bf6311860','arm':arm,'patches':hashes,
            'helpers':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in target.iterdir()},
            'scope':'candidate requires GPU qualification; shared backend in all four arms; Full also includes the reference control-plane patches'}
    (destination/'backend-patches.json').write_text(json.dumps(record,indent=2)+'\n')
