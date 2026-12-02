"""Seal the natural phase/full-source configuration against n4's actual mounts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'frontier-service'))
from promotion_service import source_inventory, require


CHANGED = {'missing_execution','missing_decode_graph'}
ADDED = {'phase_resources','query_phase','gg_full_source'}
PROFILE_NEW = {'retire_unused_prefill_outputs','keep_complete_gg_compact_source'}
LAUNCH_FIELDS = (
    'contract_sha256','wire_set_sha256','source_sha256','source_manifest_sha256','model_config_sha256',
    'native_context_tokens','native_cap_tokens','gpu_uuid','image','python','server_cpus','numa_node',
    'window_contract_sha256','client_overlay_sha256',
)


def read(path):
    return json.loads(path.read_bytes())


def settings(run):
    profile,variant,contract = (read(run/f'{n}.json') for n in ('resident-profile','variant','natural-contract'))
    return profile,contract,source_inventory(run,variant,profile)


def matched(control,candidate):
    old,a,stock = settings(control)
    new,b,updated = settings(candidate)
    skip = {'source_sha256',*PROFILE_NEW}
    stripped = lambda p:{k:v for k,v in p.items() if k not in skip}
    require(stripped(old)==stripped(new) and all(new.get(k) is True for k in PROFILE_NEW)
            and new['promote_only_from_free'] and new['charged_full_pages']==0
            and new['native_cap_tokens']==393216
            and new['gpu_scratch_and_decode_graph_cap']==dict(total_bytes=512*2**20,gg_bytes=448*2**20,
                                                            graph_growth_limit=64*2**20,route='1')
            and not new['layer_dma']['source_audit'] and not new['layer_dma']['qualification_observers'],
            'phase overlays changed a common policy, instrumentation or budget')
    require(all(a[k]==b[k] for k in LAUNCH_FIELDS),'historical window, physical GPU or model drift')
    require(updated.keys()-stock.keys()==ADDED and not (stock.keys()-updated.keys())
            and all(stock[k][0]['target']==updated[k][0]['target'] for k in stock)
            and {k for k in stock if stock[k][0]['overlay_sha256']!=updated[k][0]['overlay_sha256']}==CHANGED,
            'source change extends beyond the phase and whole compact source')
    shell=(candidate/'server.sh').read_text().splitlines()
    knobs = ('OSDI_GG_RETIRE_PREFILL_OUTPUT=1','OSDI_GG_KEEP_FULL_COMPRESSED=1','OSDI_LAYER_DMA=1',
             'OSDI_LAYER_DMA_AUDIT_FRAMES=0','OSDI_LAYER_DMA_WARM=0','GPU_TIMING=1')
    require(all(shell.count(f'export {v}')==1 for v in knobs),'natural worker is using a different route or qualifier')
    return dict(native_cap_tokens=new['native_cap_tokens'],budget=new['gpu_scratch_and_decode_graph_cap'],
                native_contract={k:b[k] for k in LAUNCH_FIELDS},candidate_adapter_sha256=b['candidate_adapter_sha256'],
                flags=knobs,source_sha256={k:dict(status='added' if k in ADDED else 'changed' if k in CHANGED else 'identical',
                    mounted_overlay=entry[0]['overlay_sha256'], target=entry[0]['target'],
                    path=str(entry[1].relative_to(candidate)),
                    n4_overlay=stock[k][0]['overlay_sha256'] if k in stock else None) for k,entry in sorted(updated.items())})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('control','candidate','out'):
        parser.add_argument(name,type=Path)
    opts=parser.parse_args()
    require((opts.control/'arm-drained').is_file() and not any((opts.candidate/f).exists()
             for f in ('ready.json','container-id','server.log','arm-drained')),
            'preflight must start from a fresh CPU-only preparation and a drained n4')
    receipt=matched(opts.control,opts.candidate)
    require(len(receipt['source_sha256'])==32,'expected n4 plus three phase worker modules')
    receipt.update(status='QUERY_PHASE_NATURAL_MATCHED_CPU_PREFLIGHT_PASS',gpu_started=False,
                   n4=opts.control.name,prepared=opts.candidate.name,
                   analyzer_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    with opts.out.open('x') as f:
        json.dump(receipt,f,indent=2)
        f.write('\n')
    print(receipt['status'],len(receipt['source_sha256']))
