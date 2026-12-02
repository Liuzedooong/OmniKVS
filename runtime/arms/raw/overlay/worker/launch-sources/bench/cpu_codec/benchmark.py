#!/usr/bin/env python3
"""CPU-only, same-data old/new native and full CRC/header benchmarks.

Run each thread count in a fresh process with a matching physical-core cpuset.
Allocation/random generation/first touch are outside measured intervals.
"""
import argparse, concurrent.futures, ctypes as C, hashlib, importlib.util
import json, os, pathlib, statistics, sys, time
import numpy as np
from validate import Job, load, f32_to_bf16

ROOT=pathlib.Path(__file__).resolve().parent
SHAPES={'kv1':(1,8*1024**2,1),'kv16':(1,8*1024**2,16),
        'recurrent1':(2,144*1024**2,1),'recurrent4':(2,144*1024**2,4)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',required=True);p.add_argument('--baseline-module',required=True)
    p.add_argument('--library',default=str(ROOT/'libcpu_int4.so'))
    p.add_argument('--threads',type=int,required=True,help='total physical-core thread budget')
    p.add_argument('--workers',type=int,default=1,help='independent callers; whole frames distributed to callers')
    p.add_argument('--shapes',default=','.join(SHAPES));p.add_argument('--repetitions',type=int,default=7)
    p.add_argument('--warmup',type=int,default=2);p.add_argument('--output',required=True)
    a=p.parse_args()
    if a.threads%a.workers or a.threads<a.workers:raise ValueError('threads must divide evenly into workers')
    affinity=sorted(os.sched_getaffinity(0))
    if len(affinity)!=a.threads:raise ValueError(f'expected exactly {a.threads} cpuset CPUs, got {affinity}')
    shapes=a.shapes.split(',')
    if any(x not in SHAPES for x in shapes):raise ValueError('unknown shape')
    module=pathlib.Path(a.baseline_module).resolve();sys.path.insert(0,str(module.parent))
    spec=importlib.util.spec_from_file_location('frozen_int4_codec_for_benchmark',module)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    libs={'baseline':load(a.reference),'optimized':load(a.library)}
    libraries={'baseline':a.reference,'optimized':a.library}
    threads=a.threads//a.workers
    codecs={label:[mod.BatchCodec4(threads=threads,library=path) for _ in range(a.workers)] for label,path in libraries.items()}
    libs['optimized'].rev3_int4_isa.restype=C.c_int
    result={'schema':'osdi_cpu_int4_benchmark_v1','threads_total':a.threads,'workers':a.workers,
      'threads_per_worker':threads,'affinity':affinity,'isa':libs['optimized'].rev3_int4_isa(),
      'omp_wait_policy':os.getenv('OMP_WAIT_POLICY'),'repetitions':a.repetitions,'warmup':a.warmup,
      'library_sha256':{k:hashlib.sha256(pathlib.Path(v).read_bytes()).hexdigest() for k,v in libraries.items()},
      'format':'original group256 payload, original BatchCodec4 header/CRC, no copy/CRC removal',
      'input':'deterministic finite normal; actual measured BF16 KV 8MiB and FP32 recurrent 144MiB frame sizes',
      'cache_policy':'reuse frame buffers after warmup; report this as warm CPU codec throughput, no model/GPU claim',
      'rows':[]}
    rng=np.random.default_rng(20261117)
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
      for shape in shapes:
        dtype,nbytes,frames=SHAPES[shape];elem={1:2,2:4}[dtype]
        raw=[];encoded=[];decoded=[]
        layout=mod.layout(nbytes,dtype)
        for _ in range(frames):
          if dtype==2:x=rng.standard_normal(nbytes//4,dtype=np.float32)
          else:
            x=np.empty(nbytes//2,np.uint16)
            for begin in range(0,x.size,1024**2):
              n=min(1024**2,x.size-begin)
              x[begin:begin+n]=f32_to_bf16(rng.standard_normal(n,dtype=np.float32))
          raw.append(x);encoded.append(np.zeros(layout.encoded_bytes,np.uint8));decoded.append(np.zeros_like(x))
        groups=[list(range(i,frames,a.workers)) for i in range(a.workers)]
        eitems=[[(raw[k].ctypes.data,encoded[k].ctypes.data,nbytes,dtype) for k in g] for g in groups]
        ditems=[[(encoded[k].ctypes.data,decoded[k].ctypes.data,nbytes,dtype) for k in g] for g in groups]
        ejobs=[(Job*len(g))(*[Job(raw[k].ctypes.data,encoded[k].ctypes.data,nbytes//elem,dtype,0) for k in g]) for g in groups]
        djobs=[(Job*len(g))(*[Job(decoded[k].ctypes.data,encoded[k].ctypes.data,nbytes//elem,dtype,0) for k in g]) for g in groups]
        # Full original wrapper initializes headers and CRC; unchanged kernels use same buffers.
        for i in range(a.workers):codecs['baseline'][i].encode_many(eitems[i])
        reference_payload=[hashlib.sha256(x).hexdigest() for x in encoded]
        for i in range(a.workers):codecs['optimized'][i].encode_many(eitems[i])
        assert reference_payload==[hashlib.sha256(x).hexdigest() for x in encoded], 'benchmark payload mismatch'
        def call(label,stage,direction,i):
          if not groups[i]:return {'kernel_s':0.,'crc_s':0.,'header_s':0.}
          if stage=='full':return getattr(codecs[label][i],direction+'_many')(eitems[i] if direction=='encode' else ditems[i])
          t=time.perf_counter();arr=ejobs[i] if direction=='encode' else djobs[i]
          rc=getattr(libs[label],'rev3_'+direction+'_int4')(arr,len(arr),threads)
          if rc:raise RuntimeError(rc)
          return {'kernel_s':time.perf_counter()-t,'crc_s':0.,'header_s':0.}
        def timed(label,stage,direction):
          t=time.perf_counter()
          if a.workers==1:parts=[call(label,stage,direction,0)]
          else:parts=list(pool.map(lambda i:call(label,stage,direction,i),range(a.workers)))
          dt=time.perf_counter()-t
          return {'wall_s':dt,**{k+'_max':max(x[k] for x in parts) for k in ['kernel_s','crc_s','header_s']},
             **{k+'_sum':sum(x[k] for x in parts) for k in ['kernel_s','crc_s','header_s']}}
        for stage in ['kernel','full']:
          for direction in ['encode','decode']:
            samples={k:[] for k in libs}
            for repeat in range(a.warmup+a.repetitions):
              order=['baseline','optimized'] if repeat%2==0 else ['optimized','baseline']
              for label in order:
                timing=timed(label,stage,direction)
                if repeat>=a.warmup:samples[label].append(timing)
            med={label:statistics.median(x['wall_s'] for x in ss) for label,ss in samples.items()}
            for label,ss in samples.items():
              row={'shape':shape,'dtype':dtype,'frames':frames,'raw_bytes_per_frame':nbytes,
                'encoded_bytes_per_frame':layout.encoded_bytes,'active_workers':sum(bool(g) for g in groups),
                'stage':stage,'direction':direction,'policy':label,'wall_s_median':med[label],
                'raw_GBps':frames*nbytes/med[label]/1e9,'speedup_vs_baseline':med['baseline']/med[label],
                'components_median':{k:statistics.median(x[k] for x in ss) for k in ss[0] if k!='wall_s'},'samples':ss}
              result['rows'].append(row)
              print(json.dumps({k:row[k] for k in ['shape','stage','direction','policy','wall_s_median','raw_GBps','speedup_vs_baseline']}),flush=True)
            pathlib.Path(a.output).write_text(json.dumps(result,indent=2)+'\n')
        del raw,encoded,decoded,x
    print(json.dumps({'status':'DONE','output':a.output,'rows':len(result['rows'])}),flush=True)

if __name__=='__main__':main()
