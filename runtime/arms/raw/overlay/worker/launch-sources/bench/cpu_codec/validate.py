#!/usr/bin/env python3
"""Byte compatibility, boundary, CRC and concurrency checks, CPU-only."""
import argparse, concurrent.futures, ctypes as C, hashlib, importlib.util, json, os, pathlib, sys
import numpy as np

ROOT=pathlib.Path(__file__).resolve().parent
class Job(C.Structure):
    _fields_=[('raw',C.c_uint64),('encoded',C.c_uint64),('count',C.c_uint64),('dtype',C.c_int32),('reserved',C.c_int32)]

def load(path):
    lib=C.CDLL(str(path))
    for n in ['rev3_encode_int4','rev3_decode_int4']:
        fn=getattr(lib,n);fn.argtypes=[C.POINTER(Job),C.c_int,C.c_int];fn.restype=C.c_int
    if hasattr(lib,'rev3_int4_supported'):
        lib.rev3_int4_supported.argtypes=[C.c_int];lib.rev3_int4_supported.restype=C.c_int
        for n in ['rev3_encode_int4_isa','rev3_decode_int4_isa']:
            fn=getattr(lib,n);fn.argtypes=[C.POINTER(Job),C.c_int,C.c_int,C.c_int];fn.restype=C.c_int
    return lib

def f32_to_bf16(x):
    b=np.asarray(x,dtype=np.float32).view(np.uint32)
    special=(b&np.uint32(0x7f800000))==np.uint32(0x7f800000)
    r=b+np.uint32(0x7fff)+((b>>16)&1)
    return np.where(special,b>>16,r>>16).astype(np.uint16)

def main():
    p=argparse.ArgumentParser();p.add_argument('--reference',required=True)
    p.add_argument('--baseline-module',required=True);p.add_argument('--library',default=str(ROOT/'libcpu_int4.so'))
    p.add_argument('--output');a=p.parse_args()
    old=load(a.reference);new=load(a.library)
    modes=[x for x in [0,2,5] if new.rev3_int4_supported(x)]
    rng=np.random.default_rng(20261117)
    cases=[]
    for dtype in [1,2]:
      for kind in ['normal','zero','ties','extreme','nonfinite','bits']:
        for groups in [1,3,31,256]:
          n=256*groups
          if kind=='normal':x=rng.normal(size=n).astype(np.float32)*np.float32(2.3)
          elif kind=='zero':x=np.zeros(n,np.float32);x[1::2]=-np.float32(0)
          elif kind=='ties':
            x=np.resize(np.arange(-7,7.5,.5,dtype=np.float32),n);x[::256]=7
          elif kind=='extreme':
            vals=np.array([0,-0.0,np.finfo(np.float32).tiny,np.nextafter(np.float32(0),np.float32(1)),np.finfo(np.float32).max,-np.finfo(np.float32).max],np.float32)
            x=np.resize(vals,n)
          elif kind=='nonfinite':x=np.resize(np.array([np.nan,np.inf,-np.inf,1,-1,0],np.float32),n)
          else:x=rng.integers(0,2**32,size=n,dtype=np.uint32).view(np.float32)
          raw=f32_to_bf16(x) if dtype==1 else x.copy()
          cases.append((dtype,kind,raw))
    checks=0
    def exercise(items,isa,threads):
      nonlocal checks
      frames=[];dst=[];jobs=[];oldjobs=[];oldframes=[]
      for dtype,kind,raw in items:
        n=raw.size;size=4096+n//2+4*(n//256)
        f=np.full(size+64,0xa5,np.uint8);of=f.copy()
        # 32-byte prefix/suffix guards catch payload overruns; header stays untouched.
        jobs.append(Job(raw.ctypes.data,f.ctypes.data+32,n,dtype,0))
        oldjobs.append(Job(raw.ctypes.data,of.ctypes.data+32,n,dtype,0))
        frames.append(f);oldframes.append(of)
      arr=(Job*len(jobs))(*jobs);oarr=(Job*len(oldjobs))(*oldjobs)
      assert old.rev3_encode_int4(oarr,len(items),threads)==0
      assert new.rev3_encode_int4_isa(arr,len(items),threads,isa)==0
      for k,(f,of) in enumerate(zip(frames,oldframes)):
        if not np.array_equal(f,of):
          idx=np.flatnonzero(f!=of)
          raise AssertionError(('encode',items[k][0:2],isa,threads,int(idx[0]),int(f[idx[0]]),int(of[idx[0]])))
      dj=[];odj=[];outs=[];oouts=[]
      for (dtype,kind,raw),f in zip(items,frames):
        out=np.full(raw.nbytes+64,0xb7,np.uint8);oo=out.copy()
        dj.append(Job(out.ctypes.data+32,f.ctypes.data+32,raw.size,dtype,0));odj.append(Job(oo.ctypes.data+32,f.ctypes.data+32,raw.size,dtype,0))
        outs.append(out);oouts.append(oo)
      assert old.rev3_decode_int4((Job*len(dj))(*odj),len(dj),threads)==0
      assert new.rev3_decode_int4_isa((Job*len(dj))(*dj),len(dj),threads,isa)==0
      for k,(out,oo) in enumerate(zip(outs,oouts)):
        if not np.array_equal(out,oo):
          idx=np.flatnonzero(out!=oo)
          raise AssertionError(('decode',items[k][0:2],isa,threads,int(idx[0]),int(out[idx[0]]),int(oo[idx[0]])))
      checks+=2*len(items)
    for isa in modes:
      for threads in [1,2,8]:
        for item in cases:exercise([item],isa,threads)
        exercise(cases,isa,threads)
    # Independent callers and independent output frames on the same DSO.
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
      list(pool.map(lambda i:exercise(cases[i*8:(i+1)*8],modes[-1],2),range(4)))
    for isa in modes:
      arr=(Job*1)(Job(0,0,256,1,0))
      assert new.rev3_encode_int4_isa(arr,1,1,isa)==-2
      assert new.rev3_decode_int4_isa(arr,1,0,isa)==-1
    # Use the real Python header and real frozen CRC implementation unchanged.
    module=pathlib.Path(a.baseline_module).resolve();sys.path.insert(0,str(module.parent))
    spec=importlib.util.spec_from_file_location('frozen_int4_codec_for_validation',module)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    codec=mod.BatchCodec4(threads=2,library=a.library)
    crc_checks=0
    for dtype,_,raw in [cases[0],cases[len(cases)//2]]:
      layout=mod.layout(raw.nbytes,dtype);frame=np.zeros(layout.encoded_bytes,np.uint8);out=np.zeros_like(raw)
      codec.encode_many([(raw.ctypes.data,frame.ctypes.data,raw.nbytes,dtype)])
      codec.check_many([(frame.ctypes.data,raw.nbytes,dtype)])
      codec.decode_many([(frame.ctypes.data,out.ctypes.data,raw.nbytes,dtype)])
      frame[4096]^=1
      try:codec.decode_many([(frame.ctypes.data,out.ctypes.data,raw.nbytes,dtype)])
      except ValueError:crc_checks+=1
      else:raise AssertionError('corrupted payload accepted')
    result={'status':'PASS','cases':len(cases),'byte_comparisons':checks,'isa_modes':modes,'threads':[1,2,8],'crc_corruption_rejections':crc_checks,
       'reference_sha256':hashlib.sha256(pathlib.Path(a.reference).read_bytes()).hexdigest(),'library_sha256':hashlib.sha256(pathlib.Path(a.library).read_bytes()).hexdigest(),'affinity':sorted(os.sched_getaffinity(0)),
       'scope':'Exact encoded payload/scales and decoded bytes versus frozen native library; headers/CRC exercised through frozen Python wrapper; no model quality claim'}
    if a.output:pathlib.Path(a.output).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
if __name__=='__main__':main()
