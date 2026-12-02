#!/usr/bin/env python3
"""Compile the isolated exact-format SIMD kernel; never changes old backends."""
import argparse, hashlib, json, os, pathlib, subprocess, tempfile

ROOT = pathlib.Path(__file__).resolve().parent
FLAGS = ['-std=c++17', '-O3', '-fPIC', '-shared', '-fopenmp',
         '-fno-fast-math', '-ffp-contract=off']

def main():
    p=argparse.ArgumentParser();p.add_argument('--compiler',default=os.getenv('CXX','g++'))
    p.add_argument('--output',default=str(ROOT/'libcpu_int4.so'));a=p.parse_args()
    out=pathlib.Path(a.output).resolve();out.parent.mkdir(parents=True,exist_ok=True)
    src=ROOT/'rev3_int4_simd.cpp'
    before=hashlib.sha256(src.read_bytes()).hexdigest()
    temporary=out.with_name(out.name+'.building-'+str(os.getpid()))
    cmd=[a.compiler,*FLAGS,str(src),'-o',str(temporary)]
    subprocess.run(cmd,check=True)
    if hashlib.sha256(src.read_bytes()).hexdigest()!=before:
        raise RuntimeError('source changed during build')
    os.replace(temporary,out)
    manifest={'schema':'osdi_cpu_codec_v1','policy':'optimized',
       'source':'bench/cpu_codec/'+src.name,'source_sha256':before,
       'library_source':'bench/cpu_codec/'+out.name,'library_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),
       'compiler':subprocess.check_output([a.compiler,'--version'],text=True).splitlines()[0],
       'flags':FLAGS,'abi':'rev3_int4_v1',
       'abi_detail':'Job4 uint64 raw,encoded,count; int32 dtype,reserved; old entrypoints unchanged',
       'format':'HICINT4 version1 group256 symmetric [-7,7], interleaved nibbles, FP32 scales, unchanged header/CRC',
       'isa_policy':'auto AVX512F/BW/DQ/VL, else AVX2, else scalar; REV3_INT4_ISA override',
       'algorithm':'exact division and MXCSR current rounding; BF16 integer RNE; one OMP team across batch'}
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest))
if __name__=='__main__':main()
