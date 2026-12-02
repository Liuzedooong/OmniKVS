// Format-compatible INT8 group codec. Build: c++ -O3 -std=c++17 -fPIC -shared
// -fopenmp rev2_codec_cpu.cpp -lz -o build/librev2_codec.so
// No global thread/runtime setting is changed. Jobs are independent frames.
#include <immintrin.h>
#include <omp.h>
#include <zlib.h>
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

struct Job { uint64_t raw, encoded, count; int32_t dtype, reserved; };
struct Task { int job; int64_t begin, end; };
constexpr int64_t GROUP=256, TASK_GROUPS=128;
constexpr int64_t HEADER_BYTES=4096, CRC_CHUNK=262144;
#define A2 __attribute__((target("avx2")))
#define A5 __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))

A2 static inline __m256 load8(const void *p, int64_t i, int dtype) {
  if(dtype==2) return _mm256_loadu_ps((const float*)p+i);
  auto w=_mm_loadu_si128((const __m128i*)((const uint16_t*)p+i));
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w),16));
}
A2 static inline void store8(void *p,int64_t i,int dtype,__m256 v) {
  if(dtype==2) { _mm256_storeu_ps((float*)p+i,v); return; }
  auto b=_mm256_castps_si256(v);
  auto lsb=_mm256_and_si256(_mm256_srli_epi32(b,16),_mm256_set1_epi32(1));
  b=_mm256_add_epi32(b,_mm256_add_epi32(_mm256_set1_epi32(0x7fff),lsb));
  b=_mm256_srli_epi32(b,16);
  auto packed=_mm_packus_epi32(_mm256_castsi256_si128(b),_mm256_extracti128_si256(b,1));
  _mm_storeu_si128((__m128i*)((uint16_t*)p+i),packed);
}
A2 static int encode2(const Job &j,int64_t start,int64_t end,bool reciprocal) {
  auto source=(const void*)j.raw;
  auto q=(int8_t*)(j.encoded+HEADER_BYTES);
  auto scales=(float*)(q+j.count);
  auto abs_mask=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  auto inf=_mm256_set1_ps(INFINITY);
  for(int64_t g=start;g<end;++g) {
    __m256 maximum=_mm256_setzero_ps(); int bad=0;
    for(int k=0;k<GROUP;k+=8) {
      auto a=_mm256_and_ps(load8(source,g*GROUP+k,j.dtype),abs_mask);
      bad|=_mm256_movemask_ps(_mm256_cmp_ps(a,inf,_CMP_NLT_UQ));
      maximum=_mm256_max_ps(maximum,a);
    }
    alignas(32) float tmp[8]; _mm256_store_ps(tmp,maximum);
    float mx=0.f;for(float x:tmp) mx=std::max(mx,x);
    float scale=mx==0.f?1.f:mx/127.f;
    if(bad || !(scale>0.f) || !std::isfinite(scale)) return 1;
    scales[g]=scale; auto s=_mm256_set1_ps(scale);
    const float inverse=reciprocal?1.f/scale:1.f;
    const bool multiply=reciprocal&&std::isfinite(inverse);
    const auto inv=_mm256_set1_ps(inverse);
    for(int k=0;k<GROUP;k+=8) {
      auto input=load8(source,g*GROUP+k,j.dtype);
      auto v=multiply?_mm256_mul_ps(input,inv):_mm256_div_ps(input,s);
      v=_mm256_max_ps(_mm256_set1_ps(-127.f),_mm256_min_ps(_mm256_set1_ps(127.f),v));
      auto iv=_mm256_cvtps_epi32(v);
      auto a=_mm_packs_epi32(_mm256_castsi256_si128(iv),_mm256_extracti128_si256(iv,1));
      auto b=_mm_packs_epi16(a,_mm_setzero_si128());
      _mm_storel_epi64((__m128i*)(q+g*GROUP+k),b);
    }
  }
  return 0;
}
A2 static int decode2(const Job &j,int64_t start,int64_t end) {
  auto q=(const int8_t*)(j.encoded+HEADER_BYTES); auto s=(const float*)(q+j.count);
  for(int64_t g=start;g<end;++g) {
    if(!(s[g]>0.f)||!std::isfinite(s[g])) return 1;
    auto scale=_mm256_set1_ps(s[g]);
    for(int k=0;k<GROUP;k+=8) {
      auto v=_mm_loadl_epi64((const __m128i*)(q+g*GROUP+k));
      auto x=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v)),scale);
      store8((void*)j.raw,g*GROUP+k,j.dtype,x);
    }
  }
  return 0;
}
A5 static inline __m512 load16(const void *p,int64_t i,int dtype) {
  if(dtype==2) return _mm512_loadu_ps((const float*)p+i);
  auto w=_mm256_loadu_si256((const __m256i*)((const uint16_t*)p+i));
  return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(w),16));
}
A5 static int encode5(const Job &j,int64_t start,int64_t end,bool reciprocal) {
  auto source=(const void*)j.raw;auto q=(int8_t*)(j.encoded+HEADER_BYTES);
  auto scales=(float*)(q+j.count);
  for(int64_t g=start;g<end;++g) {
    __m512 maximum=_mm512_setzero_ps();__mmask16 bad=0;
    for(int k=0;k<GROUP;k+=16) {
      auto a=_mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(load16(source,g*GROUP+k,j.dtype)),_mm512_set1_epi32(0x7fffffff)));
      bad|=_mm512_cmp_ps_mask(a,_mm512_set1_ps(INFINITY),_CMP_NLT_UQ);
      maximum=_mm512_max_ps(maximum,a);
    }
    float mx=_mm512_reduce_max_ps(maximum),scale=mx==0.f?1.f:mx/127.f;
    if(bad || !(scale>0.f) || !std::isfinite(scale)) return 1;
    scales[g]=scale;auto s=_mm512_set1_ps(scale);
    const float inverse=reciprocal?1.f/scale:1.f;
    const bool multiply=reciprocal&&std::isfinite(inverse);
    const auto inv=_mm512_set1_ps(inverse);
    for(int k=0;k<GROUP;k+=16) {
      auto input=load16(source,g*GROUP+k,j.dtype);
      auto v=multiply?_mm512_mul_ps(input,inv):_mm512_div_ps(input,s);
      v=_mm512_max_ps(_mm512_set1_ps(-127.f),_mm512_min_ps(_mm512_set1_ps(127.f),v));
      auto b=_mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(v));
      _mm_storeu_si128((__m128i*)(q+g*GROUP+k),b);
    }
  }
  return 0;
}
A5 static int decode5(const Job &j,int64_t start,int64_t end) {
  auto q=(const int8_t*)(j.encoded+HEADER_BYTES);auto scales=(const float*)(q+j.count);
  for(int64_t g=start;g<end;++g) {
    if(!(scales[g]>0.f)||!std::isfinite(scales[g])) return 1;
    auto scale=_mm512_set1_ps(scales[g]);
    for(int k=0;k<GROUP;k+=16) {
      auto v=_mm_loadu_si128((const __m128i*)(q+g*GROUP+k));
      auto x=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v)),scale);
      if(j.dtype==2) _mm512_storeu_ps((float*)j.raw+g*GROUP+k,x);
      else {
        auto b=_mm512_castps_si512(x);
        auto lsb=_mm512_and_si512(_mm512_srli_epi32(b,16),_mm512_set1_epi32(1));
        b=_mm512_add_epi32(b,_mm512_add_epi32(_mm512_set1_epi32(0x7fff),lsb));
        auto h=_mm512_cvtusepi32_epi16(_mm512_srli_epi32(b,16));
        _mm256_storeu_si256((__m256i*)((uint16_t*)j.raw+g*GROUP+k),h);
      }
    }
  }
  return 0;
}
extern "C" int rev2_has_avx512() {
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx512f")&&__builtin_cpu_supports("avx512bw")&&__builtin_cpu_supports("avx512dq")&&__builtin_cpu_supports("avx512vl");
}
static int run(Job *jobs,int nj,int threads,int isa,bool encode,bool reciprocal=false) {
  if(nj<0||threads<1||isa<0||isa>2||!jobs) return -1;
  if(fegetround()!=FE_TONEAREST||(_mm_getcsr()&_MM_ROUND_MASK)!=_MM_ROUND_NEAREST) return -2;
  if(isa==2&&!rev2_has_avx512()) return -3;
  bool wide=isa==2||(isa==0&&rev2_has_avx512());
  std::vector<Task> tasks;
  for(int i=0;i<nj;++i) {
    const auto &j=jobs[i];
    if(!j.raw||!j.encoded||j.count==0||j.count%GROUP||(j.dtype!=1&&j.dtype!=2)||j.reserved) return -4;
    for(int64_t a=0;a<(int64_t)j.count/GROUP;a+=TASK_GROUPS)
      tasks.push_back({i,a,std::min(a+TASK_GROUPS,(int64_t)j.count/GROUP)});
  }
  int invalid=0;
  #pragma omp parallel for schedule(static) num_threads(threads) reduction(|:invalid)
  for(int64_t t=0;t<(int64_t)tasks.size();++t) {
    const auto &task=tasks[t];const auto &j=jobs[task.job];
    invalid|=wide?(encode?encode5(j,task.begin,task.end,reciprocal):decode5(j,task.begin,task.end)):
                  (encode?encode2(j,task.begin,task.end,reciprocal):decode2(j,task.begin,task.end));
  }
  return invalid?-5:0;
}
extern "C" int rev2_encode(Job *jobs,int nj,int threads,int isa) { return run(jobs,nj,threads,isa,true); }
extern "C" int rev2_encode_reciprocal(Job *jobs,int nj,int threads,int isa) { return run(jobs,nj,threads,isa,true,true); }
extern "C" int rev2_decode(Job *jobs,int nj,int threads,int isa) { return run(jobs,nj,threads,isa,false); }

// CRC remains the existing IEEE/zlib polynomial, including chunk combination.
// Parallelizing chunks retains the on-disk format and integrity protection.
extern "C" int rev2_crc(const uint64_t *ptrs,const uint64_t *sizes,uint32_t *out,int nj,int threads) {
  if(!ptrs||!sizes||!out||nj<0||threads<1) return -1;
  struct CTask { int job;uint64_t offset,size; };
  std::vector<CTask> tasks;std::vector<size_t> starts(nj+1);
  for(int j=0;j<nj;++j) {
    starts[j]=tasks.size();
    if(!ptrs[j]||!sizes[j]) return -2;
    for(uint64_t b=0;b<sizes[j];b+=CRC_CHUNK)
      tasks.push_back({j,b,std::min<uint64_t>(CRC_CHUNK,sizes[j]-b)});
  }
  starts[nj]=tasks.size();std::vector<uint32_t> crcs(tasks.size());
  #pragma omp parallel for schedule(static) num_threads(threads)
  for(int64_t t=0;t<(int64_t)tasks.size();++t) {
    const auto &x=tasks[t];
    crcs[t]=crc32_z(0,(const Bytef*)(ptrs[x.job]+x.offset),x.size);
  }
  for(int j=0;j<nj;++j) {
    uint32_t crc=0;
    for(size_t t=starts[j];t<starts[j+1];++t)
      crc=(uint32_t)crc32_combine(crc,crcs[t],(z_off_t)tasks[t].size);
    out[j]=crc;
  }
  return 0;
}
// Copy reference using the same explicit thread budget, object batching, and task grain.
extern "C" int rev2_copy(const uint64_t *src,const uint64_t *dst,const uint64_t *sizes,int nj,int threads) {
  if(!src||!dst||!sizes||nj<0||threads<1) return -1;
  struct CTask { int job;uint64_t offset,size; };std::vector<CTask> tasks;
  for(int j=0;j<nj;++j) {
    if(!src[j]||!dst[j]||!sizes[j]) return -2;
    for(uint64_t b=0;b<sizes[j];b+=CRC_CHUNK) tasks.push_back({j,b,std::min<uint64_t>(CRC_CHUNK,sizes[j]-b)});
  }
  #pragma omp parallel for schedule(static) num_threads(threads)
  for(int64_t t=0;t<(int64_t)tasks.size();++t) {
    const auto &x=tasks[t];std::memcpy((void*)(dst[x.job]+x.offset),(const void*)(src[x.job]+x.offset),x.size);
  }
  return 0;
}
