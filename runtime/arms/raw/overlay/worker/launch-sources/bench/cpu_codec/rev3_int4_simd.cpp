// Group256 signed INT4. Existing Job4 ABI and payload layout are unchanged.
// Exact float division and current-rounding-mode conversion; no fast-math.
// Kernels are independently dispatched, so scalar/AVX2 fallbacks do not execute
// AVX-512 instructions. Header and CRC ownership stays in BatchCodec4.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <vector>
#include <immintrin.h>
#include <omp.h>

#define AVX2 __attribute__((target("avx2")))
#define AVX512 __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))

struct Job4 { uint64_t raw, encoded, count; int32_t dtype, reserved; };
static_assert(sizeof(Job4)==32, "Job ABI changed");

static inline float read_scalar(const uint8_t* p, uint64_t i, int dtype) {
  float v;
  if (dtype==1) { uint16_t h; std::memcpy(&h,p+2*i,2); uint32_t b=uint32_t(h)<<16; std::memcpy(&v,&b,4); }
  else std::memcpy(&v,p+4*i,4);
  return v;
}
static inline void write_scalar(uint8_t* p,uint64_t i,int dtype,float v) {
  if (dtype==1) { uint32_t b; std::memcpy(&b,&v,4); uint16_t h;
    if ((b&0x7f800000u)==0x7f800000u) h=uint16_t(b>>16);
    else h=uint16_t((b+0x7fffu+((b>>16)&1u))>>16);
    std::memcpy(p+2*i,&h,2);
  } else std::memcpy(p+4*i,&v,4);
}
static void encode_scalar(const Job4& j,uint64_t g) {
  const auto* src=reinterpret_cast<const uint8_t*>(j.raw);
  auto* packed=reinterpret_cast<uint8_t*>(j.encoded)+4096;
  float maximum=0;
  for (int k=0;k<256;++k) maximum=std::max(maximum,std::fabs(read_scalar(src,g*256+k,j.dtype)));
  const float scale=maximum==0?1:maximum/7.0f;
  std::memcpy(packed+j.count/2+g*4,&scale,4);
  for (int k=0;k<128;++k) {
    int a=std::max(-7,std::min(7,int(std::nearbyint(read_scalar(src,g*256+2*k,j.dtype)/scale))));
    int b=std::max(-7,std::min(7,int(std::nearbyint(read_scalar(src,g*256+2*k+1,j.dtype)/scale))));
    packed[g*128+k]=uint8_t((a&15)|((b&15)<<4));
  }
}
static void decode_scalar(const Job4& j,uint64_t g) {
  const auto* packed=reinterpret_cast<const uint8_t*>(j.encoded)+4096;
  auto* dst=reinterpret_cast<uint8_t*>(j.raw); float scale;
  std::memcpy(&scale,packed+j.count/2+g*4,4);
  if (!std::isfinite(scale)||scale<=0) return;
  for (int k=0;k<128;++k) {
    const uint8_t b=packed[g*128+k]; int a=b&15,c=b>>4;
    if (a>=8) a-=16; if (c>=8) c-=16;
    write_scalar(dst,g*256+2*k,j.dtype,float(a)*scale);
    write_scalar(dst,g*256+2*k+1,j.dtype,float(c)*scale);
  }
}

AVX512 static inline __m512 load16(const uint8_t* p,uint64_t i,int dtype) {
  if (dtype==1) return _mm512_castsi512_ps(_mm512_slli_epi32(
    _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+2*i))),16));
  return _mm512_loadu_ps(p+4*i);
}
AVX512 static inline void store16(uint8_t* p,uint64_t i,int dtype,__m512 v) {
  if (dtype==2) { _mm512_storeu_ps(p+4*i,v); return; }
  __m512i b=_mm512_castps_si512(v);
  const __mmask16 special=_mm512_cmpeq_epi32_mask(_mm512_and_si512(b,_mm512_set1_epi32(0x7f800000)),_mm512_set1_epi32(0x7f800000));
  __m512i r=_mm512_add_epi32(b,_mm512_add_epi32(_mm512_set1_epi32(0x7fff),_mm512_and_si512(_mm512_srli_epi32(b,16),_mm512_set1_epi32(1))));
  r=_mm512_mask_mov_epi32(r,special,b);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(p+2*i),_mm512_cvtepi32_epi16(_mm512_srli_epi32(r,16)));
}
AVX512 static void encode_avx512(const Job4& j,uint64_t g) {
  const auto* src=reinterpret_cast<const uint8_t*>(j.raw);
  auto* packed=reinterpret_cast<uint8_t*>(j.encoded)+4096;
  const uint64_t start=g*256;
  __m512 m=_mm512_setzero_ps();
  const __m512i abs_mask=_mm512_set1_epi32(0x7fffffff);
  for (int k=0;k<256;k+=16) {
    __m512 a=_mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(load16(src,start+k,j.dtype)),abs_mask));
    // std::max(previous, NaN) leaves previous unchanged in the frozen kernel.
    a=_mm512_maskz_mov_ps(_mm512_cmp_ps_mask(a,a,_CMP_ORD_Q),a);
    m=_mm512_max_ps(m,a);
  }
  const float maximum=_mm512_reduce_max_ps(m);
  const float scale=maximum==0?1:maximum/7.0f;
  std::memcpy(packed+j.count/2+g*4,&scale,4);
  const __m512 s=_mm512_set1_ps(scale);
  const __m512i lo=_mm512_set1_epi32(-7),hi=_mm512_set1_epi32(7),mask=_mm512_set1_epi32(15);
  const __m128i weights=_mm_set1_epi16(0x1001);
  for (int k=0;k<256;k+=16) {
    __m512i q=_mm512_cvtps_epi32(_mm512_div_ps(load16(src,start+k,j.dtype),s));
    q=_mm512_and_si512(_mm512_max_epi32(lo,_mm512_min_epi32(hi,q)),mask);
    __m128i n=_mm512_cvtepi32_epi8(q);
    __m128i p=_mm_maddubs_epi16(n,weights);
    p=_mm_packus_epi16(p,_mm_setzero_si128());
    _mm_storel_epi64(reinterpret_cast<__m128i*>(packed+g*128+k/2),p);
  }
}
AVX512 static void decode_avx512(const Job4& j,uint64_t g) {
  const auto* packed=reinterpret_cast<const uint8_t*>(j.encoded)+4096;
  auto* dst=reinterpret_cast<uint8_t*>(j.raw); float scale;
  std::memcpy(&scale,packed+j.count/2+g*4,4);
  if (!std::isfinite(scale)||scale<=0) return;
  const __m512 s=_mm512_set1_ps(scale);
  const __m256i mask=_mm256_set1_epi16(15),eight=_mm256_set1_epi8(8);
  for (int k=0;k<256;k+=32) {
    __m256i b=_mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed+g*128+k/2)));
    __m256i low=_mm256_and_si256(b,mask),high=_mm256_and_si256(_mm256_srli_epi16(b,4),mask);
    b=_mm256_or_si256(low,_mm256_slli_epi16(high,8));
    b=_mm256_sub_epi8(_mm256_xor_si256(b,eight),eight);
    __m512 a=_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(b)));
    __m512 c=_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(b,1)));
    store16(dst,g*256+k,j.dtype,_mm512_mul_ps(a,s));
    store16(dst,g*256+k+16,j.dtype,_mm512_mul_ps(c,s));
  }
}

AVX2 static inline __m256 load8(const uint8_t* p,uint64_t i,int dtype) {
  if (dtype==1) return _mm256_castsi256_ps(_mm256_slli_epi32(
    _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+2*i))),16));
  return _mm256_loadu_ps(reinterpret_cast<const float*>(p+4*i));
}
AVX2 static inline void store8(uint8_t* p,uint64_t i,int dtype,__m256 v) {
  if (dtype==2) { _mm256_storeu_ps(reinterpret_cast<float*>(p+4*i),v); return; }
  __m256i b=_mm256_castps_si256(v);
  __m256i special=_mm256_cmpeq_epi32(_mm256_and_si256(b,_mm256_set1_epi32(0x7f800000)),_mm256_set1_epi32(0x7f800000));
  __m256i r=_mm256_add_epi32(b,_mm256_add_epi32(_mm256_set1_epi32(0x7fff),_mm256_and_si256(_mm256_srli_epi32(b,16),_mm256_set1_epi32(1))));
  r=_mm256_blendv_epi8(r,b,special); r=_mm256_srli_epi32(r,16);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(p+2*i),_mm_packus_epi32(_mm256_castsi256_si128(r),_mm256_extracti128_si256(r,1)));
}
AVX2 static void encode_avx2(const Job4& j,uint64_t g) {
  const auto* src=reinterpret_cast<const uint8_t*>(j.raw);
  auto* packed=reinterpret_cast<uint8_t*>(j.encoded)+4096;
  __m256 m=_mm256_setzero_ps();
  for (int k=0;k<256;k+=8) {
    __m256 a=_mm256_and_ps(load8(src,g*256+k,j.dtype),_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)));
    a=_mm256_and_ps(a,_mm256_cmp_ps(a,a,_CMP_ORD_Q)); m=_mm256_max_ps(m,a);
  }
  __m128 h=_mm_max_ps(_mm256_castps256_ps128(m),_mm256_extractf128_ps(m,1));
  h=_mm_max_ps(h,_mm_movehl_ps(h,h)); h=_mm_max_ss(h,_mm_shuffle_ps(h,h,0x55));
  const float maximum=_mm_cvtss_f32(h),scale=maximum==0?1:maximum/7.0f;
  std::memcpy(packed+j.count/2+g*4,&scale,4);
  const __m256 s=_mm256_set1_ps(scale);
  for (int k=0;k<256;k+=8) {
    __m256i q=_mm256_cvtps_epi32(_mm256_div_ps(load8(src,g*256+k,j.dtype),s));
    q=_mm256_and_si256(_mm256_max_epi32(_mm256_set1_epi32(-7),_mm256_min_epi32(_mm256_set1_epi32(7),q)),_mm256_set1_epi32(15));
    __m128i w=_mm_packs_epi32(_mm256_castsi256_si128(q),_mm256_extracti128_si256(q,1));
    __m128i b=_mm_packus_epi16(w,_mm_setzero_si128());
    b=_mm_packus_epi16(_mm_maddubs_epi16(b,_mm_set1_epi16(0x1001)),_mm_setzero_si128());
    const uint32_t four=uint32_t(_mm_cvtsi128_si32(b)); std::memcpy(packed+g*128+k/2,&four,4);
  }
}
AVX2 static void decode_avx2(const Job4& j,uint64_t g) {
  const auto* packed=reinterpret_cast<const uint8_t*>(j.encoded)+4096;
  auto* dst=reinterpret_cast<uint8_t*>(j.raw); float scale;
  std::memcpy(&scale,packed+j.count/2+g*4,4);
  if (!std::isfinite(scale)||scale<=0) return;
  const __m256 s=_mm256_set1_ps(scale);
  for (int k=0;k<256;k+=32) {
    __m256i b=_mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed+g*128+k/2)));
    const __m256i mask=_mm256_set1_epi16(15),eight=_mm256_set1_epi8(8);
    b=_mm256_or_si256(_mm256_and_si256(b,mask),_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(b,4),mask),8));
    b=_mm256_sub_epi8(_mm256_xor_si256(b,eight),eight);
    __m128i l=_mm256_castsi256_si128(b),h=_mm256_extracti128_si256(b,1);
    store8(dst,g*256+k,j.dtype,_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(l)),s));
    store8(dst,g*256+k+8,j.dtype,_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(l,8))),s));
    store8(dst,g*256+k+16,j.dtype,_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(h)),s));
    store8(dst,g*256+k+24,j.dtype,_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(h,8))),s));
  }
}

static bool supported(int isa) {
  if (isa==0) return true;
  if (isa==2) return __builtin_cpu_supports("avx2");
  if (isa==5) return __builtin_cpu_supports("avx512f")&&__builtin_cpu_supports("avx512bw")&&__builtin_cpu_supports("avx512dq")&&__builtin_cpu_supports("avx512vl");
  return false;
}
static int selected() {
  static const int isa=[](){
    const char* v=std::getenv("REV3_INT4_ISA");
    if (!v||!std::strcmp(v,"auto")) return supported(5)?5:(supported(2)?2:0);
    if (!std::strcmp(v,"scalar")) return 0;
    if (!std::strcmp(v,"avx2")) return supported(2)?2:-1;
    if (!std::strcmp(v,"avx512")) return supported(5)?5:-1;
    return -1;
  }(); return isa;
}
using Kernel=void(*)(const Job4&,uint64_t);
static int execute(const Job4* jobs,int n,int threads,int isa,bool encode) {
  if (!jobs||n<0||threads<1||threads>64) return -1;
  if (!supported(isa)) return -3;
  std::vector<uint64_t> offsets(size_t(n)+1,0);
  for(int i=0;i<n;++i) {
    const auto& j=jobs[i];
    if(!j.raw||!j.encoded||!j.count||j.count%256||(j.dtype!=1&&j.dtype!=2))return -2;
    if (j.count/256>uint64_t(INT64_MAX)-offsets[i])return -2;
    offsets[i+1]=offsets[i]+j.count/256;
  }
  const uint64_t total=offsets[n]; if (!total) return 0;
  Kernel fn=isa==5?(encode?encode_avx512:decode_avx512):isa==2?(encode?encode_avx2:decode_avx2):(encode?encode_scalar:decode_scalar);
  // One team per batch, with contiguous group ranges crossing frame boundaries.
  // No per-group binary search and no per-frame fork/join.
#pragma omp parallel num_threads(threads)
  {
    const uint64_t nt=uint64_t(omp_get_num_threads()),tid=uint64_t(omp_get_thread_num());
    const uint64_t per=total/nt,extra=total%nt;
    uint64_t pos=tid*per+std::min(tid,extra),end=pos+per+(tid<extra);
    if(pos<end) {
      size_t j=size_t(std::upper_bound(offsets.begin(),offsets.end(),pos)-offsets.begin()-1);
      while(pos<end) {
        const uint64_t upto=std::min(end,offsets[j+1]);
        for(;pos<upto;++pos)fn(jobs[j],pos-offsets[j]);
        ++j;
      }
    }
  }
  return 0;
}
extern "C" {
int rev3_int4_isa(){return selected();}
int rev3_int4_supported(int isa){return supported(isa)?1:0;}
int rev3_encode_int4(const Job4* j,int n,int t){return execute(j,n,t,selected(),true);}
int rev3_decode_int4(const Job4* j,int n,int t){return execute(j,n,t,selected(),false);}
int rev3_encode_int4_isa(const Job4* j,int n,int t,int isa){return execute(j,n,t,isa,true);}
int rev3_decode_int4_isa(const Job4* j,int n,int t,int isa){return execute(j,n,t,isa,false);}
}
