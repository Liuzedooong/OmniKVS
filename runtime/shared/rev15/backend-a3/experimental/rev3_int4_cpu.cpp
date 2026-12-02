// Copyright (c) 2026. Real-state group256 symmetric signed INT4 CPU codec.
// External job ABI matches rev2_codec_cpu._Job. Exactly 2 nibbles per byte.
// FP32 scale per group, 4096-byte header reservation, no undocumented lossless claims.
// Compiled with -O3 -fopenmp -march=native -fno-fast-math.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <omp.h>

extern "C" {

struct Job4 {
  uint64_t raw;
  uint64_t encoded;
  uint64_t count;
  int32_t dtype;
  int32_t reserved;
};

static inline float read_value(const uint8_t* base, uint64_t i, int32_t dtype) {
  if (dtype == 1) {
    uint16_t hi; std::memcpy(&hi, base + 2*i, sizeof(hi));
    uint32_t bits = uint32_t(hi) << 16;
    float v; std::memcpy(&v, &bits, 4); return v;
  }
  float v; std::memcpy(&v, base + 4*i, 4); return v;
}

static inline void write_value(uint8_t* base, uint64_t i, int32_t dtype, float value) {
  if (dtype == 1) {
    uint32_t bits; std::memcpy(&bits, &value, 4);
    // BF16 float->bits, round to nearest even (including subnormals).
    uint16_t hi;
    if ((bits & 0x7f800000U) == 0x7f800000U) {
      hi = uint16_t(bits >> 16);
    } else {
      const uint32_t rounding = 0x7fffU + ((bits >> 16) & 1U);
      hi = uint16_t((bits + rounding) >> 16);
    }
    std::memcpy(base + 2*i, &hi, 2);
  } else {
    std::memcpy(base + 4*i, &value, 4);
  }
}

static inline bool valid(const Job4& j) {
  return j.raw && j.encoded && j.count && j.count % 256 == 0 &&
         (j.dtype == 1 || j.dtype == 2);
}

int rev3_encode_int4(const Job4* jobs, int jobs_len, int threads) {
  if (!jobs || jobs_len < 0 || threads < 1 || threads > 64) return -1;
  for (int i=0;i<jobs_len;++i) if (!valid(jobs[i])) return -2;
  for (int j=0;j<jobs_len;++j) {
    const auto& job=jobs[j];
    const uint8_t* src=reinterpret_cast<const uint8_t*>(job.raw);
    uint8_t* frame=reinterpret_cast<uint8_t*>(job.encoded);
    uint8_t* packed=frame+4096;
    uint8_t* scale_data=packed+job.count/2;
    const uint64_t groups=job.count/256;
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t g=0;g<(int64_t)groups;++g) {
      const uint64_t start=(uint64_t)g*256;
      float maximum=0.0f;
      for (int k=0;k<256;++k) {
        const float x=read_value(src,start+(uint64_t)k,job.dtype);
        maximum=std::max(maximum,std::fabs(x));
      }
      const float scale=(maximum==0.0f)?1.0f:(maximum/7.0f);
      std::memcpy(scale_data+g*4,&scale,4);
      for (int k=0;k<128;++k) {
        const float a=read_value(src,start+(uint64_t)2*k,job.dtype);
        const float b=read_value(src,start+(uint64_t)2*k+1,job.dtype);
        const float as=a/scale, bs=b/scale;
        const int qa=std::max(-7,std::min(7,(int)std::nearbyint(as)));
        const int qb=std::max(-7,std::min(7,(int)std::nearbyint(bs)));
        packed[g*128+k]=(uint8_t)((qa & 15) | ((qb & 15)<<4));
      }
    }
  }
  return 0;
}

int rev3_decode_int4(const Job4* jobs, int jobs_len, int threads) {
  if (!jobs || jobs_len < 0 || threads < 1 || threads > 64) return -1;
  for (int i=0;i<jobs_len;++i) if (!valid(jobs[i])) return -2;
  for (int j=0;j<jobs_len;++j) {
    const auto& job=jobs[j];
    const uint8_t* frame=reinterpret_cast<const uint8_t*>(job.encoded);
    const uint8_t* packed=frame+4096;
    const uint8_t* scale_data=packed+job.count/2;
    uint8_t* dst=reinterpret_cast<uint8_t*>(job.raw);
    const uint64_t groups=job.count/256;
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t g=0;g<(int64_t)groups;++g) {
      float scale;
      std::memcpy(&scale,scale_data+g*4,4);
      if (!std::isfinite(scale) || scale<=0.0f) continue; // header CRC rejects corrupt bytes
      const uint64_t start=(uint64_t)g*256;
      for (int k=0;k<128;++k) {
        const uint8_t v=packed[g*128+k];
        int qa=(v&15),qb=(v>>4);
        if (qa>=8) qa-=16;
        if (qb>=8) qb-=16;
        write_value(dst,start+(uint64_t)k*2,job.dtype,float(qa)*scale);
        write_value(dst,start+(uint64_t)k*2+1,job.dtype,float(qb)*scale);
      }
    }
  }
  return 0;
}
}
