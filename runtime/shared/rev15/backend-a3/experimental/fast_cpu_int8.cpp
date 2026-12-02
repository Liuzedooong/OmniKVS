// Basic independent group-256 symmetric INT8 codec for experimental screening.
// No model-specific state, learned anchors, or changed quantization format.
#include <immintrin.h>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>

namespace {
constexpr int kGroup = 256;

inline __m256 load8(const void* src, int64_t offset, int dtype) {
  if (dtype == 2)
    return _mm256_loadu_ps(static_cast<const float*>(src) + offset);
  __m128i words = _mm_loadu_si128(
      reinterpret_cast<const __m128i*>(static_cast<const uint16_t*>(src) + offset));
  __m256i bits = _mm256_slli_epi32(_mm256_cvtepu16_epi32(words), 16);
  return _mm256_castsi256_ps(bits);
}

inline float max8(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 x = _mm_max_ps(lo, hi);
  x = _mm_max_ps(x, _mm_movehl_ps(x, x));
  x = _mm_max_ss(x, _mm_shuffle_ps(x, x, 1));
  return _mm_cvtss_f32(x);
}

inline uint16_t float_to_bf16(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  bits += 0x7fffu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(bits >> 16);
}
}  // namespace

extern "C" int encode_int8_groups(const void* source, int8_t* output,
                                  float* scales, int64_t count,
                                  int dtype_code, int threads) {
  if (!source || !output || !scales || count <= 0 || count % kGroup ||
      (dtype_code != 1 && dtype_code != 2) || threads < 1)
    return 1;
  if (std::fegetround() != FE_TONEAREST || _MM_GET_ROUNDING_MODE() != _MM_ROUND_NEAREST)
    return 3;
  const int64_t groups = count / kGroup;
  int invalid = 0;
#pragma omp parallel for schedule(static) num_threads(threads) reduction(| : invalid)
  for (int64_t g = 0; g < groups; ++g) {
    const int64_t base = g * kGroup;
    __m256 maximum = _mm256_setzero_ps();
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 infinity = _mm256_set1_ps(INFINITY);
    for (int j = 0; j < kGroup; j += 8) {
      __m256 x = _mm256_and_ps(load8(source, base + j, dtype_code), abs_mask);
      __m256 finite = _mm256_cmp_ps(x, infinity, _CMP_LT_OQ);
      invalid |= (_mm256_movemask_ps(finite) != 255);
      maximum = _mm256_max_ps(maximum, x);
    }
    float largest = max8(maximum);
    float scale = largest == 0.0f ? 1.0f : largest / 127.0f;
    if (!std::isfinite(scale) || scale <= 0.0f) {
      invalid = 1;
      scale = 1.0f;
    }
    scales[g] = scale;
    const __m256 scale_vec = _mm256_set1_ps(scale);
    for (int j = 0; j < kGroup; j += 8) {
      __m256 ratio = _mm256_div_ps(load8(source, base + j, dtype_code), scale_vec);
      __m256i rounded = _mm256_cvtps_epi32(ratio);
      __m128i lo = _mm256_castsi256_si128(rounded);
      __m128i hi = _mm256_extracti128_si256(rounded, 1);
      __m128i q16 = _mm_packs_epi32(lo, hi);
      __m128i q8 = _mm_packs_epi16(q16, q16);
      _mm_storel_epi64(reinterpret_cast<__m128i*>(output + base + j), q8);
    }
  }
  return invalid ? 2 : 0;
}

extern "C" int decode_int8_groups(const int8_t* source, const float* scales,
                                  void* output, int64_t count,
                                  int dtype_code, int threads) {
  if (!source || !output || !scales || count <= 0 || count % kGroup ||
      (dtype_code != 1 && dtype_code != 2) || threads < 1)
    return 1;
  const int64_t groups = count / kGroup;
  int invalid = 0;
#pragma omp parallel for schedule(static) num_threads(threads) reduction(| : invalid)
  for (int64_t g = 0; g < groups; ++g) {
    const int64_t base = g * kGroup;
    const float scale = scales[g];
    invalid |= !std::isfinite(scale) || scale <= 0.0f;
    const __m256 scale_vec = _mm256_set1_ps(scale);
    for (int j = 0; j < kGroup; j += 8) {
      __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(source + base + j));
      __m256i vals = _mm256_cvtepi8_epi32(bytes);
      __m256 restored = _mm256_mul_ps(_mm256_cvtepi32_ps(vals), scale_vec);
      if (dtype_code == 2) {
        _mm256_storeu_ps(static_cast<float*>(output) + base + j, restored);
      } else {
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, restored);
        auto* dst = static_cast<uint16_t*>(output) + base + j;
        for (int i = 0; i < 8; ++i) dst[i] = float_to_bf16(tmp[i]);
      }
    }
  }
  return invalid ? 2 : 0;
}
