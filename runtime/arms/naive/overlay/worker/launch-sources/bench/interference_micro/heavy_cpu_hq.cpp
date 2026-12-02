// H256 + asymmetric INT4, matching Humming's fused GPU algorithm.
// Separate experimental helper; the frozen CPU codec is not modified.
#include <immintrin.h>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <omp.h>

static void fwht(__m512 (&x)[16]) {
    const __m512i i1 = _mm512_setr_epi32(1,0,3,2,5,4,7,6,9,8,11,10,13,12,15,14);
    const __m512i i2 = _mm512_setr_epi32(2,3,0,1,6,7,4,5,10,11,8,9,14,15,12,13);
    const __m512i i4 = _mm512_setr_epi32(4,5,6,7,0,1,2,3,12,13,14,15,8,9,10,11);
    const __m512i i8 = _mm512_setr_epi32(8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7);
    const __m512i idx[4] = {i1,i2,i4,i8};
    const __mmask16 high[4] = {0xAAAA,0xCCCC,0xF0F0,0xFF00};
    for (int s=0; s<4; ++s) {
        for (int v=0; v<16; ++v) {
            __m512 p = _mm512_permutexvar_ps(idx[s],x[v]);
            __m512 a = _mm512_add_ps(x[v],p);
            x[v] = _mm512_mask_sub_ps(a,high[s],p,x[v]);
        }
    }
    for (int h=1; h<16; h*=2) {
        for (int v=0; v<16; v+=2*h) {
            for (int j=0; j<h; ++j) {
                __m512 a=x[v+j],c=x[v+j+h];
                x[v+j]=_mm512_add_ps(a,c);
                x[v+j+h]=_mm512_sub_ps(a,c);
            }
        }
    }
}

template <typename T>
static int encode_hq(const T* src, uint8_t* packed, float* scales,
                     size_t count, int threads) {
    if (!src || !packed || !scales || !count || count % 256 || threads < 1) return -1;
    if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512bw")) return -2;
    const size_t blocks = count / 256;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (size_t b = 0; b < blocks; ++b) {
        __m512 x[16];
        for (int v = 0; v < 16; ++v) {
            const T* input = src + b * 256 + v * 16;
            if constexpr (sizeof(T) == 4) {
                x[v] = _mm512_loadu_ps(input);
            } else {
                const __m512i words = _mm512_cvtepu16_epi32(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input)));
                x[v] = _mm512_castsi512_ps(_mm512_slli_epi32(words, 16));
            }
        }
        fwht(x);
        __m512 vmax=x[0],vmin=x[0];
        for (int v=1; v<16; ++v) {
            vmax=_mm512_max_ps(vmax,x[v]);vmin=_mm512_min_ps(vmin,x[v]);
        }
        float hi=_mm512_reduce_max_ps(vmax),lo=_mm512_reduce_min_ps(vmin);
        float scale=std::fmax(std::fmax(hi/7.0f,-lo/8.0f),1e-30f);
        scales[b]=scale*(1.0f/16.0f);
        __m512 inv=_mm512_set1_ps(1.0f/scale);
        for (int v=0; v<16; ++v) {
            __m512i qi=_mm512_cvt_roundps_epi32(_mm512_mul_ps(x[v],inv),
                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            qi=_mm512_max_epi32(qi,_mm512_set1_epi32(-8));
            qi=_mm512_min_epi32(qi,_mm512_set1_epi32(7));
            __m128i q8=_mm512_cvtepi32_epi8(qi);
            q8=_mm_and_si128(q8,_mm_set1_epi8(15));
            __m128i pairs=_mm_or_si128(_mm_and_si128(q8,_mm_set1_epi16(15)),
                _mm_slli_epi16(_mm_srli_epi16(q8,8),4));
            __m128i bytes=_mm_packus_epi16(pairs,_mm_setzero_si128());
            _mm_storel_epi64(reinterpret_cast<__m128i*>(packed+b*128+v*8),bytes);
        }
    }
    return 0;
}
extern "C" int heavy_cpu_hq(const float* src, uint8_t* packed,
                            float* scales, size_t count, int threads) {
    return encode_hq(src, packed, scales, count, threads);
}

extern "C" int service_hq_encode_bf16(const uint16_t* src, uint8_t* packed,
                                      float* scales, size_t count, int threads) {
    return encode_hq(src, packed, scales, count, threads);
}

extern "C" int micro_hq_encode(const float* src, uint8_t* packed,
                              float* scales, size_t count, int threads) {
    return heavy_cpu_hq(src,packed,scales,count,threads);
}
