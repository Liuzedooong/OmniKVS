#include <algorithm>
#include <cmath>
#include <cstdint>
#include <atomic>
#include <omp.h>

struct Rev9Job4 {
    uint8_t* raw;
    uint8_t* encoded;
    uint64_t count;
    uint32_t dtype;
    uint32_t reserved;
};

static inline void rev9_write_value(uint8_t* dst, uint64_t index,
                                    uint32_t dtype, float value) {
    if (dtype == 1) {
        uint16_t* out = reinterpret_cast<uint16_t*>(dst);
        uint32_t bits;
        __builtin_memcpy(&bits, &value, sizeof(bits));
        uint32_t lsb = (bits >> 16) & 1u;
        uint16_t bf16 = static_cast<uint16_t>((bits + 0x7fffu + lsb) >> 16);
        out[index] = bf16;
    } else if (dtype == 2) {
        float* out = reinterpret_cast<float*>(dst);
        out[index] = value;
    }
}

extern "C" int rev9_decode_int4_range(
    const Rev9Job4* jobs,
    int jobs_len,
    uint64_t start_element,
    uint64_t element_count,
    int threads
) {
    if (!jobs || jobs_len < 0 || element_count == 0 ||
        (start_element % 256) != 0 || (element_count % 256) != 0) return -1;
    const uint64_t first_group = start_element / 256;
    const uint64_t group_count = element_count / 256;
    for (int j = 0; j < jobs_len; ++j) {
        const auto& job = jobs[j];
        if (!job.raw || !job.encoded || (job.dtype != 1 && job.dtype != 2) ||
            start_element + element_count > job.count ||
            (job.count % 256) != 0) return -2;
    }
    const int nthreads = std::max(1, threads);
    for (int j = 0; j < jobs_len; ++j) {
        const auto& job = jobs[j];
        const uint8_t* packed = job.encoded + 4096;
        const float* scales = reinterpret_cast<const float*>(packed + job.count / 2);
        std::atomic<int> bad_scale{0};
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int64_t g = 0; g < static_cast<int64_t>(group_count); ++g) {
            const uint64_t group = first_group + static_cast<uint64_t>(g);
            const float scale = scales[group];
            if (!std::isfinite(scale) || scale <= 0.0f) {
                bad_scale.store(1, std::memory_order_relaxed);
                continue;
            }
            const uint64_t base = group * 256;
            const uint64_t local_base = static_cast<uint64_t>(g) * 256;
            for (uint64_t k = 0; k < 128; ++k) {
                const uint64_t src = base + 2 * k;
                const uint8_t byte = packed[src / 2];
                const int nibble0 = static_cast<int>(byte & 0x0f);
                const int nibble1 = static_cast<int>((byte >> 4) & 0x0f);
                const int q0 = nibble0 < 8 ? nibble0 : nibble0 - 16;
                const int q1 = nibble1 < 8 ? nibble1 : nibble1 - 16;
                rev9_write_value(job.raw, local_base + 2 * k,
                                 job.dtype, static_cast<float>(q0) * scale);
                rev9_write_value(job.raw, local_base + 2 * k + 1,
                                 job.dtype, static_cast<float>(q1) * scale);
            }
        }
        if (bad_scale.load(std::memory_order_relaxed)) return -3;
    }
    return 0;
}
