// One host FFI call submits bounded D2H spans to an existing CUDA stream.
// Descriptor bounds are independently supplied from owning tensor/lease views;
// callers must validate those bounds against their actual allocations.
#include <cuda_runtime.h>
#include <cstdint>
#include <limits>
#include <unordered_map>

extern "C" {
struct Rev15Copy {
    uint64_t src, dst;
    uint64_t src_base, src_size, dst_base, dst_size; // owning contiguous tensor storages
    uint64_t width, height, src_pitch, dst_pitch;
};

static bool extent(uint64_t width,uint64_t height,uint64_t pitch,uint64_t* out) {
    if (!width || !height || pitch < width) return false;
    if (height-1 > (std::numeric_limits<uint64_t>::max()-width)/pitch) return false;
    *out=(height-1)*pitch+width;return true;
}

// Returns 0 on success. CUDA errors are returned as their positive cudaError_t
// value; negative codes are preflight violations. failed_index is written for
// every error. A failure after submission may leave prior copies in flight.
int rev15_copy_d2h_batch(int device, uint64_t stream_value,
                         const Rev15Copy* jobs, int count, int* failed_index) {
    if (failed_index) *failed_index=-1;
    if (!jobs || !failed_index || count<=0 || count>1048576 || device<0 || !stream_value) return -1;
    auto err=cudaSetDevice(device);
    if (err!=cudaSuccess) return static_cast<int>(err);
    // Validate every descriptor arithmetically, and each unique owning storage
    // with CUDA once at both endpoints. The Python caller must retain the
    // tensor storages and ensure metadata is obtained from those tensors.
    try {
    std::unordered_map<uint64_t,uint64_t> checked_src,checked_dst;
    for (int i=0;i<count;++i) {
        *failed_index=i;const auto &j=jobs[i];uint64_t a,b;
        if (!j.src || !j.dst || !j.src_base || !j.dst_base || !j.src_size || !j.dst_size ||
            !extent(j.width,j.height,j.src_pitch,&a) || !extent(j.width,j.height,j.dst_pitch,&b) ||
            j.src_base>UINT64_MAX-(j.src_size-1) || j.dst_base>UINT64_MAX-(j.dst_size-1) ||
            j.src<j.src_base || j.dst<j.dst_base || j.src-j.src_base>j.src_size || j.dst-j.dst_base>j.dst_size ||
            a>j.src_size-(j.src-j.src_base) || b>j.dst_size-(j.dst-j.dst_base)) return -2;
        auto src_insert=checked_src.emplace(j.src_base,j.src_size);
        if (!src_insert.second && src_insert.first->second!=j.src_size) return -2;
        if (src_insert.second) {
            cudaPointerAttributes s0{},s1{};
            err=cudaPointerGetAttributes(&s0,reinterpret_cast<void*>(j.src_base));
            if (err!=cudaSuccess) return static_cast<int>(err);
            err=cudaPointerGetAttributes(&s1,reinterpret_cast<void*>(j.src_base+j.src_size-1));
            if (err!=cudaSuccess) return static_cast<int>(err);
#if CUDART_VERSION >= 10000
            if (s0.type!=cudaMemoryTypeDevice || s1.type!=cudaMemoryTypeDevice || s0.device!=device || s1.device!=device) return -3;
#else
            if (s0.memoryType!=cudaMemoryTypeDevice || s1.memoryType!=cudaMemoryTypeDevice || s0.device!=device || s1.device!=device) return -3;
#endif
        }
        auto dst_insert=checked_dst.emplace(j.dst_base,j.dst_size);
        if (!dst_insert.second && dst_insert.first->second!=j.dst_size) return -2;
        if (dst_insert.second) {
            cudaPointerAttributes d0{},d1{};
            err=cudaPointerGetAttributes(&d0,reinterpret_cast<void*>(j.dst_base));
            if (err!=cudaSuccess) return static_cast<int>(err);
            err=cudaPointerGetAttributes(&d1,reinterpret_cast<void*>(j.dst_base+j.dst_size-1));
            if (err!=cudaSuccess) return static_cast<int>(err);
#if CUDART_VERSION >= 10000
            if (d0.type!=cudaMemoryTypeHost || d1.type!=cudaMemoryTypeHost) return -3;
#else
            if (d0.memoryType!=cudaMemoryTypeHost || d1.memoryType!=cudaMemoryTypeHost) return -3;
#endif
        }
    }
    } catch (...) { return -4; }
    auto stream=reinterpret_cast<cudaStream_t>(stream_value);
    for (int i=0;i<count;++i) {
        *failed_index=i;const auto &j=jobs[i];
        if (j.height==1)
            err=cudaMemcpyAsync(reinterpret_cast<void*>(j.dst),reinterpret_cast<const void*>(j.src),j.width,cudaMemcpyDeviceToHost,stream);
        else
            err=cudaMemcpy2DAsync(reinterpret_cast<void*>(j.dst),j.dst_pitch,reinterpret_cast<const void*>(j.src),j.src_pitch,j.width,j.height,cudaMemcpyDeviceToHost,stream);
        if (err!=cudaSuccess) return static_cast<int>(err);
    }
    *failed_index=-1;return 0;
}
}
