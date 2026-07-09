#ifndef READ_ONLY_CACHE_CUH
#define READ_ONLY_CACHE_CUH

template<typename T>
__device__ __forceinline__ T csr_dtans_ro_load(const T* const ptr) {
#if defined(__CUDA_ARCH__)
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

template<bool USE_READ_ONLY_CACHE, typename T>
__device__ __forceinline__ T csr_dtans_maybe_ro_load(const T* const ptr) {
    if constexpr (USE_READ_ONLY_CACHE) {
        return csr_dtans_ro_load(ptr);
    } else {
        return *ptr;
    }
}

#endif // READ_ONLY_CACHE_CUH
