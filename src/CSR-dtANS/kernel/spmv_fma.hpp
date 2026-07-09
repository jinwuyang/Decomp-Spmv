#ifndef SPMV_FMA_HPP
#define SPMV_FMA_HPP

#include "configuration.h"

__device__ __forceinline__ value_t spmv_fma(const value_t a, const value_t b, const value_t c) {
#if PRECISION == 32
    value_t result;
    asm volatile("fma.rn.f32 %0, %1, %2, %3;" : "=f"(result) : "f"(a), "f"(b), "f"(c));
    return result;
#elif PRECISION == 64
    value_t result;
    asm volatile("fma.rn.f64 %0, %1, %2, %3;" : "=d"(result) : "d"(a), "d"(b), "d"(c));
    return result;
#else
    return a * b + c;
#endif
}

#endif // SPMV_FMA_HPP
