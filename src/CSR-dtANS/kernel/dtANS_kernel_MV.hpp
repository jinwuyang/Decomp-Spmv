#ifndef DTANS_KERNEL_MV_HPP
#define DTANS_KERNEL_MV_HPP

#include <cstddef>

#include "CSR-dtANS/kernel/dtANS_kernel_MV.h"

int dtANS_spmat_vec_mul_kernel_benchmark(
    const dtANS_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    value_t* d_scratch_res,
    const size_t runs,
    double& kernel_time_seconds,
    word_t block_threads = 0
);

#endif // DTANS_KERNEL_MV_HPP
