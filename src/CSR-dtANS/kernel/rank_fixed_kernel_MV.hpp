#ifndef RANK_FIXED_KERNEL_MV_HPP
#define RANK_FIXED_KERNEL_MV_HPP

#include "CSR-dtANS/kernel/rank_fixed_kernel_MV.h"

int rank_fixed_spmat_vec_mul_kernel_benchmark(
    const rank_fixed_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    value_t* d_scratch_res,
    const size_t runs,
    double& kernel_time_seconds,
    word_t block_threads = 0
);

#endif // RANK_FIXED_KERNEL_MV_HPP
