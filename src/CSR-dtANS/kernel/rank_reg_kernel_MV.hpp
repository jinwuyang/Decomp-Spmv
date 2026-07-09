#ifndef RANK_REG_KERNEL_MV_HPP
#define RANK_REG_KERNEL_MV_HPP

#include <cstddef>

#include "CSR-dtANS/kernel/rank_reg_kernel_MV.h"

int rank_reg_spmat_vec_mul_kernel_benchmark(
    const rank8_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    value_t* d_scratch_res,
    const size_t runs,
    double& kernel_time_seconds,
    word_t block_threads = 0
);

#endif // RANK_REG_KERNEL_MV_HPP
