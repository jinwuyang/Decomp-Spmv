#ifndef RANK_WARP_ROW_KERNEL_MV_HPP
#define RANK_WARP_ROW_KERNEL_MV_HPP

#include "CSR-dtANS/kernel/rank_warp_row_kernel_MV.h"

int rank_warp_row_spmat_vec_mul_kernel_benchmark(
    const rank_warp_row_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    value_t* d_scratch_res,
    const size_t runs,
    double& kernel_time_seconds,
    word_t block_threads = 0
);

#endif // RANK_WARP_ROW_KERNEL_MV_HPP
