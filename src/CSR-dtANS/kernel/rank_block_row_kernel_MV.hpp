#ifndef RANK_BLOCK_ROW_KERNEL_MV_HPP
#define RANK_BLOCK_ROW_KERNEL_MV_HPP

#include "CSR-dtANS/kernel/rank_block_row_kernel_MV.h"

int rank_block_row_spmat_vec_mul_kernel_benchmark(
    const rank_block_row_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    value_t* d_scratch_res,
    const size_t runs,
    double& kernel_time_seconds
);

#endif // RANK_BLOCK_ROW_KERNEL_MV_HPP
