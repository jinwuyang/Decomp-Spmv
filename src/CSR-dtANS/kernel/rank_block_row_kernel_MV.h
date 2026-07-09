#ifndef RANK_BLOCK_ROW_KERNEL_MV_H
#define RANK_BLOCK_ROW_KERNEL_MV_H

#include <cstddef>

#include "CSR-dtANS/rank_block_row_matrix.h"

struct rank_block_row_kernel_launch_config_t {
    size_t shared_memory_size;
    bool use_shared_tables;
};

int rank_block_row_spmat_vec_mul_kernel_prepare(
    const rank_block_row_spmat_t& spmat,
    rank_block_row_kernel_launch_config_t& config
);

int rank_block_row_spmat_vec_mul_kernel_call(
    const rank_block_row_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    const rank_block_row_kernel_launch_config_t& config
);

#endif // RANK_BLOCK_ROW_KERNEL_MV_H
