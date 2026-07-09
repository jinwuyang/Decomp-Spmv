#ifndef RANK_ROW_DELTA_KERNEL_MV_H
#define RANK_ROW_DELTA_KERNEL_MV_H

#include <cstddef>

#include "CSR-dtANS/rank_row_delta_matrix.h"

struct rank_row_delta_kernel_launch_config_t {
    size_t shared_memory_size = 0;
    bool use_shared_tables = false;
    word_t block_threads = BLOCK_SIZE_THREADS;
    size_t launch_blocks = 0;
};

int rank_row_delta_spmat_vec_mul_kernel_prepare(
    const rank_row_delta_spmat_t& spmat,
    rank_row_delta_kernel_launch_config_t& config,
    word_t block_threads = 0
);

int rank_row_delta_spmat_vec_mul_kernel_call(
    const rank_row_delta_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res
);

int rank_row_delta_spmat_vec_mul_kernel_call(
    const rank_row_delta_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    const rank_row_delta_kernel_launch_config_t& config
);

#endif // RANK_ROW_DELTA_KERNEL_MV_H
