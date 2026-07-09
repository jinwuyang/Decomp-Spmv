#ifndef RANK_FIXED_KERNEL_MV_H
#define RANK_FIXED_KERNEL_MV_H

#include <cstddef>

#include "CSR-dtANS/rank_fixed_matrix.h"

#define RANK_FIXED_BLOCK_THREADS 256

struct rank_fixed_kernel_launch_config_t {
    size_t shared_memory_size = 0;
    bool use_shared_tables = false;
    word_t block_threads = RANK_FIXED_BLOCK_THREADS;
    size_t launch_blocks = 0;
};

int rank_fixed_spmat_vec_mul_kernel_prepare(
    const rank_fixed_spmat_t& spmat,
    rank_fixed_kernel_launch_config_t& config,
    word_t block_threads = 0
);

int rank_fixed_spmat_vec_mul_kernel_call(
    const rank_fixed_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res
);

int rank_fixed_spmat_vec_mul_kernel_call(
    const rank_fixed_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    const rank_fixed_kernel_launch_config_t& config
);

#endif // RANK_FIXED_KERNEL_MV_H
