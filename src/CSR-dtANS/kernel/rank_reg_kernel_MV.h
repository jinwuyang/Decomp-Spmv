#ifndef RANK_REG_KERNEL_MV_H
#define RANK_REG_KERNEL_MV_H

#include <cstddef>

#include "CSR-dtANS/rank8_matrix.h"

struct rank_reg_kernel_launch_config_t {
    size_t shared_memory_size = 0;
    bool use_shared_tables = false;
    word_t block_threads = BLOCK_SIZE_THREADS;
    word_t launch_blocks = 0;
};

int rank_reg_spmat_vec_mul_kernel_prepare(
    const rank8_spmat_t& spmat,
    rank_reg_kernel_launch_config_t& config
);

int rank_reg_spmat_vec_mul_kernel_call(
    const rank8_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res
);

int rank_reg_spmat_vec_mul_kernel_call(
    const rank8_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    const rank_reg_kernel_launch_config_t& config
);

#endif // RANK_REG_KERNEL_MV_H
