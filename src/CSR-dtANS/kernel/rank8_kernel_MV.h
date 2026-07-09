#ifndef RANK8_KERNEL_MV_H
#define RANK8_KERNEL_MV_H

#include <cstddef>

#include "CSR-dtANS/rank8_matrix.h"

struct rank8_kernel_launch_config_t {
    size_t shared_memory_size = 0;
    bool use_shared_tables = false;
    word_t block_threads = BLOCK_SIZE_THREADS;
    size_t launch_blocks = 0;
};

int rank8_spmat_vec_mul_kernel_prepare(
    const rank8_spmat_t& spmat,
    rank8_kernel_launch_config_t& config,
    word_t block_threads = 0
);

int rank8_spmat_vec_mul_kernel_call(
    const rank8_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res
);

int rank8_spmat_vec_mul_kernel_call(
    const rank8_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    const rank8_kernel_launch_config_t& config
);

#endif // RANK8_KERNEL_MV_H
