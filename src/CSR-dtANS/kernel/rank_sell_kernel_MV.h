#ifndef RANK_SELL_KERNEL_MV_H
#define RANK_SELL_KERNEL_MV_H

#include "CSR-dtANS/rank_sell_matrix.h"

#define RANK_SELL_BLOCK_WARPS 8
#define RANK_SELL_BLOCK_THREADS (RANK_SELL_BLOCK_WARPS * WARP_SIZE)

struct rank_sell_kernel_launch_config_t {
    size_t shared_memory_size = 0;
    bool use_shared_tables = false;
    word_t block_threads = RANK_SELL_BLOCK_THREADS;
    size_t launch_blocks = 0;
};

int rank_sell_spmat_vec_mul_kernel_prepare(
    const rank_sell_spmat_t& spmat,
    rank_sell_kernel_launch_config_t& config,
    word_t block_threads = 0
);

int rank_sell_spmat_vec_mul_kernel_call(
    const rank_sell_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res
);

int rank_sell_spmat_vec_mul_kernel_call(
    const rank_sell_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    const rank_sell_kernel_launch_config_t& config
);

#endif // RANK_SELL_KERNEL_MV_H
