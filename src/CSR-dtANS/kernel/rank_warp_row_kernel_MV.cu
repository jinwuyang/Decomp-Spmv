#include <cuda.h>
#include <cuda_runtime.h>

#include "CSR-dtANS/kernel/block_thread_config.hpp"
#include "CSR-dtANS/kernel/rank_row_group_kernel_common.cuh"
#include "CSR-dtANS/kernel/rank_warp_row_kernel_MV.h"
#include "check.hpp"
#include "return_codes.h"

int rank_warp_row_spmat_vec_mul_kernel_prepare(
    const rank_warp_row_spmat_t& spmat,
    rank_warp_row_kernel_launch_config_t& config,
    word_t block_threads
) {
    block_threads = csr_dtans_default_block_threads(
        block_threads,
        "CSR_DTANS_RANK_WARP_BLOCK_THREADS",
        BLOCK_SIZE_THREADS
    );
    if (!csr_dtans_block_threads_is_valid(block_threads) || block_threads == 0) return RETURN_ERROR;
    config.block_threads = block_threads;
    config.launch_blocks = spmat.nrows == 0
        ? 0
        : csr_dtans_blocks_for_warps((size_t)spmat.nrows, block_threads);

    if (spmat.pair_bits == 0) {
        config.shared_memory_size = 0;
        config.use_shared_tables = false;
        return RETURN_SUCCESS;
    }

    size_t shared_memory_size = rank_row_group_shared_memory_size_bytes(spmat.delta_table_size, spmat.value_table_size);
    int device = 0;
    CHECK_CUDA(cudaGetDevice(&device));
    int max_shared_memory_size = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(&max_shared_memory_size, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    if (max_shared_memory_size <= 0) {
        CHECK_CUDA(cudaDeviceGetAttribute(&max_shared_memory_size, cudaDevAttrMaxSharedMemoryPerBlock, device));
    }
    const bool use_shared_tables = shared_memory_size <= (size_t)max_shared_memory_size;
    if (!use_shared_tables) shared_memory_size = 0;
    config.shared_memory_size = shared_memory_size;
    config.use_shared_tables = use_shared_tables;
    if (!use_shared_tables) return RETURN_SUCCESS;

    #define CONFIGURE(pair_bits, pairs_per_word) \
        do { \
            CHECK_CUDA(cudaFuncSetAttribute(rank_row_group_spmat_vec_mul_kernel<pair_bits, pairs_per_word, WARP_SIZE, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared_memory_size)); \
        } while (false)

    switch (spmat.pair_bits) {
        case 1: CONFIGURE(1, 32); break;
        case 2: CONFIGURE(2, 16); break;
        case 4: CONFIGURE(4, 8); break;
        case 8: CONFIGURE(8, 4); break;
        case 16: CONFIGURE(16, 2); break;
        case 32: CONFIGURE(32, 1); break;
        default: return RETURN_ERROR;
    }

    #undef CONFIGURE
    return RETURN_SUCCESS;
}

int rank_warp_row_spmat_vec_mul_kernel_call(
    const rank_warp_row_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    const rank_warp_row_kernel_launch_config_t& config
) {
    if (spmat.nrows == 0) return RETURN_SUCCESS;
    if (config.launch_blocks == 0) return RETURN_SUCCESS;

    #define LAUNCH(pair_bits, pairs_per_word, use_shared_tables) \
        do { \
            rank_row_group_spmat_vec_mul_kernel<pair_bits, pairs_per_word, WARP_SIZE, use_shared_tables><<<config.launch_blocks, config.block_threads, config.shared_memory_size>>>( \
                spmat.d_delta_decode_table, \
                spmat.d_value_decode_table, \
                spmat.delta_table_size, \
                spmat.value_table_size, \
                spmat.d_streams, \
                spmat.d_csr_row_ptr, \
                spmat.nrows, \
                spmat.value_bits, \
                d_vec, \
                d_res \
            ); \
        } while (false)

    #define LAUNCH_PAIR(pair_bits, pairs_per_word) \
        do { \
            if (config.use_shared_tables) { \
                LAUNCH(pair_bits, pairs_per_word, true); \
            } else { \
                LAUNCH(pair_bits, pairs_per_word, false); \
            } \
        } while (false)

    switch (spmat.pair_bits) {
        case 0: LAUNCH(0, 1, false); break;
        case 1: LAUNCH_PAIR(1, 32); break;
        case 2: LAUNCH_PAIR(2, 16); break;
        case 4: LAUNCH_PAIR(4, 8); break;
        case 8: LAUNCH_PAIR(8, 4); break;
        case 16: LAUNCH_PAIR(16, 2); break;
        case 32: LAUNCH_PAIR(32, 1); break;
        default: return RETURN_ERROR;
    }

    #undef LAUNCH_PAIR
    #undef LAUNCH
    return RETURN_SUCCESS;
}
