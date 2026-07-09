#include <cuda.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
#include <cub/cub.cuh>

#include <cassert>

#include "CSR-dtANS/kernel/block_thread_config.hpp"
#include "CSR-dtANS/kernel/rank_row_delta_kernel_MV.h"
#include "check.hpp"
#include "return_codes.h"

__host__ __device__ inline size_t rank_row_delta_align_up(const size_t value, const size_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

__host__ __device__ inline size_t rank_row_delta_value_table_shared_offset(const word_t delta_table_size) {
    return rank_row_delta_align_up(delta_table_size * sizeof(index_t), alignof(value_t));
}

__host__ __device__ inline size_t rank_row_delta_shared_memory_size_bytes(
    const word_t delta_table_size,
    const word_t value_table_size
) {
    return rank_row_delta_value_table_shared_offset(delta_table_size) + value_table_size * sizeof(value_t);
}

template<word_t BITS>
__device__ inline word_t rank_row_delta_static_mask_from_bits() {
    if constexpr (BITS == 32) {
        return WORD_T_MAX;
    } else if constexpr (BITS == 0) {
        return 0;
    } else {
        return (1U << BITS) - 1;
    }
}

__device__ inline index_t rank_row_delta_warp_prefix_sum(const index_t value, const word_t lane) {
    index_t prefix = value;
    #pragma unroll
    for (word_t offset = 1; offset < WARP_SIZE; offset <<= 1) {
        const index_t other = __shfl_up_sync(ALL_THREADS_MASK, prefix, offset);
        if (lane >= offset) prefix += other;
    }
    return prefix;
}

__device__ inline index_t rank_row_delta_warp_sum(const index_t value) {
    index_t total = value;
    #pragma unroll
    for (word_t offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        total += __shfl_down_sync(ALL_THREADS_MASK, total, offset);
    }
    return __shfl_sync(ALL_THREADS_MASK, total, 0);
}

__device__ inline value_t rank_row_delta_warp_value_sum(const value_t value) {
    value_t total = value;
    #pragma unroll
    for (word_t offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        total += __shfl_down_sync(ALL_THREADS_MASK, total, offset);
    }
    return __shfl_sync(ALL_THREADS_MASK, total, 0);
}

__device__ inline void rank_row_delta_add_by_row(
    value_t* const __restrict__ res,
    const thread_mask_t active_mask,
    const index_t row,
    const value_t contribution
) {
    if (!active_mask) return;
    const word_t lane = cub::LaneId();
    const thread_mask_t same_row_mask = __match_any_sync(active_mask, row);
    value_t row_sum = 0;
    for (word_t source = 0; source < WARP_SIZE; source++) {
        if (same_row_mask & (1u << source)) {
            row_sum += __shfl_sync(same_row_mask, contribution, source);
        }
    }
    const word_t leader = __ffs(same_row_mask) - 1;
    if (lane == leader) atomicAdd(&res[row], row_sum);
}

__global__ void rank_row_delta0_c1_spmat_vec_mul_kernel(
    const word_t* const * const __restrict__ stream,
    const index_t* const __restrict__ group_nnz,
    const index_t nrows,
    const value_t* const __restrict__ vec,
    value_t* const __restrict__ res
) {
    const word_t lane = cub::LaneId();
    const size_t warp_in_block = threadIdx.x / WARP_SIZE;
    const size_t block_warps = blockDim.x / WARP_SIZE;
    const size_t row = (size_t)blockIdx.x * block_warps + warp_in_block;
    if (row >= (size_t)nrows) return;

    const size_t nnz = group_nnz[row];
    const word_t* stream_pos = stream[row];
    index_t col = -1;
    value_t row_sum = 0;

    for (size_t round_begin = 0; round_begin < nnz; round_begin += WARP_SIZE) {
        const size_t element = round_begin + lane;
        const bool active = element < nnz;
        const thread_mask_t active_mask = __ballot_sync(ALL_THREADS_MASK, active);
        const word_t lane_pos = __popc(active_mask & cub::LaneMaskLt());
        const word_t active_count = __popc(active_mask);

        index_t delta = 0;
        if (active) delta = (index_t)stream_pos[lane_pos];
        stream_pos += active_count;

        const index_t prefix_delta = rank_row_delta_warp_prefix_sum(delta, lane);
        const index_t total_delta = rank_row_delta_warp_sum(delta);

        value_word_t value { .value = value_t() };
        for (word_t value_word = 0; value_word < VALUE_SIZE_WORDS; value_word++) {
            if (active) value.word[value_word] = stream_pos[lane_pos];
            stream_pos += active_count;
        }

        if (active) {
            const index_t element_col = col + prefix_delta;
            row_sum += value.value * vec[element_col];
        }
        col += total_delta;
    }

    const value_t reduced = rank_row_delta_warp_value_sum(row_sum);
    if (lane == 0) res[row] = reduced;
}

template<word_t PAIR_BITS, word_t PAIRS_PER_WORD, word_t ROW_BITS>
__global__ void rank_row_delta_spmat_vec_mul_kernel(
    const index_t* const __restrict__ delta_decode_table,
    const value_t* const __restrict__ value_decode_table,
    const word_t delta_table_size,
    const word_t value_table_size,
    const word_t* const * const __restrict__ stream,
    const index_t* const __restrict__ group_nnz,
    const index_t nrows,
    const word_t rows_per_warp,
    const word_t value_bits,
    const bool use_shared_tables,
    const value_t* const __restrict__ vec,
    value_t* const __restrict__ res
) {
    const index_t* active_delta_decode_table = delta_decode_table;
    const value_t* active_value_decode_table = value_decode_table;
    extern __shared__ uint8_t shared_memory[];
    auto block = cooperative_groups::this_thread_block();
    if (use_shared_tables) {
        index_t* s_delta_decode_table = reinterpret_cast<index_t*>(shared_memory);
        value_t* s_value_decode_table = reinterpret_cast<value_t*>(shared_memory + rank_row_delta_value_table_shared_offset(delta_table_size));
        cooperative_groups::memcpy_async(block, s_delta_decode_table, delta_decode_table, delta_table_size * sizeof(index_t));
        cooperative_groups::memcpy_async(block, s_value_decode_table, value_decode_table, value_table_size * sizeof(value_t));
        active_delta_decode_table = s_delta_decode_table;
        active_value_decode_table = s_value_decode_table;
    }
    if (use_shared_tables) cooperative_groups::wait(block);

    const word_t lane = cub::LaneId();
    const size_t warp_in_block = threadIdx.x / WARP_SIZE;
    const size_t block_warps = blockDim.x / WARP_SIZE;
    const size_t warp = (size_t)blockIdx.x * block_warps + warp_in_block;
    const size_t row_base = warp * rows_per_warp;
    if (row_base >= (size_t)nrows) return;

    const size_t nnz = group_nnz[warp];
    const word_t* stream_pos = stream[warp];
    const word_t row_mask = rank_row_delta_static_mask_from_bits<ROW_BITS>();
    const word_t value_mask = value_bits == 0 ? 0 : (value_bits == 32 ? WORD_T_MAX : ((1U << value_bits) - 1));
    index_t col = -1;

    for (size_t round_begin = 0; round_begin < nnz; round_begin += (size_t)WARP_SIZE * PAIRS_PER_WORD) {
        word_t packed_word = 0;
        if constexpr (PAIR_BITS != 0) {
            packed_word = stream_pos[lane];
            stream_pos += WARP_SIZE;
        }

        #pragma unroll
        for (word_t pair_id = 0; pair_id < PAIRS_PER_WORD; pair_id++) {
            const size_t element = round_begin + (size_t)pair_id * WARP_SIZE + lane;
            const bool active = element < nnz;
            word_t pair = 0;
            if (active) {
                if constexpr (PAIR_BITS == 0) {
                    pair = 0;
                } else if constexpr (PAIR_BITS == 32) {
                    pair = packed_word;
                } else {
                    pair = (packed_word >> (pair_id * PAIR_BITS)) & rank_row_delta_static_mask_from_bits<PAIR_BITS>();
                }
            }

            const word_t row_delta = ROW_BITS == 0 ? 0 : (pair & row_mask);
            const word_t value_code = value_bits == 0 ? 0 : ((pair >> ROW_BITS) & value_mask);

            const bool delta_has_rank_bits = ROW_BITS + value_bits < PAIR_BITS;
            word_t delta_code = 0;
            if (delta_has_rank_bits) delta_code = pair >> (ROW_BITS + value_bits);
            const bool value_has_rank_bits = value_bits > 0;
            const bool delta_escaped = active && (!delta_has_rank_bits || delta_code == 0);
            const thread_mask_t delta_mask = __ballot_sync(ALL_THREADS_MASK, delta_escaped);
            index_t delta = 0;
            if (active) {
                delta = delta_escaped
                    ? (index_t)stream_pos[__popc(delta_mask & cub::LaneMaskLt())]
                    : active_delta_decode_table[delta_code];
            }
            stream_pos += __popc(delta_mask);

            const index_t lane_delta = active ? delta : 0;
            const index_t prefix_delta = rank_row_delta_warp_prefix_sum(lane_delta, lane);
            const index_t total_delta = rank_row_delta_warp_sum(lane_delta);

            value_word_t value { .value = active && value_has_rank_bits && value_code != 0
                ? active_value_decode_table[value_code]
                : value_t() };
            const bool value_escaped = active && (!value_has_rank_bits || value_code == 0);
            const thread_mask_t value_mask_threads = __ballot_sync(ALL_THREADS_MASK, value_escaped);
            const word_t value_pos = __popc(value_mask_threads & cub::LaneMaskLt());
            const word_t value_count = __popc(value_mask_threads);
            for (word_t value_word = 0; value_word < VALUE_SIZE_WORDS; value_word++) {
                if (value_escaped) value.word[value_word] = stream_pos[value_pos];
                stream_pos += value_count;
            }

            const thread_mask_t active_mask = __ballot_sync(ALL_THREADS_MASK, active);
            if (active) {
                const index_t element_col = col + prefix_delta;
                const index_t row = (index_t)row_base + (index_t)row_delta;
                const value_t contribution = value.value * vec[element_col];
                rank_row_delta_add_by_row(res, active_mask, row, contribution);
            }
            col += total_delta;
        }
    }

    assert(stream_pos == stream[warp + 1]);
}

int rank_row_delta_spmat_vec_mul_kernel_prepare(
    const rank_row_delta_spmat_t& spmat,
    rank_row_delta_kernel_launch_config_t& config,
    word_t block_threads
) {
    block_threads = csr_dtans_default_block_threads(
        block_threads,
        "CSR_DTANS_RANK_ROWDELTA_BLOCK_THREADS",
        BLOCK_SIZE_THREADS
    );
    if (!csr_dtans_block_threads_is_valid(block_threads) || block_threads == 0) return RETURN_ERROR;
    config.block_threads = block_threads;
    config.launch_blocks = spmat.group_count == 0
        ? 0
        : csr_dtans_blocks_for_warps(spmat.group_count, block_threads);

    if (spmat.group_count == 0) {
        config.shared_memory_size = 0;
        config.use_shared_tables = false;
        return RETURN_SUCCESS;
    }

    if (spmat.pair_bits == 0) {
        config.shared_memory_size = 0;
        config.use_shared_tables = false;
        return RETURN_SUCCESS;
    }

    size_t shared_memory_size = rank_row_delta_shared_memory_size_bytes(spmat.delta_table_size, spmat.value_table_size);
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

    #define CONFIGURE_RANK_ROW_DELTA(tpl_pair_bits, tpl_pairs_per_word, tpl_row_bits) \
        do { \
            CHECK_CUDA(cudaFuncSetAttribute(rank_row_delta_spmat_vec_mul_kernel<tpl_pair_bits, tpl_pairs_per_word, tpl_row_bits>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared_memory_size)); \
        } while (false)

    #define CONFIGURE_RANK_ROW_DELTA_ROW_BITS(tpl_pair_bits, tpl_pairs_per_word) \
        do { \
            switch (spmat.row_bits) { \
                case 0: CONFIGURE_RANK_ROW_DELTA(tpl_pair_bits, tpl_pairs_per_word, 0); break; \
                case 1: CONFIGURE_RANK_ROW_DELTA(tpl_pair_bits, tpl_pairs_per_word, 1); break; \
                case 2: CONFIGURE_RANK_ROW_DELTA(tpl_pair_bits, tpl_pairs_per_word, 2); break; \
                case 3: CONFIGURE_RANK_ROW_DELTA(tpl_pair_bits, tpl_pairs_per_word, 3); break; \
                case 4: CONFIGURE_RANK_ROW_DELTA(tpl_pair_bits, tpl_pairs_per_word, 4); break; \
                case 5: CONFIGURE_RANK_ROW_DELTA(tpl_pair_bits, tpl_pairs_per_word, 5); break; \
                default: return RETURN_ERROR; \
            } \
        } while (false)

    switch (spmat.pair_bits) {
        case 0: CONFIGURE_RANK_ROW_DELTA_ROW_BITS(0, 1); break;
        case 1: CONFIGURE_RANK_ROW_DELTA_ROW_BITS(1, 32); break;
        case 2: CONFIGURE_RANK_ROW_DELTA_ROW_BITS(2, 16); break;
        case 4: CONFIGURE_RANK_ROW_DELTA_ROW_BITS(4, 8); break;
        case 8: CONFIGURE_RANK_ROW_DELTA_ROW_BITS(8, 4); break;
        case 16: CONFIGURE_RANK_ROW_DELTA_ROW_BITS(16, 2); break;
        case 32: CONFIGURE_RANK_ROW_DELTA_ROW_BITS(32, 1); break;
        default: return RETURN_ERROR;
    }

    #undef CONFIGURE_RANK_ROW_DELTA_ROW_BITS
    #undef CONFIGURE_RANK_ROW_DELTA
    return RETURN_SUCCESS;
}

#define RANK_ROW_DELTA_KERNEL_ARGS \
    spmat.d_delta_decode_table, \
    spmat.d_value_decode_table, \
    spmat.delta_table_size, \
    spmat.value_table_size, \
    spmat.d_streams, \
    spmat.d_group_nnz, \
    spmat.nrows, \
    spmat.rows_per_warp, \
    spmat.value_bits, \
    config.use_shared_tables, \
    d_vec, \
    d_res

    #define LAUNCH_RANK_ROW_DELTA(tpl_pair_bits, tpl_pairs_per_word, tpl_row_bits) \
    do { \
        rank_row_delta_spmat_vec_mul_kernel<tpl_pair_bits, tpl_pairs_per_word, tpl_row_bits><<<config.launch_blocks, config.block_threads, config.shared_memory_size>>>(RANK_ROW_DELTA_KERNEL_ARGS); \
    } while (false)

    #define DISPATCH_RANK_ROW_DELTA_ROW_BITS(tpl_pair_bits, tpl_pairs_per_word) \
    do { \
        switch (spmat.row_bits) { \
            case 0: LAUNCH_RANK_ROW_DELTA(tpl_pair_bits, tpl_pairs_per_word, 0); break; \
            case 1: LAUNCH_RANK_ROW_DELTA(tpl_pair_bits, tpl_pairs_per_word, 1); break; \
            case 2: LAUNCH_RANK_ROW_DELTA(tpl_pair_bits, tpl_pairs_per_word, 2); break; \
            case 3: LAUNCH_RANK_ROW_DELTA(tpl_pair_bits, tpl_pairs_per_word, 3); break; \
            case 4: LAUNCH_RANK_ROW_DELTA(tpl_pair_bits, tpl_pairs_per_word, 4); break; \
            case 5: LAUNCH_RANK_ROW_DELTA(tpl_pair_bits, tpl_pairs_per_word, 5); break; \
            default: return RETURN_ERROR; \
        } \
    } while (false)

int rank_row_delta_spmat_vec_mul_kernel_call(
    const rank_row_delta_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res
) {
    rank_row_delta_kernel_launch_config_t config;
    CHECK_CALL(rank_row_delta_spmat_vec_mul_kernel_prepare(spmat, config));
    return rank_row_delta_spmat_vec_mul_kernel_call(spmat, d_vec, d_res, config);
}

int rank_row_delta_spmat_vec_mul_kernel_call(
    const rank_row_delta_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    const rank_row_delta_kernel_launch_config_t& config
) {
    if (spmat.group_count == 0) return RETURN_SUCCESS;
    if (config.launch_blocks == 0) return RETURN_SUCCESS;
    if (spmat.pair_bits == 0) {
        if (spmat.rows_per_warp != 1 || spmat.row_bits != 0) return RETURN_ERROR;
        rank_row_delta0_c1_spmat_vec_mul_kernel<<<config.launch_blocks, config.block_threads, 0>>>(
            spmat.d_streams,
            spmat.d_group_nnz,
            spmat.nrows,
            d_vec,
            d_res
        );
        return RETURN_SUCCESS;
    }
    switch (spmat.pair_bits) {
        case 1: DISPATCH_RANK_ROW_DELTA_ROW_BITS(1, 32); break;
        case 2: DISPATCH_RANK_ROW_DELTA_ROW_BITS(2, 16); break;
        case 4: DISPATCH_RANK_ROW_DELTA_ROW_BITS(4, 8); break;
        case 8: DISPATCH_RANK_ROW_DELTA_ROW_BITS(8, 4); break;
        case 16: DISPATCH_RANK_ROW_DELTA_ROW_BITS(16, 2); break;
        case 32: DISPATCH_RANK_ROW_DELTA_ROW_BITS(32, 1); break;
        default: return RETURN_ERROR;
    }
    return RETURN_SUCCESS;
}

#undef DISPATCH_RANK_ROW_DELTA_ROW_BITS
#undef LAUNCH_RANK_ROW_DELTA
#undef RANK_ROW_DELTA_KERNEL_ARGS
