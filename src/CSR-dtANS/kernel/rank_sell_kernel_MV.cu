#include <cuda.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
#include <cub/cub.cuh>

#include "CSR-dtANS/kernel/block_thread_config.hpp"
#include "CSR-dtANS/kernel/rank_sell_kernel_MV.h"
#include "CSR-dtANS/rank_sell_matrix.hpp"
#include "CSR-dtANS/kernel/spmv_fma.hpp"
#include "check.hpp"
#include "return_codes.h"

namespace {

__host__ __device__ inline size_t rank_sell_align_up(const size_t value, const size_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

__host__ __device__ inline size_t rank_sell_value_table_shared_offset(const word_t delta_table_size) {
    return rank_sell_align_up(delta_table_size * sizeof(index_t), alignof(value_t));
}

__host__ __device__ inline size_t rank_sell_shared_memory_size_bytes(
    const word_t delta_table_size,
    const word_t value_table_size
) {
    return rank_sell_value_table_shared_offset(delta_table_size) + value_table_size * sizeof(value_t);
}

__device__ __forceinline__ word_t rank_sell_mask_from_bits(const word_t bits) {
    return bits == 8 * sizeof(word_t) ? WORD_T_MAX : ((1U << bits) - 1);
}

template<word_t BITS>
__device__ __forceinline__ word_t rank_sell_static_mask_from_bits() {
    if constexpr (BITS == 8 * sizeof(word_t)) {
        return WORD_T_MAX;
    } else {
        return (1U << BITS) - 1;
    }
}

__device__ __forceinline__ void rank_sell_load_delta(
    index_t& col,
    const index_t delta,
    const bool load,
    const bool active,
    const thread_mask_t active_mask,
    const word_t*& escape_pos
) {
    const thread_mask_t load_mask = __ballot_sync(ALL_THREADS_MASK, load);
    if (load) {
        col += escape_pos[__popc(load_mask & cub::LaneMaskLt())];
    } else if (active) {
        col += delta;
    }
    escape_pos += __popc(load_mask);
    (void)active_mask;
}

__device__ __forceinline__ void rank_sell_load_delta_active(
    index_t& col,
    const bool active,
    const thread_mask_t active_mask,
    const word_t*& escape_pos
) {
    if (active) {
        col += escape_pos[__popc(active_mask & cub::LaneMaskLt())];
    }
    escape_pos += __popc(active_mask);
}

__device__ __forceinline__ void rank_sell_load_value(
    value_word_t& value,
    const bool load,
    const word_t*& escape_pos
) {
    const thread_mask_t load_mask = __ballot_sync(ALL_THREADS_MASK, load);
    const word_t load_count = __popc(load_mask);
    const word_t pos = __popc(load_mask & cub::LaneMaskLt());
    #pragma unroll
    for (word_t value_word = 0; value_word < VALUE_SIZE_WORDS; value_word++) {
        if (load) {
            value.word[value_word] = escape_pos[pos];
        }
        escape_pos += load_count;
    }
}

__device__ __forceinline__ void rank_sell_load_value_active(
    value_word_t& value,
    const bool active,
    const thread_mask_t active_mask,
    const word_t*& escape_pos
) {
    const word_t load_count = __popc(active_mask);
    const word_t pos = __popc(active_mask & cub::LaneMaskLt());
    #pragma unroll
    for (word_t value_word = 0; value_word < VALUE_SIZE_WORDS; value_word++) {
        if (active) {
            value.word[value_word] = escape_pos[pos];
        }
        escape_pos += load_count;
    }
}

template<word_t PAIR_BITS>
__device__ __forceinline__ void rank_sell_process_slot(
    const index_t* const __restrict__ delta_decode_table,
    const value_t* const __restrict__ value_decode_table,
    const word_t packed_word,
    const word_t pair_id,
    const word_t value_bits,
    const thread_mask_t active_mask,
    const bool active,
    const value_t* const __restrict__ vec,
    const word_t*& escape_pos,
    index_t& col,
    value_t& result
) {
    if (!active_mask) return;

    const bool packed_word_zero = active && packed_word == 0;
    word_t pair = 0;
    if (active && !packed_word_zero) {
        if constexpr (PAIR_BITS == 8 * sizeof(word_t)) {
            pair = packed_word;
        } else {
            pair = (packed_word >> (pair_id * PAIR_BITS)) & rank_sell_static_mask_from_bits<PAIR_BITS>();
        }
    }

    const bool delta_has_rank_bits = value_bits < PAIR_BITS;
    const bool value_has_rank_bits = value_bits > 0;
    const word_t value_mask = value_has_rank_bits ? rank_sell_mask_from_bits(value_bits) : 0;
    const word_t delta_code = active && delta_has_rank_bits ? pair >> value_bits : 0;
    const word_t value_code = active && value_has_rank_bits
        ? (value_bits == 8 * sizeof(word_t) ? pair : (pair & value_mask))
        : 0;

    if (!delta_has_rank_bits) {
        rank_sell_load_delta_active(col, active, active_mask, escape_pos);
    } else {
        const bool delta_escaped = active && (packed_word_zero || delta_code == 0);
        const index_t delta = active && !packed_word_zero && delta_code != 0
            ? delta_decode_table[delta_code]
            : 0;
        rank_sell_load_delta(col, delta, delta_escaped, active, active_mask, escape_pos);
    }

    value_word_t value {
        .value = active && !packed_word_zero && value_has_rank_bits && value_code != 0
            ? value_decode_table[value_code]
            : value_t()
    };
    if (!value_has_rank_bits) {
        rank_sell_load_value_active(value, active, active_mask, escape_pos);
    } else {
        const bool value_escaped = active && (packed_word_zero || value_code == 0);
        rank_sell_load_value(value, value_escaped, escape_pos);
    }

    if (active) {
        result = spmv_fma(value.value, vec[col], result);
    }
}

template<word_t PAIR_BITS, word_t PAIRS_PER_WORD, word_t SLICE_SIZE, bool USE_SHARED_TABLES>
__global__ void rank_sell_spmat_vec_mul_kernel(
    const index_t* const __restrict__ delta_decode_table,
    const value_t* const __restrict__ value_decode_table,
    const word_t delta_table_size,
    const word_t value_table_size,
    const word_t* const __restrict__ packed_stream,
    const word_t* const __restrict__ escape_stream,
    const size_t* const __restrict__ packed_offsets,
    const size_t* const __restrict__ escape_offsets,
    const index_t* const __restrict__ slice_lengths,
    const index_t* const __restrict__ row_lengths,
    const index_t nrows,
    const index_t slices,
    const word_t value_bits,
    const value_t* const __restrict__ vec,
    value_t* const __restrict__ res
) {
    const index_t* active_delta_decode_table = delta_decode_table;
    const value_t* active_value_decode_table = value_decode_table;
    extern __shared__ uint8_t shared_memory[];
    if constexpr (USE_SHARED_TABLES) {
        auto block = cooperative_groups::this_thread_block();
        index_t* s_delta_decode_table = reinterpret_cast<index_t*>(shared_memory);
        value_t* s_value_decode_table = reinterpret_cast<value_t*>(
            shared_memory + rank_sell_value_table_shared_offset(delta_table_size)
        );
        cooperative_groups::memcpy_async(block, s_delta_decode_table, delta_decode_table, delta_table_size * sizeof(index_t));
        cooperative_groups::memcpy_async(block, s_value_decode_table, value_decode_table, value_table_size * sizeof(value_t));
        cooperative_groups::wait(block);
        active_delta_decode_table = s_delta_decode_table;
        active_value_decode_table = s_value_decode_table;
    }

    const index_t global_thread = blockIdx.x * blockDim.x + threadIdx.x;
    const index_t warp = global_thread / WARP_SIZE;
    if (warp >= slices) return;

    const word_t lane = cub::LaneId();
    const bool lane_in_slice = lane < SLICE_SIZE;
    const index_t row = warp * SLICE_SIZE + lane;
    const bool row_valid = lane_in_slice && row < nrows;
    const index_t slice_length = slice_lengths[warp];
    const word_t* const packed_base = packed_stream + packed_offsets[warp];
    const word_t* escape_pos = escape_stream + escape_offsets[warp];

    index_t col = WORD_T_MAX;
    value_t result = 0;

    for (index_t slice_col = 0; slice_col < slice_length; slice_col++) {
        const bool active = row_valid && slice_col < row_lengths[row];
        const thread_mask_t active_mask = __ballot_sync(ALL_THREADS_MASK, active);
        word_t packed_word = 0;
        word_t pair_id = 0;
        if constexpr (PAIR_BITS != 0) {
            word_t source_lane = 0;
            word_t leader_word = 0;
            if (lane_in_slice) {
                const size_t local_slot = (size_t)slice_col * SLICE_SIZE + lane;
                const size_t packed_index = local_slot / PAIRS_PER_WORD;
                const size_t group_first_slot = packed_index * PAIRS_PER_WORD;
                const size_t column_first_slot = (size_t)slice_col * SLICE_SIZE;
                source_lane =
                    (group_first_slot >= column_first_slot && group_first_slot < column_first_slot + SLICE_SIZE)
                        ? (word_t)(group_first_slot - column_first_slot)
                        : 0;
                leader_word = lane == source_lane ? packed_base[packed_index] : 0;
                pair_id = local_slot % PAIRS_PER_WORD;
            }
            packed_word = __shfl_sync(ALL_THREADS_MASK, leader_word, source_lane);
        }

        rank_sell_process_slot<PAIR_BITS>(
            active_delta_decode_table,
            active_value_decode_table,
            packed_word,
            pair_id,
            value_bits,
            active_mask,
            active,
            vec,
            escape_pos,
            col,
            result
        );
    }

    if (row_valid) {
        res[row] = result;
    }
}

} // namespace

int rank_sell_spmat_vec_mul_kernel_prepare(
    const rank_sell_spmat_t& spmat,
    rank_sell_kernel_launch_config_t& config,
    word_t block_threads
) {
    if (!rank_sell_slice_size_is_supported(spmat.slice_size)) {
        return RETURN_ERROR;
    }
    block_threads = csr_dtans_default_block_threads(
        block_threads,
        "CSR_DTANS_RANK_SELL_BLOCK_THREADS",
        RANK_SELL_BLOCK_THREADS
    );
    if (!csr_dtans_block_threads_is_valid(block_threads) || block_threads == 0) return RETURN_ERROR;
    config.block_threads = block_threads;
    config.launch_blocks = spmat.slices <= 0
        ? 0
        : csr_dtans_blocks_for_warps((size_t)spmat.slices, block_threads);

    if (spmat.pair_bits == 0) {
        config.shared_memory_size = 0;
        config.use_shared_tables = false;
        return RETURN_SUCCESS;
    }

    const size_t shared_memory_size = rank_sell_shared_memory_size_bytes(
        spmat.delta_table_size,
        spmat.value_table_size
    );

    int device = 0;
    CHECK_CUDA(cudaGetDevice(&device));
    int max_shared_memory_size = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(&max_shared_memory_size, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    if (max_shared_memory_size <= 0) {
        CHECK_CUDA(cudaDeviceGetAttribute(&max_shared_memory_size, cudaDevAttrMaxSharedMemoryPerBlock, device));
    }

    config.use_shared_tables = shared_memory_size <= (size_t)max_shared_memory_size;
    config.shared_memory_size = config.use_shared_tables ? shared_memory_size : 0;
    if (!config.use_shared_tables || shared_memory_size == 0) return RETURN_SUCCESS;

#define CONFIGURE_RANK_SELL_KERNEL(tpl_pair_bits, tpl_pairs_per_word, tpl_slice_size) \
    if (spmat.pair_bits == tpl_pair_bits && spmat.slice_size == tpl_slice_size) { \
        CHECK_CUDA(cudaFuncSetAttribute( \
            rank_sell_spmat_vec_mul_kernel<tpl_pair_bits, tpl_pairs_per_word, tpl_slice_size, true>, \
            cudaFuncAttributeMaxDynamicSharedMemorySize, \
            (int)shared_memory_size)); \
        return RETURN_SUCCESS; \
    }

#define CONFIGURE_RANK_SELL_SLICE(tpl_pair_bits, tpl_pairs_per_word) \
    CONFIGURE_RANK_SELL_KERNEL(tpl_pair_bits, tpl_pairs_per_word, 1) \
    CONFIGURE_RANK_SELL_KERNEL(tpl_pair_bits, tpl_pairs_per_word, 2) \
    CONFIGURE_RANK_SELL_KERNEL(tpl_pair_bits, tpl_pairs_per_word, 4) \
    CONFIGURE_RANK_SELL_KERNEL(tpl_pair_bits, tpl_pairs_per_word, 8) \
    CONFIGURE_RANK_SELL_KERNEL(tpl_pair_bits, tpl_pairs_per_word, 16) \
    CONFIGURE_RANK_SELL_KERNEL(tpl_pair_bits, tpl_pairs_per_word, 32)

    CONFIGURE_RANK_SELL_SLICE(1, 32)
    CONFIGURE_RANK_SELL_SLICE(2, 16)
    CONFIGURE_RANK_SELL_SLICE(4, 8)
    CONFIGURE_RANK_SELL_SLICE(8, 4)
    CONFIGURE_RANK_SELL_SLICE(16, 2)
    CONFIGURE_RANK_SELL_SLICE(32, 1)

#undef CONFIGURE_RANK_SELL_SLICE
#undef CONFIGURE_RANK_SELL_KERNEL

    return RETURN_ERROR;
}

int rank_sell_spmat_vec_mul_kernel_call(
    const rank_sell_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res
) {
    rank_sell_kernel_launch_config_t config;
    CHECK_CALL(rank_sell_spmat_vec_mul_kernel_prepare(spmat, config));
    return rank_sell_spmat_vec_mul_kernel_call(spmat, d_vec, d_res, config);
}

int rank_sell_spmat_vec_mul_kernel_call(
    const rank_sell_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    const rank_sell_kernel_launch_config_t& config
) {
    if (config.launch_blocks == 0) return RETURN_SUCCESS;
    const size_t shared_memory_size = config.use_shared_tables ? config.shared_memory_size : 0;

#define LAUNCH_RANK_SELL_KERNEL(tpl_pair_bits, tpl_pairs_per_word, tpl_slice_size, tpl_use_shared_tables) \
    rank_sell_spmat_vec_mul_kernel<tpl_pair_bits, tpl_pairs_per_word, tpl_slice_size, tpl_use_shared_tables> \
        <<<config.launch_blocks, config.block_threads, shared_memory_size>>>( \
            spmat.d_delta_decode_table, \
            spmat.d_value_decode_table, \
            spmat.delta_table_size, \
            spmat.value_table_size, \
            spmat.d_packed_stream, \
            spmat.d_escape_stream, \
            spmat.d_packed_offsets, \
            spmat.d_escape_offsets, \
            spmat.d_slice_lengths, \
            spmat.d_row_lengths, \
            spmat.nrows, \
            spmat.slices, \
            spmat.value_bits, \
            d_vec, \
            d_res);

#define DISPATCH_RANK_SELL_SLICE(tpl_pair_bits, tpl_pairs_per_word, tpl_slice_size) \
    if (spmat.pair_bits == tpl_pair_bits && spmat.slice_size == tpl_slice_size) { \
        if (config.use_shared_tables) { \
            LAUNCH_RANK_SELL_KERNEL(tpl_pair_bits, tpl_pairs_per_word, tpl_slice_size, true) \
        } else { \
            LAUNCH_RANK_SELL_KERNEL(tpl_pair_bits, tpl_pairs_per_word, tpl_slice_size, false) \
        } \
        return RETURN_SUCCESS; \
    }

#define DISPATCH_RANK_SELL_PAIR(tpl_pair_bits, tpl_pairs_per_word) \
    DISPATCH_RANK_SELL_SLICE(tpl_pair_bits, tpl_pairs_per_word, 1) \
    DISPATCH_RANK_SELL_SLICE(tpl_pair_bits, tpl_pairs_per_word, 2) \
    DISPATCH_RANK_SELL_SLICE(tpl_pair_bits, tpl_pairs_per_word, 4) \
    DISPATCH_RANK_SELL_SLICE(tpl_pair_bits, tpl_pairs_per_word, 8) \
    DISPATCH_RANK_SELL_SLICE(tpl_pair_bits, tpl_pairs_per_word, 16) \
    DISPATCH_RANK_SELL_SLICE(tpl_pair_bits, tpl_pairs_per_word, 32)

    DISPATCH_RANK_SELL_PAIR(0, 1)
    DISPATCH_RANK_SELL_PAIR(1, 32)
    DISPATCH_RANK_SELL_PAIR(2, 16)
    DISPATCH_RANK_SELL_PAIR(4, 8)
    DISPATCH_RANK_SELL_PAIR(8, 4)
    DISPATCH_RANK_SELL_PAIR(16, 2)
    DISPATCH_RANK_SELL_PAIR(32, 1)

#undef DISPATCH_RANK_SELL_PAIR
#undef DISPATCH_RANK_SELL_SLICE
#undef LAUNCH_RANK_SELL_KERNEL

    return RETURN_ERROR;
}
