#include <cuda.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
#include <cub/cub.cuh>

#include "CSR-dtANS/kernel/block_thread_config.hpp"
#include "CSR-dtANS/kernel/rank8_kernel_MV.h"
#include "CSR-dtANS/kernel/read_only_cache.cuh"
#include "CSR-dtANS/kernel/spmv_fma.hpp"
#include "check.hpp"
#include "return_codes.h"

__host__ __device__ inline size_t rank_align_up(const size_t value, const size_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

__host__ __device__ inline size_t rank_value_table_shared_offset(const word_t delta_table_size) {
    return rank_align_up(delta_table_size * sizeof(index_t), alignof(value_t));
}

__host__ __device__ inline size_t rank_shared_memory_size_bytes(
    const word_t delta_table_size,
    const word_t value_table_size
) {
    return rank_value_table_shared_offset(delta_table_size) + value_table_size * sizeof(value_t);
}

__device__ inline word_t rank_mask_from_bits(const word_t bits) {
    return bits == 8 * sizeof(word_t) ? WORD_T_MAX : ((1U << bits) - 1);
}

template<word_t BITS>
__device__ inline word_t rank_static_mask_from_bits() {
    if constexpr (BITS == 8 * sizeof(word_t)) {
        return WORD_T_MAX;
    } else {
        return (1U << BITS) - 1;
    }
}

__device__ inline void rank_load_delta(
    index_t& col,
    const index_t delta,
    const bool load,
    const bool active,
    const word_t *& stream_pos,
    const thread_mask_t active_mask
) {
    thread_mask_t threads_which_load = __ballot_sync(ALL_THREADS_MASK, load);
    if (load) col += csr_dtans_ro_load(stream_pos + __popc(threads_which_load & cub::LaneMaskLt()));
    else if (active) col += delta;
    stream_pos += __popc(threads_which_load);
}

__device__ inline void rank_load_delta_active(
    index_t& col,
    const bool active,
    const word_t *& stream_pos,
    const thread_mask_t active_mask
) {
    if (active) col += csr_dtans_ro_load(stream_pos + __popc(active_mask & cub::LaneMaskLt()));
    stream_pos += __popc(active_mask);
}

__device__ inline void rank_load_value(
    value_word_t& value,
    const bool load,
    const word_t *& stream_pos,
    const thread_mask_t active_mask
) {
    thread_mask_t threads_which_load = __ballot_sync(ALL_THREADS_MASK, load);
    word_t computing_threads_count = __popc(threads_which_load);
    word_t pos = __popc(threads_which_load & cub::LaneMaskLt());
    for (int i = 0; i < VALUE_SIZE_WORDS; i++) {
        if (load) value.word[i] = csr_dtans_ro_load(stream_pos + pos);
        stream_pos += computing_threads_count;
    }
}

__device__ inline void rank_load_value_active(
    value_word_t& value,
    const bool active,
    const word_t *& stream_pos,
    const thread_mask_t active_mask
) {
    const word_t active_threads_count = __popc(active_mask);
    const word_t pos = __popc(active_mask & cub::LaneMaskLt());
    for (int i = 0; i < VALUE_SIZE_WORDS; i++) {
        if (active) value.word[i] = csr_dtans_ro_load(stream_pos + pos);
        stream_pos += active_threads_count;
    }
}

template<word_t PAIR_BITS, bool USE_READ_ONLY_TABLES>
__device__ inline void rank_process_pair(
    const index_t* const __restrict__ delta_decode_table,
    const value_t* const __restrict__ value_decode_table,
    const word_t packed_word,
    const word_t pair_id,
    const word_t value_bits,
    const value_t* const __restrict__ vec,
    const word_t *& stream_pos,
    index_t& col,
    value_t& result,
    word_t& work_count
) {
    thread_mask_t active_mask = __ballot_sync(ALL_THREADS_MASK, work_count > 0);
    if (!active_mask) return;

    const bool active = work_count > 0;
    const bool packed_word_zero = active && packed_word == 0;
    word_t pair = 0;
    if (active && !packed_word_zero) {
        if constexpr (PAIR_BITS == 8 * sizeof(word_t)) {
            pair = packed_word;
        } else {
            pair = (packed_word >> (pair_id * PAIR_BITS)) & rank_static_mask_from_bits<PAIR_BITS>();
        }
    }
    const bool delta_has_rank_bits = value_bits < PAIR_BITS;
    const bool value_has_rank_bits = value_bits > 0;
    const word_t value_mask = value_has_rank_bits ? rank_mask_from_bits(value_bits) : 0;
    const word_t delta_code = active && delta_has_rank_bits ? pair >> value_bits : 0;
    const word_t value_code = active && value_has_rank_bits ? (value_bits == 8 * sizeof(word_t) ? pair : (pair & value_mask)) : 0;

    if (!delta_has_rank_bits) {
        rank_load_delta_active(col, active, stream_pos, active_mask);
    } else {
        const bool delta_escaped = active && (packed_word_zero || delta_code == 0);
        const index_t delta = active && !packed_word_zero && delta_code != 0
            ? csr_dtans_maybe_ro_load<USE_READ_ONLY_TABLES>(delta_decode_table + delta_code)
            : 0;
        rank_load_delta(col, delta, delta_escaped, active, stream_pos, active_mask);
    }

    value_word_t value {
        .value = active && !packed_word_zero && value_has_rank_bits && value_code != 0
            ? csr_dtans_maybe_ro_load<USE_READ_ONLY_TABLES>(value_decode_table + value_code)
            : value_t()
    };
    if (!value_has_rank_bits) {
        rank_load_value_active(value, active, stream_pos, active_mask);
    } else {
        const bool value_escaped = active && (packed_word_zero || value_code == 0);
        rank_load_value(value, value_escaped, stream_pos, active_mask);
    }

    if (active) {
        result = spmv_fma(value.value, csr_dtans_ro_load(vec + col), result);
        work_count--;
    }
}

template<word_t ROWS_PER_THREAD>
__device__ inline void rank_flush_finished_rows(
    const index_t nrows,
    const uint32_t thread_id,
    const word_t row_work_counts[ROWS_PER_THREAD],
    word_t& local_row,
    word_t& remaining_in_row,
    index_t& col,
    value_t& result,
    value_t* const __restrict__ res
) {
    while (local_row < ROWS_PER_THREAD && remaining_in_row == 0) {
        const size_t row = (size_t)thread_id * ROWS_PER_THREAD + local_row;
        if (row < (size_t)nrows) res[row] = result;
        local_row++;
        result = 0;
        col = WORD_T_MAX;
        remaining_in_row = local_row < ROWS_PER_THREAD ? row_work_counts[local_row] : 0;
    }
}

template<word_t PAIR_BITS, word_t PAIRS_PER_WORD, word_t ROWS_PER_THREAD, bool USE_SHARED_TABLES>
__device__ void rank_spmat_vec_mul_kernel_impl(
    const index_t* const __restrict__ delta_decode_table,
    const value_t* const __restrict__ value_decode_table,
    const word_t delta_table_size,
    const word_t value_table_size,
    const word_t* const * const __restrict__ stream,
    const index_t nrows,
    const word_t value_bits,
    const value_t* const __restrict__ vec,
    value_t* const __restrict__ res
) {
    uint32_t thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t warp_id = thread_id / warpSize;

    const word_t *stream_pos = stream[warp_id];

    const index_t* active_delta_decode_table = delta_decode_table;
    const value_t* active_value_decode_table = value_decode_table;
    extern __shared__ uint8_t shared_memory[];
    if constexpr (USE_SHARED_TABLES) {
        auto block = cooperative_groups::this_thread_block();
        index_t* s_delta_decode_table = reinterpret_cast<index_t*>(shared_memory);
        value_t* s_value_decode_table = reinterpret_cast<value_t*>(shared_memory + rank_value_table_shared_offset(delta_table_size));
        cooperative_groups::memcpy_async(block, s_delta_decode_table, delta_decode_table, delta_table_size * sizeof(index_t));
        cooperative_groups::memcpy_async(block, s_value_decode_table, value_decode_table, value_table_size * sizeof(value_t));
        cooperative_groups::wait(block);
        active_delta_decode_table = s_delta_decode_table;
        active_value_decode_table = s_value_decode_table;
    }

    word_t row_work_counts[ROWS_PER_THREAD];
    word_t work_count = 0;
    #pragma unroll
    for (word_t local_row = 0; local_row < ROWS_PER_THREAD; local_row++) {
        const word_t row_work_count = csr_dtans_ro_load(stream_pos + cub::LaneId());
        row_work_counts[local_row] = row_work_count;
        work_count += row_work_count;
        stream_pos += warpSize;
    }

    word_t local_row = 0;
    word_t remaining_in_row = row_work_counts[0];
    index_t col = WORD_T_MAX;
    value_t result = 0;
    rank_flush_finished_rows<ROWS_PER_THREAD>(nrows, thread_id, row_work_counts, local_row, remaining_in_row, col, result, res);

    while (__any_sync(ALL_THREADS_MASK, work_count > 0)) {
        word_t packed_word = 0;
        if constexpr (PAIR_BITS == 0) {
            const bool processed = work_count > 0;
            rank_process_pair<PAIR_BITS, !USE_SHARED_TABLES>(active_delta_decode_table, active_value_decode_table, packed_word, 0, value_bits, vec, stream_pos, col, result, work_count);
            if (processed) {
                remaining_in_row--;
                rank_flush_finished_rows<ROWS_PER_THREAD>(nrows, thread_id, row_work_counts, local_row, remaining_in_row, col, result, res);
            }
        } else {
            thread_mask_t active_mask = __ballot_sync(ALL_THREADS_MASK, work_count > 0);
            if (work_count) {
                packed_word = csr_dtans_ro_load(stream_pos + __popc(active_mask & cub::LaneMaskLt()));
            }
            stream_pos += __popc(active_mask);

            #pragma unroll
            for (word_t pair = 0; pair < PAIRS_PER_WORD; pair++) {
                const bool processed = work_count > 0;
                rank_process_pair<PAIR_BITS, !USE_SHARED_TABLES>(active_delta_decode_table, active_value_decode_table, packed_word, pair, value_bits, vec, stream_pos, col, result, work_count);
                if (processed) {
                    remaining_in_row--;
                    rank_flush_finished_rows<ROWS_PER_THREAD>(nrows, thread_id, row_work_counts, local_row, remaining_in_row, col, result, res);
                }
            }
        }
    }
}

#define RANK_KERNEL_ARGS \
    const index_t* const __restrict__ delta_decode_table, \
    const value_t* const __restrict__ value_decode_table, \
    const word_t delta_table_size, \
    const word_t value_table_size, \
    const word_t* const * const __restrict__ stream, \
    const index_t nrows, \
    const word_t value_bits, \
    const value_t* const __restrict__ vec, \
    value_t* const __restrict__ res

template<word_t PAIR_BITS, word_t PAIRS_PER_WORD, word_t ROWS_PER_THREAD, bool USE_SHARED_TABLES, word_t BLOCK_THREADS>
__launch_bounds__(BLOCK_THREADS, BLOCKS_PER_SM)
__global__ void rank_spmat_vec_mul_kernel(RANK_KERNEL_ARGS) {
    rank_spmat_vec_mul_kernel_impl<PAIR_BITS, PAIRS_PER_WORD, ROWS_PER_THREAD, USE_SHARED_TABLES>(
        delta_decode_table,
        value_decode_table,
        delta_table_size,
        value_table_size,
        stream,
        nrows,
        value_bits,
        vec,
        res
    );
}

int rank8_spmat_vec_mul_kernel_prepare(
    const rank8_spmat_t& spmat,
    rank8_kernel_launch_config_t& config,
    word_t block_threads
) {
    block_threads = csr_dtans_default_block_threads(
        block_threads,
        "CSR_DTANS_RANK_BLOCK_THREADS",
        BLOCK_SIZE_THREADS
    );
    if (!csr_dtans_block_threads_is_valid(block_threads) || block_threads == 0) return RETURN_ERROR;
    config.block_threads = block_threads;
    const size_t total_warps = (size_t)spmat.blocks * BLOCK_SIZE_WARPS;
    config.launch_blocks = total_warps == 0 ? 0 : csr_dtans_blocks_for_warps(total_warps, block_threads);

    if (spmat.pair_bits == 0) {
        config.shared_memory_size = 0;
        config.use_shared_tables = false;
        return 0;
    }

    size_t shared_memory_size = rank_shared_memory_size_bytes(spmat.delta_table_size, spmat.value_table_size);
    int device;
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

    if (!use_shared_tables) return 0;

    #define CONFIGURE_RANK_KERNEL_BLOCK(pair_bits, pairs_per_word, rows_per_thread, block_threads) \
        do { \
            CHECK_CUDA(cudaFuncSetAttribute(rank_spmat_vec_mul_kernel<pair_bits, pairs_per_word, rows_per_thread, true, block_threads>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared_memory_size)); \
        } while (false)

    #define CONFIGURE_RANK_KERNEL(pair_bits, pairs_per_word, rows_per_thread) \
        do { \
            CSR_DTANS_DISPATCH_BLOCK_THREADS(config.block_threads, CONFIGURE_RANK_KERNEL_BLOCK, pair_bits, pairs_per_word, rows_per_thread); \
        } while (false)

    #define CONFIGURE_RANK_ROWS(pair_bits, pairs_per_word) \
        do { \
            switch (spmat.rows_per_thread) { \
                case 1: CONFIGURE_RANK_KERNEL(pair_bits, pairs_per_word, 1); break; \
                case 2: CONFIGURE_RANK_KERNEL(pair_bits, pairs_per_word, 2); break; \
                case 3: CONFIGURE_RANK_KERNEL(pair_bits, pairs_per_word, 3); break; \
                case 4: CONFIGURE_RANK_KERNEL(pair_bits, pairs_per_word, 4); break; \
                case 5: CONFIGURE_RANK_KERNEL(pair_bits, pairs_per_word, 5); break; \
                case 6: CONFIGURE_RANK_KERNEL(pair_bits, pairs_per_word, 6); break; \
                case 7: CONFIGURE_RANK_KERNEL(pair_bits, pairs_per_word, 7); break; \
                case 8: CONFIGURE_RANK_KERNEL(pair_bits, pairs_per_word, 8); break; \
                default: return RETURN_ERROR; \
            } \
        } while (false)

    switch (spmat.pair_bits) {
        case 0:
            CONFIGURE_RANK_ROWS(0, 1);
            break;
        case 1:
            CONFIGURE_RANK_ROWS(1, 32);
            break;
        case 2:
            CONFIGURE_RANK_ROWS(2, 16);
            break;
        case 4:
            CONFIGURE_RANK_ROWS(4, 8);
            break;
        case 8:
            CONFIGURE_RANK_ROWS(8, 4);
            break;
        case 16:
            CONFIGURE_RANK_ROWS(16, 2);
            break;
        case 32:
            CONFIGURE_RANK_ROWS(32, 1);
            break;
        default:
            return RETURN_ERROR;
    }

    #undef CONFIGURE_RANK_ROWS
    #undef CONFIGURE_RANK_KERNEL
    #undef CONFIGURE_RANK_KERNEL_BLOCK

    return 0;
}

int rank8_spmat_vec_mul_kernel_call(
    const rank8_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res
) {
    rank8_kernel_launch_config_t config;
    CHECK_CALL(rank8_spmat_vec_mul_kernel_prepare(spmat, config));
    return rank8_spmat_vec_mul_kernel_call(spmat, d_vec, d_res, config);
}

int rank8_spmat_vec_mul_kernel_call(
    const rank8_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    const rank8_kernel_launch_config_t& config
) {
    #define LAUNCH_RANK_KERNEL_BLOCK(pair_bits, pairs_per_word, rows_per_thread, use_shared_tables, block_threads) \
        do { \
            rank_spmat_vec_mul_kernel<pair_bits, pairs_per_word, rows_per_thread, use_shared_tables, block_threads><<<config.launch_blocks, block_threads, shared_memory_size>>>( \
                spmat.d_delta_decode_table, \
                spmat.d_value_decode_table, \
                spmat.delta_table_size, \
                spmat.value_table_size, \
                spmat.d_streams, \
                spmat.nrows, \
                spmat.value_bits, \
                d_vec, \
                d_res \
            ); \
        } while (false)

    #define LAUNCH_RANK_KERNEL(pair_bits, pairs_per_word, rows_per_thread, use_shared_tables) \
        do { \
            CSR_DTANS_DISPATCH_BLOCK_THREADS(config.block_threads, LAUNCH_RANK_KERNEL_BLOCK, pair_bits, pairs_per_word, rows_per_thread, use_shared_tables); \
        } while (false)

    #define LAUNCH_RANK_ROWS(pair_bits, pairs_per_word, use_shared_tables) \
        do { \
            switch (spmat.rows_per_thread) { \
                case 1: LAUNCH_RANK_KERNEL(pair_bits, pairs_per_word, 1, use_shared_tables); break; \
                case 2: LAUNCH_RANK_KERNEL(pair_bits, pairs_per_word, 2, use_shared_tables); break; \
                case 3: LAUNCH_RANK_KERNEL(pair_bits, pairs_per_word, 3, use_shared_tables); break; \
                case 4: LAUNCH_RANK_KERNEL(pair_bits, pairs_per_word, 4, use_shared_tables); break; \
                case 5: LAUNCH_RANK_KERNEL(pair_bits, pairs_per_word, 5, use_shared_tables); break; \
                case 6: LAUNCH_RANK_KERNEL(pair_bits, pairs_per_word, 6, use_shared_tables); break; \
                case 7: LAUNCH_RANK_KERNEL(pair_bits, pairs_per_word, 7, use_shared_tables); break; \
                case 8: LAUNCH_RANK_KERNEL(pair_bits, pairs_per_word, 8, use_shared_tables); break; \
                default: return RETURN_ERROR; \
            } \
        } while (false)

    #define LAUNCH_RANK_PAIR(pair_bits, pairs_per_word) \
        do { \
            if (config.use_shared_tables) { \
                LAUNCH_RANK_ROWS(pair_bits, pairs_per_word, true); \
            } else { \
                LAUNCH_RANK_ROWS(pair_bits, pairs_per_word, false); \
            } \
        } while (false)

    const size_t shared_memory_size = config.shared_memory_size;
    if (config.launch_blocks == 0) return RETURN_SUCCESS;
    switch (spmat.pair_bits) {
        case 0:
            LAUNCH_RANK_PAIR(0, 1);
            break;
        case 1:
            LAUNCH_RANK_PAIR(1, 32);
            break;
        case 2:
            LAUNCH_RANK_PAIR(2, 16);
            break;
        case 4:
            LAUNCH_RANK_PAIR(4, 8);
            break;
        case 8:
            LAUNCH_RANK_PAIR(8, 4);
            break;
        case 16:
            LAUNCH_RANK_PAIR(16, 2);
            break;
        case 32:
            LAUNCH_RANK_PAIR(32, 1);
            break;
        default:
            return RETURN_ERROR;
    }

    #undef LAUNCH_RANK_PAIR
    #undef LAUNCH_RANK_ROWS
    #undef LAUNCH_RANK_KERNEL
    #undef LAUNCH_RANK_KERNEL_BLOCK

    return 0;
}
