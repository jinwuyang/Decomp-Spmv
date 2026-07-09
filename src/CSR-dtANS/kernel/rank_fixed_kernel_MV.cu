#include <cuda.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
#include <cub/cub.cuh>

#include "CSR-dtANS/kernel/block_thread_config.hpp"
#include "CSR-dtANS/kernel/rank_fixed_kernel_MV.h"
#include "CSR-dtANS/kernel/read_only_cache.cuh"
#include "CSR-dtANS/kernel/spmv_fma.hpp"
#include "check.hpp"
#include "return_codes.h"

__host__ __device__ inline size_t rank_fixed_align_up(const size_t value, const size_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

__host__ __device__ inline size_t rank_fixed_value_table_shared_offset(const word_t delta_table_size) {
    return rank_fixed_align_up(delta_table_size * sizeof(index_t), alignof(value_t));
}

__host__ __device__ inline size_t rank_fixed_shared_memory_size_bytes(
    const word_t delta_table_size,
    const word_t value_table_size
) {
    return rank_fixed_value_table_shared_offset(delta_table_size) + value_table_size * sizeof(value_t);
}

__device__ inline word_t rank_fixed_mask_from_bits(const word_t bits) {
    return bits == 8 * sizeof(word_t) ? WORD_T_MAX : ((1U << bits) - 1);
}

template<word_t BITS>
__device__ inline word_t rank_fixed_static_mask_from_bits() {
    if constexpr (BITS == 8 * sizeof(word_t)) {
        return WORD_T_MAX;
    } else {
        return (1U << BITS) - 1;
    }
}

template<word_t PAIR_BITS, bool USE_READ_ONLY_TABLES>
__device__ inline void rank_fixed_process_pair_warp_interleaved(
    const index_t* const __restrict__ delta_decode_table,
    const value_t* const __restrict__ value_decode_table,
    const word_t packed_word,
    const word_t pair_id,
    const word_t value_bits,
    const value_t* const __restrict__ vec,
    const word_t*& escape_pos,
    const bool active,
    index_t& col,
    value_t& result
) {
    const bool packed_word_zero = active && packed_word == 0;
    word_t pair = 0;
    if (active && !packed_word_zero) {
        if constexpr (PAIR_BITS == 8 * sizeof(word_t)) {
            pair = packed_word;
        } else {
            pair = (packed_word >> (pair_id * PAIR_BITS)) & rank_fixed_static_mask_from_bits<PAIR_BITS>();
        }
    }

    const bool delta_has_rank_bits = value_bits < PAIR_BITS;
    const bool value_has_rank_bits = value_bits > 0;
    const word_t value_mask = value_has_rank_bits ? rank_fixed_mask_from_bits(value_bits) : 0;
    const word_t delta_code = active && delta_has_rank_bits ? pair >> value_bits : 0;
    const word_t value_code = active && value_has_rank_bits ? (value_bits == 8 * sizeof(word_t) ? pair : (pair & value_mask)) : 0;

    thread_mask_t active_load_mask = 0;
    if (!delta_has_rank_bits || !value_has_rank_bits) {
        active_load_mask = __ballot_sync(ALL_THREADS_MASK, active);
    }

    if (!delta_has_rank_bits) {
        if (active) col += csr_dtans_ro_load(escape_pos + __popc(active_load_mask & cub::LaneMaskLt()));
        escape_pos += __popc(active_load_mask);
    } else {
        const bool delta_escaped = active && (packed_word_zero || delta_code == 0);
        const index_t delta = active && !packed_word_zero && delta_code != 0
            ? csr_dtans_maybe_ro_load<USE_READ_ONLY_TABLES>(delta_decode_table + delta_code)
            : 0;
        const thread_mask_t delta_load_mask = __ballot_sync(ALL_THREADS_MASK, delta_escaped);
        if (active) {
            if (delta_escaped) {
                col += csr_dtans_ro_load(escape_pos + __popc(delta_load_mask & cub::LaneMaskLt()));
            } else {
                col += delta;
            }
        }
        escape_pos += __popc(delta_load_mask);
    }

    value_word_t value {
        .value = active && !packed_word_zero && value_has_rank_bits && value_code != 0
            ? csr_dtans_maybe_ro_load<USE_READ_ONLY_TABLES>(value_decode_table + value_code)
            : value_t()
    };
    if (!value_has_rank_bits) {
        const word_t value_load_count = __popc(active_load_mask);
        const word_t value_load_pos = __popc(active_load_mask & cub::LaneMaskLt());
        for (int i = 0; i < VALUE_SIZE_WORDS; i++) {
            if (active) {
                value.word[i] = csr_dtans_ro_load(escape_pos + value_load_pos);
            }
            escape_pos += value_load_count;
        }
    } else {
        const bool value_escaped = active && (packed_word_zero || value_code == 0);
        const thread_mask_t value_load_mask = __ballot_sync(ALL_THREADS_MASK, value_escaped);
        const word_t value_load_count = __popc(value_load_mask);
        const word_t value_load_pos = __popc(value_load_mask & cub::LaneMaskLt());
        for (int i = 0; i < VALUE_SIZE_WORDS; i++) {
            if (value_escaped) {
                value.word[i] = csr_dtans_ro_load(escape_pos + value_load_pos);
            }
            escape_pos += value_load_count;
        }
    }

    if (active) result = spmv_fma(value.value, csr_dtans_ro_load(vec + col), result);
}

__device__ inline void rank_fixed_store_row_result(
    value_t* const __restrict__ res,
    const index_t* const __restrict__ csr_row_ptr,
    const index_t row,
    const size_t chunk_begin,
    const size_t chunk_end,
    const value_t row_sum
) {
    const size_t row_begin = csr_dtans_ro_load(csr_row_ptr + row);
    const size_t row_end = csr_dtans_ro_load(csr_row_ptr + row + 1);
    if (chunk_begin <= row_begin && row_end <= chunk_end) {
        res[row] = row_sum;
    } else {
        atomicAdd(&res[row], row_sum);
    }
}

__device__ inline void rank_fixed_store_row_result_final_warp(
    value_t* const __restrict__ res,
    const index_t* const __restrict__ csr_row_ptr,
    const bool row_has_values,
    const index_t row,
    const size_t chunk_begin,
    const size_t chunk_end,
    const value_t row_sum
) {
    size_t row_begin = 0;
    size_t row_end = 0;
    bool direct_write = false;
    if (row_has_values) {
        row_begin = csr_dtans_ro_load(csr_row_ptr + row);
        row_end = csr_dtans_ro_load(csr_row_ptr + row + 1);
        direct_write = chunk_begin <= row_begin && row_end <= chunk_end;
        if (direct_write) {
            res[row] = row_sum;
        }
    }

    const bool atomic_candidate = row_has_values && !direct_write;
    const thread_mask_t atomic_mask = __ballot_sync(ALL_THREADS_MASK, atomic_candidate);
    if (atomic_candidate) {
        const thread_mask_t same_row_mask = __match_any_sync(atomic_mask, row);
        value_t group_sum = 0;
        for (int source_lane = 0; source_lane < WARP_SIZE; source_lane++) {
            if (same_row_mask & (1u << source_lane)) {
                group_sum += __shfl_sync(same_row_mask, row_sum, source_lane);
            }
        }
        const int leader = __ffs(same_row_mask) - 1;
        const int lane = threadIdx.x & (WARP_SIZE - 1);
        if (lane == leader) {
            atomicAdd(&res[row], group_sum);
        }
    }
}

template<word_t PAIR_BITS, word_t PAIRS_PER_WORD, word_t CHUNK_WORDS, bool USE_SHARED_TABLES, word_t BLOCK_THREADS>
__launch_bounds__(BLOCK_THREADS, BLOCKS_PER_SM)
__global__ void rank_fixed_spmat_vec_mul_kernel(
    const index_t* const __restrict__ delta_decode_table,
    const value_t* const __restrict__ value_decode_table,
    const word_t delta_table_size,
    const word_t value_table_size,
    const word_t* const * const __restrict__ stream,
    const index_t* const __restrict__ csr_row_ptr,
    const index_t* const __restrict__ warp_start_rows,
    const index_t nrows,
    const size_t nnz,
    const size_t chunk_count,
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
        value_t* s_value_decode_table = reinterpret_cast<value_t*>(shared_memory + rank_fixed_value_table_shared_offset(delta_table_size));
        cooperative_groups::memcpy_async(block, s_delta_decode_table, delta_decode_table, delta_table_size * sizeof(index_t));
        cooperative_groups::memcpy_async(block, s_value_decode_table, value_decode_table, value_table_size * sizeof(value_t));
        cooperative_groups::wait(block);
        active_delta_decode_table = s_delta_decode_table;
        active_value_decode_table = s_value_decode_table;
    }

    const size_t global_thread = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t chunk = global_thread;
    const size_t warp = global_thread / WARP_SIZE;
    const word_t lane = threadIdx.x & (WARP_SIZE - 1);
    const size_t warp_count = (chunk_count + WARP_SIZE - 1) / WARP_SIZE;
    const bool valid_warp = warp < warp_count;
    const bool valid_chunk = chunk < chunk_count;

    constexpr size_t pairs_per_chunk = (size_t)CHUNK_WORDS * PAIRS_PER_WORD;
    const size_t pair_begin = chunk * pairs_per_chunk;
    const size_t pair_end_unclamped = pair_begin + pairs_per_chunk;
    const size_t pair_end = valid_chunk ? (pair_end_unclamped < nnz ? pair_end_unclamped : nnz) : 0;

    const word_t* const warp_stream = valid_warp ? stream[warp] : stream[0];
    index_t row = valid_warp ? csr_dtans_ro_load(warp_start_rows + warp) : 0;
    while (valid_chunk && row + 1 < nrows && (size_t)csr_dtans_ro_load(csr_row_ptr + row + 1) <= pair_begin) {
        row++;
    }
    size_t row_end = valid_chunk ? csr_dtans_ro_load(csr_row_ptr + row + 1) : 0;
    // Same-row chunks skip row-boundary work; all lanes still decode in lockstep for warp-interleaved escapes.
    const bool same_row_fast_path = valid_chunk && pair_end <= row_end;
    index_t col = WORD_T_MAX;
    const word_t* escape_pos = valid_warp ? warp_stream + (size_t)CHUNK_WORDS * WARP_SIZE : warp_stream;
    value_t row_sum = 0;
    bool row_has_values = false;

    size_t nnz_index = pair_begin;
    #pragma unroll
    for (word_t chunk_word = 0; chunk_word < CHUNK_WORDS; chunk_word++) {
        const word_t packed_word = valid_warp ? csr_dtans_ro_load(warp_stream + (size_t)chunk_word * WARP_SIZE + lane) : 0;
        #pragma unroll
        for (word_t pair_id = 0; pair_id < PAIRS_PER_WORD; pair_id++) {
            const bool active = valid_chunk && nnz_index < pair_end;
            while (!same_row_fast_path && active && row + 1 < nrows && row_end <= nnz_index) {
                if (row_has_values) {
                    rank_fixed_store_row_result(res, csr_row_ptr, row, pair_begin, pair_end, row_sum);
                    row_sum = 0;
                    row_has_values = false;
                }
                row++;
                row_end = csr_dtans_ro_load(csr_row_ptr + row + 1);
                col = WORD_T_MAX;
            }

            rank_fixed_process_pair_warp_interleaved<PAIR_BITS, !USE_SHARED_TABLES>(
                active_delta_decode_table,
                active_value_decode_table,
                packed_word,
                pair_id,
                value_bits,
                vec,
                escape_pos,
                active,
                col,
                row_sum
            );
            if (active) row_has_values = true;
            nnz_index++;
        }
    }

    rank_fixed_store_row_result_final_warp(res, csr_row_ptr, row_has_values, row, pair_begin, pair_end, row_sum);
}

template<word_t ELEMENTS_PER_THREAD, word_t BLOCK_THREADS>
__launch_bounds__(BLOCK_THREADS, BLOCKS_PER_SM)
__global__ void rank_fixed0_spmat_vec_mul_kernel(
    const word_t* const * const __restrict__ stream,
    const index_t* const __restrict__ csr_row_ptr,
    const index_t* const __restrict__ warp_start_rows,
    const index_t nrows,
    const size_t nnz,
    const size_t chunk_count,
    const value_t* const __restrict__ vec,
    value_t* const __restrict__ res
) {
    const size_t global_thread = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t chunk = global_thread;
    const size_t warp = global_thread / WARP_SIZE;
    const word_t lane = threadIdx.x & (WARP_SIZE - 1);
    const size_t warp_count = (chunk_count + WARP_SIZE - 1) / WARP_SIZE;
    const bool valid_warp = warp < warp_count;
    const bool valid_chunk = chunk < chunk_count;

    const size_t pair_begin = chunk * (size_t)ELEMENTS_PER_THREAD;
    const size_t pair_end_unclamped = pair_begin + (size_t)ELEMENTS_PER_THREAD;
    const size_t pair_end = valid_chunk ? (pair_end_unclamped < nnz ? pair_end_unclamped : nnz) : 0;

    const word_t* const warp_stream = valid_warp ? stream[warp] : stream[0];
    const word_t* escape_pos = warp_stream;

    index_t row = valid_warp ? csr_dtans_ro_load(warp_start_rows + warp) : 0;
    while (valid_chunk && row + 1 < nrows && (size_t)csr_dtans_ro_load(csr_row_ptr + row + 1) <= pair_begin) {
        row++;
    }
    size_t row_end = valid_chunk ? csr_dtans_ro_load(csr_row_ptr + row + 1) : 0;
    const bool same_row_fast_path = valid_chunk && pair_end <= row_end;

    index_t col = WORD_T_MAX;
    value_t row_sum = 0;
    bool row_has_values = false;

    size_t nnz_index = pair_begin;
    #pragma unroll
    for (word_t pair_id = 0; pair_id < ELEMENTS_PER_THREAD; pair_id++) {
        const bool active = valid_chunk && nnz_index < pair_end;
        while (!same_row_fast_path && active && row + 1 < nrows && row_end <= nnz_index) {
            if (row_has_values) {
                rank_fixed_store_row_result(res, csr_row_ptr, row, pair_begin, pair_end, row_sum);
                row_sum = 0;
                row_has_values = false;
            }
            row++;
            row_end = csr_dtans_ro_load(csr_row_ptr + row + 1);
            col = WORD_T_MAX;
        }

        const thread_mask_t active_load_mask = __ballot_sync(ALL_THREADS_MASK, active);
        const word_t load_count = __popc(active_load_mask);
        const word_t load_pos = __popc(active_load_mask & cub::LaneMaskLt());
        if (active) col += csr_dtans_ro_load(escape_pos + load_pos);
        escape_pos += load_count;

        value_word_t value { .value = value_t() };
        for (int value_word = 0; value_word < VALUE_SIZE_WORDS; value_word++) {
            if (active) value.word[value_word] = csr_dtans_ro_load(escape_pos + load_pos);
            escape_pos += load_count;
        }

        if (active) {
            row_sum = spmv_fma(value.value, csr_dtans_ro_load(vec + col), row_sum);
            row_has_values = true;
        }
        nnz_index++;
    }

    rank_fixed_store_row_result_final_warp(res, csr_row_ptr, row_has_values, row, pair_begin, pair_end, row_sum);
}

int rank_fixed_spmat_vec_mul_kernel_prepare(
    const rank_fixed_spmat_t& spmat,
    rank_fixed_kernel_launch_config_t& config,
    word_t block_threads
) {
    block_threads = csr_dtans_default_block_threads(
        block_threads,
        "CSR_DTANS_RANK_FIXED_BLOCK_THREADS",
        RANK_FIXED_BLOCK_THREADS
    );
    if (!csr_dtans_block_threads_is_valid(block_threads) || block_threads == 0) return RETURN_ERROR;
    config.block_threads = block_threads;
    config.launch_blocks = spmat.chunk_count == 0
        ? 0
        : csr_dtans_blocks_for_items(spmat.chunk_count, block_threads);

    if (spmat.pair_bits == 0) {
        config.shared_memory_size = 0;
        config.use_shared_tables = false;
        return RETURN_SUCCESS;
    }

    size_t shared_memory_size = rank_fixed_shared_memory_size_bytes(spmat.delta_table_size, spmat.value_table_size);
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

    if (!use_shared_tables) return RETURN_SUCCESS;

    #define CONFIGURE_RANK_FIXED_KERNEL_BLOCK(pair_bits, pairs_per_word, chunk_words, block_threads) \
        do { \
            CHECK_CUDA(cudaFuncSetAttribute(rank_fixed_spmat_vec_mul_kernel<pair_bits, pairs_per_word, chunk_words, true, block_threads>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared_memory_size)); \
        } while (false)

    #define CONFIGURE_RANK_FIXED_KERNEL(pair_bits, pairs_per_word, chunk_words) \
        do { \
            CSR_DTANS_DISPATCH_BLOCK_THREADS(config.block_threads, CONFIGURE_RANK_FIXED_KERNEL_BLOCK, pair_bits, pairs_per_word, chunk_words); \
        } while (false)

    #define CONFIGURE_RANK_FIXED_W(pair_bits, pairs_per_word) \
        do { \
            switch (spmat.chunk_words) { \
                case 1: CONFIGURE_RANK_FIXED_KERNEL(pair_bits, pairs_per_word, 1); break; \
                case 2: CONFIGURE_RANK_FIXED_KERNEL(pair_bits, pairs_per_word, 2); break; \
                case 3: CONFIGURE_RANK_FIXED_KERNEL(pair_bits, pairs_per_word, 3); break; \
                case 4: CONFIGURE_RANK_FIXED_KERNEL(pair_bits, pairs_per_word, 4); break; \
                case 5: CONFIGURE_RANK_FIXED_KERNEL(pair_bits, pairs_per_word, 5); break; \
                case 6: CONFIGURE_RANK_FIXED_KERNEL(pair_bits, pairs_per_word, 6); break; \
                case 7: CONFIGURE_RANK_FIXED_KERNEL(pair_bits, pairs_per_word, 7); break; \
                case 8: CONFIGURE_RANK_FIXED_KERNEL(pair_bits, pairs_per_word, 8); break; \
                default: return RETURN_ERROR; \
            } \
        } while (false)

    switch (spmat.pair_bits) {
        case 1:
            CONFIGURE_RANK_FIXED_W(1, 32);
            break;
        case 2:
            CONFIGURE_RANK_FIXED_W(2, 16);
            break;
        case 4:
            CONFIGURE_RANK_FIXED_W(4, 8);
            break;
        case 8:
            CONFIGURE_RANK_FIXED_W(8, 4);
            break;
        case 16:
            CONFIGURE_RANK_FIXED_W(16, 2);
            break;
        case 32:
            CONFIGURE_RANK_FIXED_W(32, 1);
            break;
        default:
            return RETURN_ERROR;
    }

    #undef CONFIGURE_RANK_FIXED_W
    #undef CONFIGURE_RANK_FIXED_KERNEL
    #undef CONFIGURE_RANK_FIXED_KERNEL_BLOCK

    return RETURN_SUCCESS;
}

int rank_fixed_spmat_vec_mul_kernel_call(
    const rank_fixed_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res
) {
    rank_fixed_kernel_launch_config_t config;
    CHECK_CALL(rank_fixed_spmat_vec_mul_kernel_prepare(spmat, config));
    return rank_fixed_spmat_vec_mul_kernel_call(spmat, d_vec, d_res, config);
}

int rank_fixed_spmat_vec_mul_kernel_call(
    const rank_fixed_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    const rank_fixed_kernel_launch_config_t& config
) {
    if (spmat.chunk_count == 0) return RETURN_SUCCESS;
    if (config.launch_blocks == 0) return RETURN_SUCCESS;

    #define LAUNCH_RANK_FIXED_KERNEL_BLOCK(pair_bits, pairs_per_word, chunk_words, use_shared_tables, block_threads) \
        do { \
            rank_fixed_spmat_vec_mul_kernel<pair_bits, pairs_per_word, chunk_words, use_shared_tables, block_threads><<<config.launch_blocks, block_threads, config.shared_memory_size>>>( \
                spmat.d_delta_decode_table, \
                spmat.d_value_decode_table, \
                spmat.delta_table_size, \
                spmat.value_table_size, \
                spmat.d_streams, \
                spmat.d_csr_row_ptr, \
                spmat.d_warp_start_rows, \
                spmat.nrows, \
                spmat.nnz, \
                spmat.chunk_count, \
                spmat.value_bits, \
                d_vec, \
                d_res \
            ); \
        } while (false)

    #define LAUNCH_RANK_FIXED_KERNEL(pair_bits, pairs_per_word, chunk_words, use_shared_tables) \
        do { \
            CSR_DTANS_DISPATCH_BLOCK_THREADS(config.block_threads, LAUNCH_RANK_FIXED_KERNEL_BLOCK, pair_bits, pairs_per_word, chunk_words, use_shared_tables); \
        } while (false)

    #define LAUNCH_RANK_FIXED_W(pair_bits, pairs_per_word, use_shared_tables) \
        do { \
            switch (spmat.chunk_words) { \
                case 1: LAUNCH_RANK_FIXED_KERNEL(pair_bits, pairs_per_word, 1, use_shared_tables); break; \
                case 2: LAUNCH_RANK_FIXED_KERNEL(pair_bits, pairs_per_word, 2, use_shared_tables); break; \
                case 3: LAUNCH_RANK_FIXED_KERNEL(pair_bits, pairs_per_word, 3, use_shared_tables); break; \
                case 4: LAUNCH_RANK_FIXED_KERNEL(pair_bits, pairs_per_word, 4, use_shared_tables); break; \
                case 5: LAUNCH_RANK_FIXED_KERNEL(pair_bits, pairs_per_word, 5, use_shared_tables); break; \
                case 6: LAUNCH_RANK_FIXED_KERNEL(pair_bits, pairs_per_word, 6, use_shared_tables); break; \
                case 7: LAUNCH_RANK_FIXED_KERNEL(pair_bits, pairs_per_word, 7, use_shared_tables); break; \
                case 8: LAUNCH_RANK_FIXED_KERNEL(pair_bits, pairs_per_word, 8, use_shared_tables); break; \
                default: return RETURN_ERROR; \
            } \
        } while (false)

    #define LAUNCH_RANK_FIXED_PAIR(pair_bits, pairs_per_word) \
        do { \
            if (config.use_shared_tables) { \
                LAUNCH_RANK_FIXED_W(pair_bits, pairs_per_word, true); \
            } else { \
                LAUNCH_RANK_FIXED_W(pair_bits, pairs_per_word, false); \
            } \
        } while (false)

    #define LAUNCH_RANK_FIXED0_BLOCK(elements_per_thread, block_threads) \
        do { \
            rank_fixed0_spmat_vec_mul_kernel<elements_per_thread, block_threads><<<config.launch_blocks, block_threads>>>( \
                spmat.d_streams, \
                spmat.d_csr_row_ptr, \
                spmat.d_warp_start_rows, \
                spmat.nrows, \
                spmat.nnz, \
                spmat.chunk_count, \
                d_vec, \
                d_res \
            ); \
        } while (false)

    #define LAUNCH_RANK_FIXED0(elements_per_thread) \
        do { \
            CSR_DTANS_DISPATCH_BLOCK_THREADS(config.block_threads, LAUNCH_RANK_FIXED0_BLOCK, elements_per_thread); \
        } while (false)

    switch (spmat.pair_bits) {
        case 0:
            switch (spmat.chunk_words) {
                case 1: LAUNCH_RANK_FIXED0(1); break;
                case 2: LAUNCH_RANK_FIXED0(2); break;
                case 4: LAUNCH_RANK_FIXED0(4); break;
                case 8: LAUNCH_RANK_FIXED0(8); break;
                case 16: LAUNCH_RANK_FIXED0(16); break;
                case 32: LAUNCH_RANK_FIXED0(32); break;
                case 64: LAUNCH_RANK_FIXED0(64); break;
                case 128: LAUNCH_RANK_FIXED0(128); break;
                default: return RETURN_ERROR;
            }
            break;
        case 1:
            LAUNCH_RANK_FIXED_PAIR(1, 32);
            break;
        case 2:
            LAUNCH_RANK_FIXED_PAIR(2, 16);
            break;
        case 4:
            LAUNCH_RANK_FIXED_PAIR(4, 8);
            break;
        case 8:
            LAUNCH_RANK_FIXED_PAIR(8, 4);
            break;
        case 16:
            LAUNCH_RANK_FIXED_PAIR(16, 2);
            break;
        case 32:
            LAUNCH_RANK_FIXED_PAIR(32, 1);
            break;
        default:
            return RETURN_ERROR;
    }

    #undef LAUNCH_RANK_FIXED0
    #undef LAUNCH_RANK_FIXED0_BLOCK
    #undef LAUNCH_RANK_FIXED_PAIR
    #undef LAUNCH_RANK_FIXED_W
    #undef LAUNCH_RANK_FIXED_KERNEL
    #undef LAUNCH_RANK_FIXED_KERNEL_BLOCK

    return RETURN_SUCCESS;
}
