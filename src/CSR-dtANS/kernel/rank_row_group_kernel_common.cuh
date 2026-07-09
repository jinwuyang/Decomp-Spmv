#ifndef RANK_ROW_GROUP_KERNEL_COMMON_CUH
#define RANK_ROW_GROUP_KERNEL_COMMON_CUH

#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
#include <cub/cub.cuh>

#include "CSR-dtANS/kernel/spmv_fma.hpp"
#include "CUDA/platform.h"

__host__ __device__ inline size_t rank_row_group_align_up(const size_t value, const size_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

__host__ __device__ inline size_t rank_row_group_value_table_shared_offset(const word_t delta_table_size) {
    return rank_row_group_align_up(delta_table_size * sizeof(index_t), alignof(value_t));
}

__host__ __device__ inline size_t rank_row_group_shared_memory_size_bytes(
    const word_t delta_table_size,
    const word_t value_table_size
) {
    return rank_row_group_value_table_shared_offset(delta_table_size) + value_table_size * sizeof(value_t);
}

template<word_t BITS>
__device__ inline word_t rank_row_group_static_mask_from_bits() {
    if constexpr (BITS == 8 * sizeof(word_t)) {
        return WORD_T_MAX;
    } else {
        return (1U << BITS) - 1;
    }
}

__device__ inline word_t rank_row_group_mask_from_bits(const word_t bits) {
    return bits == 8 * sizeof(word_t) ? WORD_T_MAX : ((1U << bits) - 1);
}

__device__ inline index_t rank_row_group_warp_inclusive_sum(index_t value) {
    for (word_t offset = 1; offset < WARP_SIZE; offset <<= 1) {
        const index_t other = __shfl_up_sync(ALL_THREADS_MASK, value, offset);
        if ((threadIdx.x & (WARP_SIZE - 1)) >= offset) value += other;
    }
    return value;
}

__device__ inline value_t rank_row_group_warp_sum(value_t value) {
    for (word_t offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(ALL_THREADS_MASK, value, offset);
    }
    return __shfl_sync(ALL_THREADS_MASK, value, 0);
}

template<word_t PAIR_BITS>
__device__ inline void rank_row_group_decode_pair(
    const index_t* const __restrict__ delta_decode_table,
    const value_t* const __restrict__ value_decode_table,
    const word_t packed_word,
    const word_t pair_id,
    const word_t value_bits,
    const bool active,
    const word_t*& escape_pos,
    index_t& delta,
    value_t& value
) {
    const bool packed_word_zero = active && packed_word == 0;
    word_t pair = 0;
    if (active && !packed_word_zero) {
        if constexpr (PAIR_BITS == 8 * sizeof(word_t)) {
            pair = packed_word;
        } else if constexpr (PAIR_BITS != 0) {
            pair = (packed_word >> (pair_id * PAIR_BITS)) & rank_row_group_static_mask_from_bits<PAIR_BITS>();
        }
    }

    const bool delta_has_rank_bits = value_bits < PAIR_BITS;
    const bool value_has_rank_bits = value_bits > 0;
    const word_t value_mask = value_has_rank_bits ? rank_row_group_mask_from_bits(value_bits) : 0;
    const word_t delta_code = active && delta_has_rank_bits ? pair >> value_bits : 0;
    const word_t value_code = active && value_has_rank_bits
        ? (value_bits == 8 * sizeof(word_t) ? pair : (pair & value_mask))
        : 0;

    if (!delta_has_rank_bits) {
        const thread_mask_t active_mask = __ballot_sync(ALL_THREADS_MASK, active);
        if (active) delta = escape_pos[__popc(active_mask & cub::LaneMaskLt())];
        escape_pos += __popc(active_mask);
    } else {
        const bool delta_escaped = active && (packed_word_zero || delta_code == 0);
        const thread_mask_t delta_mask = __ballot_sync(ALL_THREADS_MASK, delta_escaped);
        if (active) {
            delta = delta_escaped
                ? escape_pos[__popc(delta_mask & cub::LaneMaskLt())]
                : delta_decode_table[delta_code];
        }
        escape_pos += __popc(delta_mask);
    }

    value_word_t value_word { .value = active && !packed_word_zero && value_has_rank_bits && value_code != 0
        ? value_decode_table[value_code]
        : value_t()
    };
    if (!value_has_rank_bits) {
        const thread_mask_t active_mask = __ballot_sync(ALL_THREADS_MASK, active);
        const word_t load_count = __popc(active_mask);
        const word_t load_pos = __popc(active_mask & cub::LaneMaskLt());
        for (word_t i = 0; i < VALUE_SIZE_WORDS; i++) {
            if (active) value_word.word[i] = escape_pos[load_pos];
            escape_pos += load_count;
        }
    } else {
        const bool value_escaped = active && (packed_word_zero || value_code == 0);
        const thread_mask_t value_mask_threads = __ballot_sync(ALL_THREADS_MASK, value_escaped);
        const word_t load_count = __popc(value_mask_threads);
        const word_t load_pos = __popc(value_mask_threads & cub::LaneMaskLt());
        for (word_t i = 0; i < VALUE_SIZE_WORDS; i++) {
            if (value_escaped) value_word.word[i] = escape_pos[load_pos];
            escape_pos += load_count;
        }
    }
    value = value_word.value;
}

template<size_t GROUP_THREADS>
__device__ inline index_t rank_row_group_exclusive_prefix(
    const index_t value,
    const word_t local_thread,
    const word_t warp_in_group,
    index_t& group_total,
    index_t* const s_warp_totals,
    index_t* const s_warp_prefixes,
    index_t* const s_group_total
) {
    const word_t lane = local_thread & (WARP_SIZE - 1);
    const index_t warp_inclusive = rank_row_group_warp_inclusive_sum(value);
    const index_t warp_exclusive = warp_inclusive - value;
    const index_t warp_total = __shfl_sync(ALL_THREADS_MASK, warp_inclusive, WARP_SIZE - 1);

    if constexpr (GROUP_THREADS == WARP_SIZE) {
        group_total = warp_total;
        return warp_exclusive;
    } else {
        constexpr word_t GROUP_WARPS = GROUP_THREADS / WARP_SIZE;
        if (lane == WARP_SIZE - 1) s_warp_totals[warp_in_group] = warp_total;
        __syncthreads();

        if (warp_in_group == 0) {
            index_t warp_value = lane < GROUP_WARPS ? s_warp_totals[lane] : 0;
            const index_t inclusive = rank_row_group_warp_inclusive_sum(warp_value);
            if (lane < GROUP_WARPS) s_warp_prefixes[lane] = inclusive - warp_value;
            if (lane == GROUP_WARPS - 1) *s_group_total = inclusive;
        }
        __syncthreads();
        group_total = *s_group_total;
        return s_warp_prefixes[warp_in_group] + warp_exclusive;
    }
}

template<size_t GROUP_THREADS>
__device__ inline value_t rank_row_group_reduce_sum(
    const value_t value,
    const word_t local_thread,
    const word_t warp_in_group,
    value_t* const s_warp_sums
) {
    value_t warp_sum = rank_row_group_warp_sum(value);
    if constexpr (GROUP_THREADS == WARP_SIZE) {
        return warp_sum;
    } else {
        constexpr word_t GROUP_WARPS = GROUP_THREADS / WARP_SIZE;
        const word_t lane = local_thread & (WARP_SIZE - 1);
        if (lane == 0) s_warp_sums[warp_in_group] = warp_sum;
        __syncthreads();
        value_t block_value = (warp_in_group == 0 && lane < GROUP_WARPS) ? s_warp_sums[lane] : value_t();
        block_value = rank_row_group_warp_sum(block_value);
        return __shfl_sync(ALL_THREADS_MASK, block_value, 0);
    }
}

template<word_t PAIR_BITS, word_t PAIRS_PER_WORD, size_t GROUP_THREADS, bool USE_SHARED_TABLES>
__global__ void rank_row_group_spmat_vec_mul_kernel(
    const index_t* const __restrict__ delta_decode_table,
    const value_t* const __restrict__ value_decode_table,
    const word_t delta_table_size,
    const word_t value_table_size,
    const word_t* const * const __restrict__ stream,
    const index_t* const __restrict__ csr_row_ptr,
    const index_t nrows,
    const word_t value_bits,
    const value_t* const __restrict__ vec,
    value_t* const __restrict__ res
) {
    constexpr word_t GROUP_WARPS = GROUP_THREADS / WARP_SIZE;
    const word_t groups_per_block = GROUP_THREADS == WARP_SIZE ? blockDim.x / WARP_SIZE : 1;
    const word_t local_group = GROUP_THREADS == WARP_SIZE ? threadIdx.x / WARP_SIZE : 0;
    const word_t local_thread = GROUP_THREADS == WARP_SIZE ? threadIdx.x & (WARP_SIZE - 1) : threadIdx.x;
    const word_t warp_in_group = local_thread / WARP_SIZE;
    const word_t lane = local_thread & (WARP_SIZE - 1);
    const index_t row = (index_t)blockIdx.x * groups_per_block + local_group;

    const index_t* active_delta_decode_table = delta_decode_table;
    const value_t* active_value_decode_table = value_decode_table;
    extern __shared__ uint8_t shared_memory[];
    if constexpr (USE_SHARED_TABLES) {
        auto block = cooperative_groups::this_thread_block();
        index_t* s_delta_decode_table = reinterpret_cast<index_t*>(shared_memory);
        value_t* s_value_decode_table = reinterpret_cast<value_t*>(shared_memory + rank_row_group_value_table_shared_offset(delta_table_size));
        cooperative_groups::memcpy_async(block, s_delta_decode_table, delta_decode_table, delta_table_size * sizeof(index_t));
        cooperative_groups::memcpy_async(block, s_value_decode_table, value_decode_table, value_table_size * sizeof(value_t));
        cooperative_groups::wait(block);
        active_delta_decode_table = s_delta_decode_table;
        active_value_decode_table = s_value_decode_table;
    }

    if (row >= nrows) return;

    const size_t row_begin = csr_row_ptr[row];
    const size_t row_end = csr_row_ptr[row + 1];
    const size_t row_len = row_end - row_begin;
    const word_t* const row_stream = stream[row];
    __shared__ index_t s_prefix_warp_totals[GROUP_WARPS];
    __shared__ index_t s_prefix_warp_prefixes[GROUP_WARPS];
    __shared__ index_t s_prefix_group_total;
    __shared__ value_t s_reduce_warp_sums[GROUP_WARPS];
    const size_t base_words = PAIR_BITS == 0 ? 0 : (row_len + PAIRS_PER_WORD - 1) / PAIRS_PER_WORD;
    const size_t base_words_padded = PAIR_BITS == 0 ? 0 : rank_row_group_align_up(base_words, GROUP_THREADS);
    const word_t* const base_pos = GROUP_THREADS == WARP_SIZE
        ? row_stream
        : row_stream + 1 + GROUP_WARPS;
    const word_t* escape_pos = nullptr;
    if constexpr (GROUP_THREADS == WARP_SIZE) {
        escape_pos = row_stream + base_words_padded;
    } else {
        escape_pos = row_stream + row_stream[1 + warp_in_group];
    }

    value_t row_sum = 0;
    index_t col_base = WORD_T_MAX;

    if constexpr (PAIR_BITS == 0) {
        const size_t rounds = (row_len + GROUP_THREADS - 1) / GROUP_THREADS;
        for (size_t round = 0; round < rounds; round++) {
            const size_t element = round * GROUP_THREADS + local_thread;
            const bool active = element < row_len;
            index_t delta = 0;
            value_t value = 0;
            rank_row_group_decode_pair<PAIR_BITS>(
                active_delta_decode_table,
                active_value_decode_table,
                0,
                0,
                value_bits,
                active,
                escape_pos,
                delta,
                value
            );
            index_t round_total = 0;
            const index_t prefix = rank_row_group_exclusive_prefix<GROUP_THREADS>(
                active ? delta : 0,
                local_thread,
                warp_in_group,
                round_total,
                s_prefix_warp_totals,
                s_prefix_warp_prefixes,
                &s_prefix_group_total
            );
            if (active) {
                const index_t col = col_base + prefix + delta;
                row_sum = spmv_fma(value, vec[col], row_sum);
            }
            col_base += round_total;
        }
    } else {
        const size_t rounds = base_words_padded / GROUP_THREADS;
        for (size_t round = 0; round < rounds; round++) {
            const size_t word_idx = round * GROUP_THREADS + local_thread;
            const word_t packed_word = word_idx < base_words ? base_pos[round * GROUP_THREADS + local_thread] : 0;
            index_t deltas[PAIRS_PER_WORD];
            value_t values[PAIRS_PER_WORD];
            bool active_pairs[PAIRS_PER_WORD];
            index_t thread_total = 0;

            #pragma unroll
            for (word_t pair_id = 0; pair_id < PAIRS_PER_WORD; pair_id++) {
                const size_t element = word_idx * PAIRS_PER_WORD + pair_id;
                const bool active = word_idx < base_words && element < row_len;
                active_pairs[pair_id] = active;
                deltas[pair_id] = 0;
                values[pair_id] = value_t();
                rank_row_group_decode_pair<PAIR_BITS>(
                    active_delta_decode_table,
                    active_value_decode_table,
                    packed_word,
                    pair_id,
                    value_bits,
                    active,
                    escape_pos,
                    deltas[pair_id],
                    values[pair_id]
                );
                if (active) thread_total += deltas[pair_id];
            }

            index_t round_total = 0;
            const index_t thread_prefix = rank_row_group_exclusive_prefix<GROUP_THREADS>(
                thread_total,
                local_thread,
                warp_in_group,
                round_total,
                s_prefix_warp_totals,
                s_prefix_warp_prefixes,
                &s_prefix_group_total
            );
            index_t local_prefix = 0;
            #pragma unroll
            for (word_t pair_id = 0; pair_id < PAIRS_PER_WORD; pair_id++) {
                if (active_pairs[pair_id]) {
                    local_prefix += deltas[pair_id];
                    const index_t col = col_base + thread_prefix + local_prefix;
                    row_sum = spmv_fma(values[pair_id], vec[col], row_sum);
                }
            }
            col_base += round_total;
        }
    }

    const value_t reduced = rank_row_group_reduce_sum<GROUP_THREADS>(
        row_sum,
        local_thread,
        warp_in_group,
        s_reduce_warp_sums
    );
    if (local_thread == 0) res[row] = reduced;
}

#endif // RANK_ROW_GROUP_KERNEL_COMMON_CUH
