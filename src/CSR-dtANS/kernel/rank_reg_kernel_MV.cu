#include <cuda.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
#include <cub/cub.cuh>
#include <cstdlib>

#include "CSR-dtANS/kernel/block_thread_config.hpp"
#include "CSR-dtANS/kernel/rank_reg_kernel_MV.h"
#include "CSR-dtANS/kernel/read_only_cache.cuh"
#include "CSR-dtANS/kernel/spmv_fma.hpp"
#include "check.hpp"
#include "return_codes.h"

__host__ __device__ inline size_t rank_reg_align_up(const size_t value, const size_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

__host__ __device__ inline size_t rank_reg_value_table_shared_offset(const word_t delta_table_size) {
    return rank_reg_align_up(delta_table_size * sizeof(index_t), alignof(value_t));
}

__host__ __device__ inline size_t rank_reg_shared_memory_size_bytes(
    const word_t delta_table_size,
    const word_t value_table_size
) {
    return rank_reg_value_table_shared_offset(delta_table_size) + value_table_size * sizeof(value_t);
}

template<word_t BITS>
__device__ __forceinline__ word_t rank_reg_static_mask_from_bits() {
    if constexpr (BITS == 8 * sizeof(word_t)) {
        return WORD_T_MAX;
    } else {
        return (1U << BITS) - 1;
    }
}

struct rank_reg_escape_window_t {
    word_t a = 0;
    word_t b = 0;
    word_t a_base_offset = WORD_T_MAX;
    word_t b_base_offset = WORD_T_MAX;
    word_t a_count = 0;
    word_t a_offset = 0;
    word_t b_count = 0;
};

__device__ __forceinline__ word_t rank_reg_window_word_count(
    const word_t* const stream_base,
    const word_t base_offset,
    const word_t* const stream_end
) {
    const word_t* const base = stream_base + base_offset;
    if (base >= stream_end) return 0;
    const size_t remaining = (size_t)(stream_end - base);
    return (word_t)(remaining < (size_t)WARP_SIZE ? remaining : (size_t)WARP_SIZE);
}

__device__ __forceinline__ void rank_reg_load_window_a(
    rank_reg_escape_window_t& window,
    const word_t* const stream_base,
    const word_t base_offset,
    const word_t* const stream_end
) {
    const word_t lane = cub::LaneId();
    window.a_base_offset = base_offset;
    window.a_count = rank_reg_window_word_count(stream_base, base_offset, stream_end);
    window.a_offset = 0;
    window.a = lane < window.a_count ? csr_dtans_ro_load(stream_base + base_offset + lane) : 0;
    window.b_base_offset = WORD_T_MAX;
    window.b_count = 0;
}

__device__ __forceinline__ void rank_reg_load_window_b(
    rank_reg_escape_window_t& window,
    const word_t* const stream_base,
    const word_t base_offset,
    const word_t* const stream_end
) {
    const word_t lane = cub::LaneId();
    window.b_base_offset = base_offset;
    window.b_count = rank_reg_window_word_count(stream_base, base_offset, stream_end);
    window.b = lane < window.b_count ? csr_dtans_ro_load(stream_base + base_offset + lane) : 0;
}

__device__ __forceinline__ void rank_reg_promote_b_to_a(rank_reg_escape_window_t& window) {
    window.a_base_offset = window.b_base_offset;
    window.a = window.b;
    window.a_count = window.b_count;
    window.a_offset = 0;
    window.b_base_offset = WORD_T_MAX;
    window.b_count = 0;
}

__device__ __forceinline__ void rank_reg_ensure_escape_window(
    rank_reg_escape_window_t& window,
    const word_t* const stream_base,
    const word_t* const stream_pos,
    const word_t* const stream_end,
    const word_t count
) {
    if (count == 0) return;

    const word_t stream_offset = (word_t)(stream_pos - stream_base);
    if (
        window.a_count == 0
        || stream_offset < window.a_base_offset
        || stream_offset >= window.a_base_offset + window.a_count
    ) {
        rank_reg_load_window_a(window, stream_base, stream_offset, stream_end);
    }

    window.a_offset = stream_offset - window.a_base_offset;
    const word_t remaining_a = window.a_count - window.a_offset;
    if (count <= remaining_a) return;

    const word_t next_base_offset = window.a_base_offset + window.a_count;
    if (window.b_base_offset != next_base_offset) {
        rank_reg_load_window_b(window, stream_base, next_base_offset, stream_end);
    }
}

__device__ __forceinline__ void rank_reg_advance_escape_window(
    rank_reg_escape_window_t& window,
    const word_t count
) {
    if (count == 0) return;

    const word_t remaining_a = window.a_count - window.a_offset;
    if (count < remaining_a) {
        window.a_offset += count;
        return;
    }

    if (count == remaining_a) {
        window.a_offset = window.a_count;
        return;
    }

    const word_t consumed_b = count - remaining_a;
    rank_reg_promote_b_to_a(window);
    window.a_offset = consumed_b;
}

__device__ __forceinline__ word_t rank_reg_get_escape_word(
    const rank_reg_escape_window_t& window,
    const word_t pos
) {
    const word_t remaining_a = window.a_count - window.a_offset;
    const word_t a_lane = window.a_offset + pos < WARP_SIZE ? window.a_offset + pos : 0;
    const word_t b_lane = pos >= remaining_a && pos - remaining_a < WARP_SIZE ? pos - remaining_a : 0;
    const word_t a_word = __shfl_sync(ALL_THREADS_MASK, window.a, (int)a_lane);
    const word_t b_word = __shfl_sync(ALL_THREADS_MASK, window.b, (int)b_lane);
    return pos < remaining_a ? a_word : b_word;
}

__device__ __forceinline__ void rank_reg_load_delta(
    index_t& col,
    const index_t delta,
    const bool load,
    const bool active,
    const word_t*& stream_pos,
    const word_t* const stream_base,
    const word_t* const stream_end,
    rank_reg_escape_window_t& escape_window
) {
    const thread_mask_t threads_which_load = __ballot_sync(ALL_THREADS_MASK, load);
    const word_t load_count = __popc(threads_which_load);
    word_t escaped_delta = 0;
    if (load_count != 0) {
        rank_reg_ensure_escape_window(escape_window, stream_base, stream_pos, stream_end, load_count);
        const word_t load_pos = load ? __popc(threads_which_load & cub::LaneMaskLt()) : 0;
        escaped_delta = rank_reg_get_escape_word(escape_window, load_pos);
        rank_reg_advance_escape_window(escape_window, load_count);
    }
    if (load) {
        col += escaped_delta;
    } else if (active) {
        col += delta;
    }
    stream_pos += load_count;
}

__device__ __forceinline__ void rank_reg_load_delta_active(
    index_t& col,
    const bool active,
    const word_t*& stream_pos,
    const word_t* const stream_base,
    const word_t* const stream_end,
    const thread_mask_t active_mask,
    rank_reg_escape_window_t& escape_window
) {
    const word_t active_threads_count = __popc(active_mask);
    word_t escaped_delta = 0;
    if (active_threads_count != 0) {
        rank_reg_ensure_escape_window(escape_window, stream_base, stream_pos, stream_end, active_threads_count);
        const word_t active_pos = active ? __popc(active_mask & cub::LaneMaskLt()) : 0;
        escaped_delta = rank_reg_get_escape_word(escape_window, active_pos);
        rank_reg_advance_escape_window(escape_window, active_threads_count);
    }
    if (active) col += escaped_delta;
    stream_pos += active_threads_count;
}

__device__ __forceinline__ void rank_reg_load_value(
    value_word_t& value,
    const bool load,
    const word_t*& stream_pos,
    const word_t* const stream_base,
    const word_t* const stream_end,
    rank_reg_escape_window_t& escape_window
) {
    const thread_mask_t threads_which_load = __ballot_sync(ALL_THREADS_MASK, load);
    const word_t load_count = __popc(threads_which_load);
    const word_t pos = load ? __popc(threads_which_load & cub::LaneMaskLt()) : 0;
    for (int i = 0; i < VALUE_SIZE_WORDS; i++) {
        if (load_count != 0) {
            rank_reg_ensure_escape_window(escape_window, stream_base, stream_pos, stream_end, load_count);
            const word_t escaped_word = rank_reg_get_escape_word(escape_window, pos);
            if (load) value.word[i] = escaped_word;
            rank_reg_advance_escape_window(escape_window, load_count);
        }
        stream_pos += load_count;
    }
}

__device__ __forceinline__ void rank_reg_load_value_active(
    value_word_t& value,
    const bool active,
    const word_t*& stream_pos,
    const word_t* const stream_base,
    const word_t* const stream_end,
    const thread_mask_t active_mask,
    rank_reg_escape_window_t& escape_window
) {
    const word_t active_threads_count = __popc(active_mask);
    const word_t pos = active ? __popc(active_mask & cub::LaneMaskLt()) : 0;
    for (int i = 0; i < VALUE_SIZE_WORDS; i++) {
        if (active_threads_count != 0) {
            rank_reg_ensure_escape_window(escape_window, stream_base, stream_pos, stream_end, active_threads_count);
            const word_t escaped_word = rank_reg_get_escape_word(escape_window, pos);
            if (active) value.word[i] = escaped_word;
            rank_reg_advance_escape_window(escape_window, active_threads_count);
        }
        stream_pos += active_threads_count;
    }
}

template<word_t PAIR_BITS, word_t VALUE_BITS, bool USE_READ_ONLY_TABLES>
__device__ __forceinline__ void rank_reg_process_pair(
    const index_t* const __restrict__ delta_decode_table,
    const value_t* const __restrict__ value_decode_table,
    const word_t packed_word,
    const word_t pair_id,
    const value_t* const __restrict__ vec,
    const word_t*& stream_pos,
    const word_t* const stream_base,
    const word_t* const stream_end,
    rank_reg_escape_window_t& escape_window,
    index_t& col,
    value_t& result,
    word_t& work_count
) {
    const thread_mask_t active_mask = __ballot_sync(ALL_THREADS_MASK, work_count > 0);
    if (!active_mask) return;

    const bool active = work_count > 0;
    const bool packed_word_zero = active && packed_word == 0;
    word_t pair = 0;
    if (active && !packed_word_zero) {
        if constexpr (PAIR_BITS == 8 * sizeof(word_t)) {
            pair = packed_word;
        } else {
            pair = (packed_word >> (pair_id * PAIR_BITS)) & rank_reg_static_mask_from_bits<PAIR_BITS>();
        }
    }
    constexpr bool delta_has_rank_bits = VALUE_BITS < PAIR_BITS;
    constexpr bool value_has_rank_bits = VALUE_BITS > 0;
    const word_t delta_code = delta_has_rank_bits && active ? pair >> VALUE_BITS : 0;
    const word_t value_code = value_has_rank_bits && active
        ? (VALUE_BITS == 8 * sizeof(word_t) ? pair : (pair & rank_reg_static_mask_from_bits<VALUE_BITS>()))
        : 0;

    if constexpr (!delta_has_rank_bits) {
        rank_reg_load_delta_active(col, active, stream_pos, stream_base, stream_end, active_mask, escape_window);
    } else {
        const bool delta_escaped = active && (packed_word_zero || delta_code == 0);
        const index_t delta = active && !packed_word_zero && delta_code != 0
            ? csr_dtans_maybe_ro_load<USE_READ_ONLY_TABLES>(delta_decode_table + delta_code)
            : 0;
        rank_reg_load_delta(col, delta, delta_escaped, active, stream_pos, stream_base, stream_end, escape_window);
    }

    value_word_t value { .value = value_t() };
    if constexpr (value_has_rank_bits) {
        if (active && !packed_word_zero && value_code != 0) {
            value.value = csr_dtans_maybe_ro_load<USE_READ_ONLY_TABLES>(value_decode_table + value_code);
        }
    }
    if constexpr (!value_has_rank_bits) {
        rank_reg_load_value_active(value, active, stream_pos, stream_base, stream_end, active_mask, escape_window);
    } else {
        const bool value_escaped = active && (packed_word_zero || value_code == 0);
        rank_reg_load_value(value, value_escaped, stream_pos, stream_base, stream_end, escape_window);
    }

    if (active) {
        result = spmv_fma(value.value, csr_dtans_ro_load(vec + col), result);
        work_count--;
    }
}

template<word_t PAIR_BITS, word_t PAIRS_PER_WORD, word_t VALUE_BITS, bool USE_SHARED_TABLES>
__device__ void rank_reg_spmat_vec_mul_kernel_impl(
    const index_t* const __restrict__ delta_decode_table,
    const value_t* const __restrict__ value_decode_table,
    const word_t delta_table_size,
    const word_t value_table_size,
    const word_t* const * const __restrict__ stream,
    const index_t nrows,
    const value_t* const __restrict__ vec,
    value_t* const __restrict__ res
) {
    const size_t thread_id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t warp_id = thread_id / warpSize;
    const word_t lane = cub::LaneId();

    const index_t* active_delta_decode_table = delta_decode_table;
    const value_t* active_value_decode_table = value_decode_table;
    extern __shared__ uint8_t shared_memory[];
    if constexpr (USE_SHARED_TABLES) {
        auto block = cooperative_groups::this_thread_block();
        index_t* s_delta_decode_table = reinterpret_cast<index_t*>(shared_memory);
        value_t* s_value_decode_table = reinterpret_cast<value_t*>(shared_memory + rank_reg_value_table_shared_offset(delta_table_size));
        cooperative_groups::memcpy_async(block, s_delta_decode_table, delta_decode_table, delta_table_size * sizeof(index_t));
        cooperative_groups::memcpy_async(block, s_value_decode_table, value_decode_table, value_table_size * sizeof(value_t));
        cooperative_groups::wait(block);
        active_delta_decode_table = s_delta_decode_table;
        active_value_decode_table = s_value_decode_table;
    }

    const size_t valid_warps = ((size_t)nrows + warpSize - 1) / warpSize;
    if (warp_id >= valid_warps) return;

    const word_t* const stream_base = stream[warp_id];
    const word_t* stream_pos = stream_base;
    const word_t* const stream_end = stream[warp_id + 1];

    word_t work_count = csr_dtans_ro_load(stream_pos + lane);
    stream_pos += warpSize;

    index_t col = WORD_T_MAX;
    value_t result = 0;
    rank_reg_escape_window_t escape_window;

    while (__any_sync(ALL_THREADS_MASK, work_count > 0)) {
        word_t packed_word = 0;
        if constexpr (PAIR_BITS == 0) {
            rank_reg_process_pair<PAIR_BITS, VALUE_BITS, !USE_SHARED_TABLES>(
                active_delta_decode_table,
                active_value_decode_table,
                packed_word,
                0,
                vec,
                stream_pos,
                stream_base,
                stream_end,
                escape_window,
                col,
                result,
                work_count
            );
        } else {
            const thread_mask_t active_mask = __ballot_sync(ALL_THREADS_MASK, work_count > 0);
            if (work_count > 0) {
                packed_word = csr_dtans_ro_load(stream_pos + __popc(active_mask & cub::LaneMaskLt()));
            }
            stream_pos += __popc(active_mask);

            #pragma unroll
            for (word_t pair = 0; pair < PAIRS_PER_WORD; pair++) {
                rank_reg_process_pair<PAIR_BITS, VALUE_BITS, !USE_SHARED_TABLES>(
                    active_delta_decode_table,
                    active_value_decode_table,
                    packed_word,
                    pair,
                    vec,
                    stream_pos,
                    stream_base,
                    stream_end,
                    escape_window,
                    col,
                    result,
                    work_count
                );
            }
        }
    }

    if (thread_id < (size_t)nrows) {
        res[thread_id] = result;
    }
}

#define RANK_REG_KERNEL_ARGS \
    const index_t* const __restrict__ delta_decode_table, \
    const value_t* const __restrict__ value_decode_table, \
    const word_t delta_table_size, \
    const word_t value_table_size, \
    const word_t* const * const __restrict__ stream, \
    const index_t nrows, \
    const value_t* const __restrict__ vec, \
    value_t* const __restrict__ res

template<word_t PAIR_BITS, word_t PAIRS_PER_WORD, word_t VALUE_BITS, bool USE_SHARED_TABLES, word_t BLOCK_THREADS>
__launch_bounds__(BLOCK_THREADS, BLOCKS_PER_SM)
__global__ void rank_reg_spmat_vec_mul_kernel(RANK_REG_KERNEL_ARGS) {
    rank_reg_spmat_vec_mul_kernel_impl<PAIR_BITS, PAIRS_PER_WORD, VALUE_BITS, USE_SHARED_TABLES>(
        delta_decode_table,
        value_decode_table,
        delta_table_size,
        value_table_size,
        stream,
        nrows,
        vec,
        res
    );
}

__host__ static inline bool rank_reg_kernel_valid_block_threads(const word_t block_threads) {
    return block_threads >= WARP_SIZE
        && block_threads <= BLOCK_SIZE_THREADS
        && block_threads % WARP_SIZE == 0
        && (block_threads & (block_threads - 1)) == 0;
}

__host__ static inline word_t rank_reg_kernel_default_block_threads(const word_t requested_block_threads) {
    if (requested_block_threads != 0) return requested_block_threads;

    const char* const env_value = std::getenv("CSR_DTANS_RANK_REG_BLOCK_THREADS");
    if (!env_value || env_value[0] == '\0') return BLOCK_SIZE_THREADS;

    char* end = nullptr;
    const unsigned long parsed = std::strtoul(env_value, &end, 10);
    if (end == env_value) return BLOCK_SIZE_THREADS;
    return (word_t)parsed;
}

int rank_reg_spmat_vec_mul_kernel_prepare(
    const rank8_spmat_t& spmat,
    rank_reg_kernel_launch_config_t& config
) {
    if (spmat.rows_per_thread != 1) {
        return RETURN_ERROR;
    }
    config.block_threads = rank_reg_kernel_default_block_threads(config.block_threads);
    if (!rank_reg_kernel_valid_block_threads(config.block_threads)) {
        return RETURN_ERROR;
    }
    config.launch_blocks = (word_t)(((size_t)spmat.blocks * BLOCK_SIZE_WARPS + (config.block_threads / WARP_SIZE) - 1) / (config.block_threads / WARP_SIZE));
    if (spmat.pair_bits == 0) {
        config.shared_memory_size = 0;
        config.use_shared_tables = false;
        return 0;
    }

    size_t shared_memory_size = rank_reg_shared_memory_size_bytes(spmat.delta_table_size, spmat.value_table_size);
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

    #define CONFIGURE_RANK_REG_KERNEL_BLOCK(pair_bits, pairs_per_word, value_bits, block_threads) \
        do { \
            CHECK_CUDA(cudaFuncSetAttribute(rank_reg_spmat_vec_mul_kernel<pair_bits, pairs_per_word, value_bits, true, block_threads>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared_memory_size)); \
        } while (false)

    #define CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, value_bits) \
        do { \
            CSR_DTANS_DISPATCH_BLOCK_THREADS(config.block_threads, CONFIGURE_RANK_REG_KERNEL_BLOCK, pair_bits, pairs_per_word, value_bits); \
        } while (false)

    #define CONFIGURE_RANK_REG_VALUE_BITS_0(pair_bits, pairs_per_word) \
        switch (spmat.value_bits) { \
            case 0: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 0); break; \
            default: return RETURN_ERROR; \
        }

    #define CONFIGURE_RANK_REG_VALUE_BITS_1(pair_bits, pairs_per_word) \
        switch (spmat.value_bits) { \
            case 0: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 0); break; \
            case 1: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 1); break; \
            default: return RETURN_ERROR; \
        }

    #define CONFIGURE_RANK_REG_VALUE_BITS_2(pair_bits, pairs_per_word) \
        switch (spmat.value_bits) { \
            case 0: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 0); break; \
            case 1: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 1); break; \
            case 2: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 2); break; \
            default: return RETURN_ERROR; \
        }

    #define CONFIGURE_RANK_REG_VALUE_BITS_4(pair_bits, pairs_per_word) \
        switch (spmat.value_bits) { \
            case 0: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 0); break; \
            case 1: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 1); break; \
            case 2: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 2); break; \
            case 3: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 3); break; \
            case 4: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 4); break; \
            default: return RETURN_ERROR; \
        }

    #define CONFIGURE_RANK_REG_VALUE_BITS_8(pair_bits, pairs_per_word) \
        switch (spmat.value_bits) { \
            case 0: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 0); break; \
            case 1: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 1); break; \
            case 2: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 2); break; \
            case 3: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 3); break; \
            case 4: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 4); break; \
            case 5: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 5); break; \
            case 6: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 6); break; \
            case 7: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 7); break; \
            case 8: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 8); break; \
            default: return RETURN_ERROR; \
        }

    #define CONFIGURE_RANK_REG_VALUE_BITS_16(pair_bits, pairs_per_word) \
        switch (spmat.value_bits) { \
            case 0: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 0); break; \
            case 1: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 1); break; \
            case 2: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 2); break; \
            case 3: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 3); break; \
            case 4: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 4); break; \
            case 5: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 5); break; \
            case 6: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 6); break; \
            case 7: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 7); break; \
            case 8: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 8); break; \
            case 9: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 9); break; \
            case 10: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 10); break; \
            case 11: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 11); break; \
            case 12: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 12); break; \
            case 13: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 13); break; \
            case 14: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 14); break; \
            case 15: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 15); break; \
            case 16: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 16); break; \
            default: return RETURN_ERROR; \
        }

    #define CONFIGURE_RANK_REG_VALUE_BITS_32(pair_bits, pairs_per_word) \
        switch (spmat.value_bits) { \
            case 0: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 0); break; \
            case 1: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 1); break; \
            case 2: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 2); break; \
            case 3: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 3); break; \
            case 4: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 4); break; \
            case 5: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 5); break; \
            case 6: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 6); break; \
            case 7: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 7); break; \
            case 8: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 8); break; \
            case 9: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 9); break; \
            case 10: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 10); break; \
            case 11: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 11); break; \
            case 12: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 12); break; \
            case 13: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 13); break; \
            case 14: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 14); break; \
            case 15: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 15); break; \
            case 16: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 16); break; \
            case 17: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 17); break; \
            case 18: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 18); break; \
            case 19: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 19); break; \
            case 20: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 20); break; \
            case 21: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 21); break; \
            case 22: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 22); break; \
            case 23: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 23); break; \
            case 24: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 24); break; \
            case 25: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 25); break; \
            case 26: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 26); break; \
            case 27: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 27); break; \
            case 28: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 28); break; \
            case 29: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 29); break; \
            case 30: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 30); break; \
            case 31: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 31); break; \
            case 32: CONFIGURE_RANK_REG_KERNEL(pair_bits, pairs_per_word, 32); break; \
            default: return RETURN_ERROR; \
        }

    switch (spmat.pair_bits) {
        case 0:
            CONFIGURE_RANK_REG_VALUE_BITS_0(0, 1);
            break;
        case 1:
            CONFIGURE_RANK_REG_VALUE_BITS_1(1, 32);
            break;
        case 2:
            CONFIGURE_RANK_REG_VALUE_BITS_2(2, 16);
            break;
        case 4:
            CONFIGURE_RANK_REG_VALUE_BITS_4(4, 8);
            break;
        case 8:
            CONFIGURE_RANK_REG_VALUE_BITS_8(8, 4);
            break;
        case 16:
            CONFIGURE_RANK_REG_VALUE_BITS_16(16, 2);
            break;
        case 32:
            CONFIGURE_RANK_REG_VALUE_BITS_32(32, 1);
            break;
        default:
            return RETURN_ERROR;
    }

    #undef CONFIGURE_RANK_REG_KERNEL
    #undef CONFIGURE_RANK_REG_KERNEL_BLOCK
    #undef CONFIGURE_RANK_REG_VALUE_BITS_0
    #undef CONFIGURE_RANK_REG_VALUE_BITS_1
    #undef CONFIGURE_RANK_REG_VALUE_BITS_2
    #undef CONFIGURE_RANK_REG_VALUE_BITS_4
    #undef CONFIGURE_RANK_REG_VALUE_BITS_8
    #undef CONFIGURE_RANK_REG_VALUE_BITS_16
    #undef CONFIGURE_RANK_REG_VALUE_BITS_32

    return 0;
}

int rank_reg_spmat_vec_mul_kernel_call(
    const rank8_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res
) {
    rank_reg_kernel_launch_config_t config;
    CHECK_CALL(rank_reg_spmat_vec_mul_kernel_prepare(spmat, config));
    return rank_reg_spmat_vec_mul_kernel_call(spmat, d_vec, d_res, config);
}

int rank_reg_spmat_vec_mul_kernel_call(
    const rank8_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    const rank_reg_kernel_launch_config_t& config
) {
    if (spmat.rows_per_thread != 1) return RETURN_ERROR;

    #define LAUNCH_RANK_REG_KERNEL_BLOCK(pair_bits, pairs_per_word, value_bits, use_shared_tables, block_threads) \
        do { \
            rank_reg_spmat_vec_mul_kernel<pair_bits, pairs_per_word, value_bits, use_shared_tables, block_threads><<<config.launch_blocks, block_threads, shared_memory_size>>>( \
                spmat.d_delta_decode_table, \
                spmat.d_value_decode_table, \
                spmat.delta_table_size, \
                spmat.value_table_size, \
                spmat.d_streams, \
                spmat.nrows, \
                d_vec, \
                d_res \
            ); \
        } while (false)

    #define LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, value_bits, use_shared_tables) \
        do { \
            CSR_DTANS_DISPATCH_BLOCK_THREADS(config.block_threads, LAUNCH_RANK_REG_KERNEL_BLOCK, pair_bits, pairs_per_word, value_bits, use_shared_tables); \
        } while (false)

    #define LAUNCH_RANK_REG_VALUE_BITS_0(pair_bits, pairs_per_word, use_shared_tables) \
        switch (spmat.value_bits) { \
            case 0: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 0, use_shared_tables); break; \
            default: return RETURN_ERROR; \
        }

    #define LAUNCH_RANK_REG_VALUE_BITS_1(pair_bits, pairs_per_word, use_shared_tables) \
        switch (spmat.value_bits) { \
            case 0: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 0, use_shared_tables); break; \
            case 1: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 1, use_shared_tables); break; \
            default: return RETURN_ERROR; \
        }

    #define LAUNCH_RANK_REG_VALUE_BITS_2(pair_bits, pairs_per_word, use_shared_tables) \
        switch (spmat.value_bits) { \
            case 0: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 0, use_shared_tables); break; \
            case 1: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 1, use_shared_tables); break; \
            case 2: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 2, use_shared_tables); break; \
            default: return RETURN_ERROR; \
        }

    #define LAUNCH_RANK_REG_VALUE_BITS_4(pair_bits, pairs_per_word, use_shared_tables) \
        switch (spmat.value_bits) { \
            case 0: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 0, use_shared_tables); break; \
            case 1: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 1, use_shared_tables); break; \
            case 2: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 2, use_shared_tables); break; \
            case 3: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 3, use_shared_tables); break; \
            case 4: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 4, use_shared_tables); break; \
            default: return RETURN_ERROR; \
        }

    #define LAUNCH_RANK_REG_VALUE_BITS_8(pair_bits, pairs_per_word, use_shared_tables) \
        switch (spmat.value_bits) { \
            case 0: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 0, use_shared_tables); break; \
            case 1: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 1, use_shared_tables); break; \
            case 2: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 2, use_shared_tables); break; \
            case 3: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 3, use_shared_tables); break; \
            case 4: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 4, use_shared_tables); break; \
            case 5: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 5, use_shared_tables); break; \
            case 6: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 6, use_shared_tables); break; \
            case 7: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 7, use_shared_tables); break; \
            case 8: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 8, use_shared_tables); break; \
            default: return RETURN_ERROR; \
        }

    #define LAUNCH_RANK_REG_VALUE_BITS_16(pair_bits, pairs_per_word, use_shared_tables) \
        switch (spmat.value_bits) { \
            case 0: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 0, use_shared_tables); break; \
            case 1: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 1, use_shared_tables); break; \
            case 2: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 2, use_shared_tables); break; \
            case 3: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 3, use_shared_tables); break; \
            case 4: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 4, use_shared_tables); break; \
            case 5: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 5, use_shared_tables); break; \
            case 6: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 6, use_shared_tables); break; \
            case 7: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 7, use_shared_tables); break; \
            case 8: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 8, use_shared_tables); break; \
            case 9: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 9, use_shared_tables); break; \
            case 10: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 10, use_shared_tables); break; \
            case 11: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 11, use_shared_tables); break; \
            case 12: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 12, use_shared_tables); break; \
            case 13: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 13, use_shared_tables); break; \
            case 14: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 14, use_shared_tables); break; \
            case 15: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 15, use_shared_tables); break; \
            case 16: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 16, use_shared_tables); break; \
            default: return RETURN_ERROR; \
        }

    #define LAUNCH_RANK_REG_VALUE_BITS_32(pair_bits, pairs_per_word, use_shared_tables) \
        switch (spmat.value_bits) { \
            case 0: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 0, use_shared_tables); break; \
            case 1: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 1, use_shared_tables); break; \
            case 2: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 2, use_shared_tables); break; \
            case 3: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 3, use_shared_tables); break; \
            case 4: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 4, use_shared_tables); break; \
            case 5: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 5, use_shared_tables); break; \
            case 6: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 6, use_shared_tables); break; \
            case 7: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 7, use_shared_tables); break; \
            case 8: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 8, use_shared_tables); break; \
            case 9: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 9, use_shared_tables); break; \
            case 10: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 10, use_shared_tables); break; \
            case 11: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 11, use_shared_tables); break; \
            case 12: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 12, use_shared_tables); break; \
            case 13: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 13, use_shared_tables); break; \
            case 14: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 14, use_shared_tables); break; \
            case 15: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 15, use_shared_tables); break; \
            case 16: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 16, use_shared_tables); break; \
            case 17: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 17, use_shared_tables); break; \
            case 18: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 18, use_shared_tables); break; \
            case 19: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 19, use_shared_tables); break; \
            case 20: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 20, use_shared_tables); break; \
            case 21: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 21, use_shared_tables); break; \
            case 22: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 22, use_shared_tables); break; \
            case 23: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 23, use_shared_tables); break; \
            case 24: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 24, use_shared_tables); break; \
            case 25: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 25, use_shared_tables); break; \
            case 26: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 26, use_shared_tables); break; \
            case 27: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 27, use_shared_tables); break; \
            case 28: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 28, use_shared_tables); break; \
            case 29: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 29, use_shared_tables); break; \
            case 30: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 30, use_shared_tables); break; \
            case 31: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 31, use_shared_tables); break; \
            case 32: LAUNCH_RANK_REG_KERNEL(pair_bits, pairs_per_word, 32, use_shared_tables); break; \
            default: return RETURN_ERROR; \
        }

    const size_t shared_memory_size = config.shared_memory_size;
    if (config.use_shared_tables) {
        switch (spmat.pair_bits) {
            case 0:
                LAUNCH_RANK_REG_VALUE_BITS_0(0, 1, true);
                break;
            case 1:
                LAUNCH_RANK_REG_VALUE_BITS_1(1, 32, true);
                break;
            case 2:
                LAUNCH_RANK_REG_VALUE_BITS_2(2, 16, true);
                break;
            case 4:
                LAUNCH_RANK_REG_VALUE_BITS_4(4, 8, true);
                break;
            case 8:
                LAUNCH_RANK_REG_VALUE_BITS_8(8, 4, true);
                break;
            case 16:
                LAUNCH_RANK_REG_VALUE_BITS_16(16, 2, true);
                break;
            case 32:
                LAUNCH_RANK_REG_VALUE_BITS_32(32, 1, true);
                break;
            default:
                return RETURN_ERROR;
        }
    } else {
        switch (spmat.pair_bits) {
            case 0:
                LAUNCH_RANK_REG_VALUE_BITS_0(0, 1, false);
                break;
            case 1:
                LAUNCH_RANK_REG_VALUE_BITS_1(1, 32, false);
                break;
            case 2:
                LAUNCH_RANK_REG_VALUE_BITS_2(2, 16, false);
                break;
            case 4:
                LAUNCH_RANK_REG_VALUE_BITS_4(4, 8, false);
                break;
            case 8:
                LAUNCH_RANK_REG_VALUE_BITS_8(8, 4, false);
                break;
            case 16:
                LAUNCH_RANK_REG_VALUE_BITS_16(16, 2, false);
                break;
            case 32:
                LAUNCH_RANK_REG_VALUE_BITS_32(32, 1, false);
                break;
            default:
                return RETURN_ERROR;
        }
    }

    #undef LAUNCH_RANK_REG_KERNEL
    #undef LAUNCH_RANK_REG_KERNEL_BLOCK
    #undef LAUNCH_RANK_REG_VALUE_BITS_0
    #undef LAUNCH_RANK_REG_VALUE_BITS_1
    #undef LAUNCH_RANK_REG_VALUE_BITS_2
    #undef LAUNCH_RANK_REG_VALUE_BITS_4
    #undef LAUNCH_RANK_REG_VALUE_BITS_8
    #undef LAUNCH_RANK_REG_VALUE_BITS_16
    #undef LAUNCH_RANK_REG_VALUE_BITS_32

    return 0;
}
