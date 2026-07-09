#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cooperative_groups/memcpy_async.h>
#include <cub/cub.cuh>

#include <iostream>

#include "CSR-dtANS/kernel/block_thread_config.hpp"
#include "CSR-dtANS/kernel/dtANS_kernel_MV.h"
#include "check.hpp"
#include "dtANS/depack.cuh"
#include "dtANS/decoding_table.cuh"
#include "return_codes.h"
#include "table.h"

#define WORD_FMA_LO(a, b, c, d) asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c))
#define WORD_FMA_HI(a, b, c, d) d = (((dword_t)a * (dword_t)b) + (dword_t)c) >> (8 * sizeof(word_t)); //asm("mad.hi.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c))

__device__ inline word_t reconstruct_variable_word(const word_t returned_digit, const word_t returned_dbase, word_t& returned_digit_accumulator, word_t& returned_base_accumulator, const word_t*& stream_pos, const thread_mask_t& computing_threads) {
    word_t word;
    word_t remaining_returned_base;
    WORD_FMA_HI(returned_dbase, returned_base_accumulator, returned_base_accumulator, remaining_returned_base);
    thread_mask_t threads_which_load = __ballot_sync(computing_threads, !remaining_returned_base);
    word_t pos = __popc(threads_which_load & cub::LaneMaskLt());
    WORD_FMA_LO(returned_digit, returned_base_accumulator, returned_digit_accumulator, word);
    if (remaining_returned_base) {
        WORD_FMA_HI(returned_digit, returned_base_accumulator, returned_digit_accumulator, returned_digit_accumulator);
        returned_base_accumulator = remaining_returned_base;
    } else {
        returned_digit_accumulator = word;
        WORD_FMA_LO(returned_dbase, returned_base_accumulator, returned_base_accumulator, returned_base_accumulator);
        word = stream_pos[pos];
    }
    stream_pos += __popc(threads_which_load);
    return word;
}

__device__ inline void load_value(value_word_t& value, const bool& load, const word_t *& stream_pos, const thread_mask_t& computing_threads_mask) {
    thread_mask_t threads_which_load = __ballot_sync(computing_threads_mask, load);
    word_t computing_threads_count = __popc(threads_which_load);
    word_t pos = __popc(threads_which_load & cub::LaneMaskLt());
    for (int i = 0; i < VALUE_SIZE_WORDS; i++) {
        if (load) value.word[i] = stream_pos[pos];
        stream_pos += computing_threads_count;
    }

    static_assert(VALUE_SIZE_WORDS % 1 == 0);
}

__device__ inline void load_delta(index_t& col, const index_t delta, const bool& load, const word_t *& stream_pos, const thread_mask_t& computing_threads_mask) {
    thread_mask_t threads_which_load = __ballot_sync(computing_threads_mask, load);
    if (load) col += stream_pos[__popc(threads_which_load & cub::LaneMaskLt())];
    else col += delta;
    stream_pos += __popc(threads_which_load);
}

__device__ inline void process_tail_index(const decoding_table_t<delta_t>& delta_digit_base_payload_table, const word_t &delta_escape, const decoding_table_t<decoding_table_digit_base_entry_t>& value_digit_base_table, const decoding_table_t<value_t>& value_payload_table, const word_t &value_escape, const word_t delta_index, const word_t value_index, const word_t*& stream_pos, const value_t* const __restrict__ vec, word_t& col, value_t& result, word_t& work_count) {
    thread_mask_t computing_threads_mask = __ballot_sync(ALL_THREADS_MASK, work_count);
    if (work_count) {
        work_count--;
        word_t pos = __popc(computing_threads_mask & cub::LaneMaskLt());
        word_t computing_threads_count = __popc(computing_threads_mask);
        decoding_table_digit_base_payload_entry_t delta_entry = delta_digit_base_payload_table[delta_index];
        decoding_table_digit_base_entry_t value_entry = value_digit_base_table[value_index];
        value_word_t value = {.value = value_payload_table[value_index]};

        delta_t payload = decoding_table_entry_extract_payload(delta_entry);
        load_delta(col, payload, delta_index < delta_escape, stream_pos, computing_threads_mask);
        load_value(value, value_index < value_escape, stream_pos, computing_threads_mask);

        result += value.value * vec[col];
        assert(decoding_table_entry_extract_digit(delta_entry) == 0);
        assert(decoding_table_entry_extract_digit(value_entry) == 0);
    } else assert(delta_index == 0 && value_index == 0);
}

// Without this work-around compilation fails as NVCC seems unable to resolve the template argument
typedef decoding_table_t<decoding_table_digit_base_payload_entry_t> delta_digit_base_payload_table_t;
typedef decoding_table_t<decoding_table_digit_base_entry_t> value_digit_base_table_t;
typedef decoding_table_t<value_t> value_payload_table_t;

__launch_bounds__(BLOCK_SIZE_THREADS, BLOCKS_PER_SM)
__global__ void dtANS_spmat_vec_mul_kernel(
    const delta_digit_base_payload_table_t __restrict__ delta_digit_base_payload_table,
    const word_t delta_escape,
    const value_digit_base_table_t __restrict__ value_digit_base_table,
    const value_payload_table_t __restrict__ value_payload_table,
    const word_t value_escape,
    const word_t* const * const __restrict__ stream,
    const value_t* const __restrict__ vec,
    value_t* const __restrict__ res
) {
    uint32_t thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t warp_id = thread_id / warpSize;

    const word_t *stream_pos = stream[warp_id];
    
    extern __shared__ uint8_t shared_memory[];
    decoding_table_t<decoding_table_digit_base_payload_entry_t>* s_delta_digit_base_payload_table = reinterpret_cast<decoding_table_t<decoding_table_digit_base_payload_entry_t>*>(shared_memory);
    decoding_table_t<decoding_table_digit_base_entry_t>* s_value_digit_base_table = reinterpret_cast<decoding_table_t<decoding_table_digit_base_entry_t>*>(shared_memory + sizeof(decoding_table_t<decoding_table_digit_base_payload_entry_t>));
    decoding_table_t<value_t>* s_value_payload_table = reinterpret_cast<decoding_table_t<value_t>*>(shared_memory + sizeof(decoding_table_t<decoding_table_digit_base_payload_entry_t>) + sizeof(decoding_table_t<decoding_table_digit_base_entry_t>));
    auto block = cooperative_groups::this_thread_block();
    cooperative_groups::memcpy_async(block, *s_delta_digit_base_payload_table, delta_digit_base_payload_table, sizeof(decoding_table_t<decoding_table_digit_base_payload_entry_t>));
    cooperative_groups::memcpy_async(block, *s_value_digit_base_table, value_digit_base_table, sizeof(decoding_table_t<decoding_table_digit_base_entry_t>));
    cooperative_groups::memcpy_async(block, *s_value_payload_table, value_payload_table, sizeof(decoding_table_t<value_t>));

    word_t work_count = stream_pos[cub::LaneId()]; stream_pos += warpSize; // TODO: load half word instead of full word
    bool write_back = work_count != 0;
    thread_mask_t computing_threads_mask = __ballot_sync(ALL_THREADS_MASK, work_count);
    word_t pos = __popc(computing_threads_mask & cub::LaneMaskLt());
    word_t computing_threads_count = __popc(computing_threads_mask);

    word_t col = WORD_T_MAX;
    value_t result = 0;

    word_t word1 = 0, word2 = 0, word3 = 0;
    if (work_count) {
        word1 = stream_pos[pos]; stream_pos += computing_threads_count;
        word2 = stream_pos[pos]; stream_pos += computing_threads_count;
        word3 = stream_pos[pos]; stream_pos += computing_threads_count;
    }

    // TODO: Instead of broadcasting the stream_pos twice: let all threads remain active without memory accesses  (should also save a register)
    // Broadcast new stream_pos, since if all threads skip the while loop, thread 0 must have the correct stream_pos
    pos = __ffs(computing_threads_mask) - 1;
    stream_pos = (const word_t *)__shfl_sync(ALL_THREADS_MASK, (size_t)stream_pos, pos);

    word_t returned_digit_accumulator = 0, returned_base_accumulator = 1;

    word_t index1, index2, index3, index4, index5, index6, index7, index8;
    decoding_table_digit_base_payload_entry_t delta_entry1, delta_entry2, delta_entry3, delta_entry4;
    decoding_table_digit_base_entry_t value_entry1, value_entry2, value_entry3, value_entry4;
    word_t returned_digit1, returned_dbase1, returned_digit2, returned_dbase2;
    delta_t payload1, payload2, payload3, payload4;
    value_word_t value1, value2, value3, value4, value5, value6, value7, value8;

    //#pragma unroll 1 // TODO: not unrolling seems to yield the best performance for now
    computing_threads_mask = __ballot_sync(ALL_THREADS_MASK, work_count > DELTAS_PER_ITERATION);
    cooperative_groups::wait(block);
    while (work_count > DELTAS_PER_ITERATION) {
        assert(stream_pos <= stream[warp_id + 1]);
        // TODO: Prefetching does not seem to yield any performance improvements
        work_count -= DELTAS_PER_ITERATION;
        pos = __popc(computing_threads_mask & cub::LaneMaskLt());
        computing_threads_count = __popc(computing_threads_mask);

        depack_words(word1, word2, word3, index1, index2, index3, index4, index5, index6, index7, index8);
        word1 = stream_pos[pos]; stream_pos += computing_threads_count;

        delta_entry1 = (*s_delta_digit_base_payload_table)[index1];
        value_entry1 = (*s_value_digit_base_table)[index2];
        delta_entry2 = (*s_delta_digit_base_payload_table)[index3];
        value_entry2 = (*s_value_digit_base_table)[index4];
        decoding_table_entries_extract_payload(delta_entry1, delta_entry2, payload1, payload2);

        load_delta(col, payload1, index1 < delta_escape, stream_pos, computing_threads_mask);
        value1 = { .value = (*s_value_payload_table)[index2]};
        load_value(value1, index2 < value_escape, stream_pos, computing_threads_mask);
        result += value1.value * vec[col];

        load_delta(col, payload2, index3 < delta_escape, stream_pos, computing_threads_mask);
        value2 = { .value = (*s_value_payload_table)[index4]};
        load_value(value2, index4 < value_escape, stream_pos, computing_threads_mask);
        result += value2.value * vec[col];

        decoding_table_entries_extract_digit_dbase(delta_entry1, value_entry1, delta_entry2, value_entry2, returned_digit1, returned_dbase1);
        word2 = reconstruct_variable_word(returned_digit1, returned_dbase1, returned_digit_accumulator, returned_base_accumulator, stream_pos, computing_threads_mask);

        delta_entry3 = (*s_delta_digit_base_payload_table)[index5];
        value_entry3 = (*s_value_digit_base_table)[index6];
        delta_entry4 = (*s_delta_digit_base_payload_table)[index7];
        value_entry4 = (*s_value_digit_base_table)[index8];
        decoding_table_entries_extract_payload(delta_entry3, delta_entry4, payload3, payload4);

        load_delta(col, payload3, index5 < delta_escape, stream_pos, computing_threads_mask);
        value3 = { .value = (*s_value_payload_table)[index6]};
        load_value(value3, index6 < value_escape, stream_pos, computing_threads_mask);
        result += value3.value * vec[col];

        load_delta(col, payload4, index7 < delta_escape, stream_pos, computing_threads_mask);
        value4 = { .value = (*s_value_payload_table)[index8]};
        load_value(value4, index8 < value_escape, stream_pos, computing_threads_mask);
        result += value4.value * vec[col];

        decoding_table_entries_extract_digit_dbase(delta_entry3, value_entry3, delta_entry4, value_entry4, returned_digit2, returned_dbase2);
        word3 = reconstruct_variable_word(returned_digit2, returned_dbase2, returned_digit_accumulator, returned_base_accumulator, stream_pos, computing_threads_mask);

        computing_threads_mask = __ballot_sync(computing_threads_mask, work_count > DELTAS_PER_ITERATION);
    }

    // Checksum
    assert(returned_digit_accumulator == 0);
    assert(stream_pos <= stream[warp_id + 1]);

    computing_threads_mask = __ballot_sync(ALL_THREADS_MASK, !computing_threads_mask); // Threads which have the correct stream_pos have a 1 set (since their computing_thread_mask is 0)
    pos = __ffs(computing_threads_mask) - 1;
    stream_pos = (const word_t *)__shfl_sync(ALL_THREADS_MASK, (size_t)stream_pos, pos);

    depack_words(word1, word2, word3, index1, index2, index3, index4, index5, index6, index7, index8);

    process_tail_index(*s_delta_digit_base_payload_table, delta_escape, *s_value_digit_base_table, *s_value_payload_table, value_escape, index1, index2, stream_pos, vec, col, result, work_count);
    process_tail_index(*s_delta_digit_base_payload_table, delta_escape, *s_value_digit_base_table, *s_value_payload_table, value_escape, index3, index4, stream_pos, vec, col, result, work_count);
    process_tail_index(*s_delta_digit_base_payload_table, delta_escape, *s_value_digit_base_table, *s_value_payload_table, value_escape, index5, index6, stream_pos, vec, col, result, work_count);
    process_tail_index(*s_delta_digit_base_payload_table, delta_escape, *s_value_digit_base_table, *s_value_payload_table, value_escape, index7, index8, stream_pos, vec, col, result, work_count);

    if (write_back) res[thread_id] = result;

    assert(work_count == 0);
    assert(stream_pos <= stream[warp_id + 1]);
    assert(__any_sync(ALL_THREADS_MASK, stream_pos == stream[warp_id + 1]));
}

int dtANS_spmat_vec_mul_kernel_prepare() {
    CHECK_CUDA(cudaFuncSetAttribute(dtANS_spmat_vec_mul_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SHARED_MEMORY_SIZE_BYTES));
    return 0;
}

int dtANS_spmat_vec_mul_kernel_call(
    const dtANS_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    word_t block_threads
) {
    block_threads = csr_dtans_default_block_threads(
        block_threads,
        "CSR_DTANS_DTANS_BLOCK_THREADS",
        BLOCK_SIZE_THREADS
    );
    if (!csr_dtans_block_threads_is_valid(block_threads) || block_threads == 0) return RETURN_ERROR;

    const size_t total_warps = (size_t)spmat.blocks * BLOCK_SIZE_WARPS;
    if (total_warps == 0) return RETURN_SUCCESS;
    const size_t launch_blocks = csr_dtans_blocks_for_warps(total_warps, block_threads);
    dtANS_spmat_vec_mul_kernel<<<launch_blocks, block_threads, SHARED_MEMORY_SIZE_BYTES>>>(*spmat.d_delta_digit_base_payload_table, spmat.delta_escape, *spmat.d_value_digit_base_table, *spmat.d_value_payload_table, spmat.value_escape, spmat.d_streams, d_vec, d_res);

    return 0;
}
