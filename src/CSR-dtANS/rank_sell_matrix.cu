#include <cuda.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <iostream>

#include "CSR-dtANS/rank_sell_matrix.hpp"
#include "CUDA/cuda_helpers.hpp"
#include "check.hpp"
#include "return_codes.h"

namespace {

constexpr int RANK_SELL_LAYOUT_THREADS = 256;

__global__ void rank_sell_slice_lengths_kernel(
    const index_t* const __restrict__ row_lengths,
    const index_t nrows,
    const word_t slice_size,
    const index_t slices,
    index_t* const __restrict__ slice_lengths
) {
    const index_t slice = blockIdx.x;
    if (slice >= slices) return;

    __shared__ index_t shared_max[RANK_SELL_LAYOUT_THREADS];
    index_t local_max = 0;
    const index_t row_begin = slice * slice_size;
    const index_t unclamped_row_end = row_begin + slice_size;
    const index_t row_end = unclamped_row_end < nrows ? unclamped_row_end : nrows;
    for (index_t row = row_begin + threadIdx.x; row < row_end; row += blockDim.x) {
        const index_t row_length = row_lengths[row];
        local_max = local_max > row_length ? local_max : row_length;
    }

    shared_max[threadIdx.x] = local_max;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const index_t lhs = shared_max[threadIdx.x];
            const index_t rhs = shared_max[threadIdx.x + stride];
            shared_max[threadIdx.x] = lhs > rhs ? lhs : rhs;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        slice_lengths[slice] = shared_max[0];
    }
}

__global__ void rank_sell_slot_counts_kernel(
    const index_t* const __restrict__ slice_lengths,
    const index_t slices,
    const word_t slice_size,
    size_t* const __restrict__ slot_counts
) {
    const index_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index == 0) {
        slot_counts[0] = 0;
    } else if (index <= slices) {
        slot_counts[index] = (size_t)slice_lengths[index - 1] * slice_size;
    }
}

} // namespace

bool rank_sell_slice_size_is_supported(const word_t slice_size) {
    return slice_size == 1 || slice_size == 2 || slice_size == 4 || slice_size == 8
        || slice_size == 16 || slice_size == 32;
}

int rank_sell_compute_slice_layout_gpu(
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& row_lengths,
    const word_t slice_size,
    std::vector<index_t>& slice_lengths,
    std::vector<size_t>& slice_slot_offsets
) {
    if (!rank_sell_slice_size_is_supported(slice_size)) {
        std::cerr << "SELL-RANK supports slice_size in {1,2,4,8,16,32}, got "
                  << slice_size << std::endl;
        return RETURN_ERROR;
    }
    if (row_lengths.size() != (size_t)header.nrows) {
        std::cerr << "SELL-RANK row_lengths size mismatch." << std::endl;
        return RETURN_ERROR;
    }

    const index_t slices = (header.nrows + slice_size - 1) / slice_size;
    slice_lengths.assign(slices, 0);
    slice_slot_offsets.assign((size_t)slices + 1, 0);

    index_t* d_row_lengths = nullptr;
    index_t* d_slice_lengths = nullptr;
    size_t* d_slot_counts = nullptr;
    size_t* d_slice_slot_offsets = nullptr;

    CHECK_CALL(copy_vector_to_device(d_row_lengths, row_lengths));
    CHECK_CUDA(cudaMalloc((void**)&d_slice_lengths, slice_lengths.size() * sizeof(index_t)));
    CHECK_CUDA(cudaMalloc((void**)&d_slot_counts, slice_slot_offsets.size() * sizeof(size_t)));
    CHECK_CUDA(cudaMalloc((void**)&d_slice_slot_offsets, slice_slot_offsets.size() * sizeof(size_t)));

    rank_sell_slice_lengths_kernel<<<slices, RANK_SELL_LAYOUT_THREADS>>>(
        d_row_lengths,
        header.nrows,
        slice_size,
        slices,
        d_slice_lengths
    );
    CHECK_CUDA(cudaPeekAtLastError());

    const int count_blocks = ((int)slices + 1 + RANK_SELL_LAYOUT_THREADS - 1) / RANK_SELL_LAYOUT_THREADS;
    rank_sell_slot_counts_kernel<<<count_blocks, RANK_SELL_LAYOUT_THREADS>>>(
        d_slice_lengths,
        slices,
        slice_size,
        d_slot_counts
    );
    CHECK_CUDA(cudaPeekAtLastError());

    void* d_temp_storage = nullptr;
    size_t temp_storage_bytes = 0;
    CHECK_CUDA(cub::DeviceScan::InclusiveSum(
        d_temp_storage,
        temp_storage_bytes,
        d_slot_counts,
        d_slice_slot_offsets,
        (int)slice_slot_offsets.size()
    ));
    CHECK_CUDA(cudaMalloc(&d_temp_storage, temp_storage_bytes));
    CHECK_CUDA(cub::DeviceScan::InclusiveSum(
        d_temp_storage,
        temp_storage_bytes,
        d_slot_counts,
        d_slice_slot_offsets,
        (int)slice_slot_offsets.size()
    ));

    CHECK_CALL(copy_vector_from_device(slice_lengths, d_slice_lengths));
    CHECK_CALL(copy_vector_from_device(slice_slot_offsets, d_slice_slot_offsets));
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaFree(d_temp_storage));
    CHECK_CUDA(cudaFree(d_slice_slot_offsets));
    CHECK_CUDA(cudaFree(d_slot_counts));
    CHECK_CUDA(cudaFree(d_slice_lengths));
    CHECK_CUDA(cudaFree(d_row_lengths));
    return RETURN_SUCCESS;
}
