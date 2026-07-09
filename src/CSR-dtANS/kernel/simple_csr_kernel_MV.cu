#include <cuda.h>
#include <cuda_runtime.h>

#include "CSR-dtANS/kernel/block_thread_config.hpp"
#include "CSR-dtANS/kernel/simple_csr_kernel_MV.h"
#include "CSR-dtANS/kernel/spmv_fma.hpp"
#include "check.hpp"
#include "return_codes.h"

__device__ index_t simple_csr_find_row(
    const index_t* const __restrict__ row_ptr,
    const index_t nrows,
    const index_t nnz_index
) {
    index_t low = 0;
    index_t high = nrows;
    while (low + 1 < high) {
        const index_t mid = low + (high - low) / 2;
        if (row_ptr[mid] <= nnz_index) {
            low = mid;
        } else {
            high = mid;
        }
    }
    return low;
}

__global__ void simple_csr_row_spmat_vec_mul_kernel(
    const index_t* const __restrict__ row_ptr,
    const index_t* const __restrict__ col_ind,
    const value_t* const __restrict__ val,
    const index_t nrows,
    const value_t* const __restrict__ vec,
    value_t* const __restrict__ res
) {
    const index_t row = (index_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nrows) return;

    value_t sum = 0;
    for (index_t pos = row_ptr[row]; pos < row_ptr[(size_t)row + 1]; pos++) {
        sum = spmv_fma(val[pos], vec[col_ind[pos]], sum);
    }
    res[row] = sum;
}

template<index_t ELEMENTS_PER_THREAD>
__global__ void simple_csr_fixed_spmat_vec_mul_kernel(
    const index_t* const __restrict__ row_ptr,
    const index_t* const __restrict__ col_ind,
    const value_t* const __restrict__ val,
    const index_t nrows,
    const index_t nnz,
    const value_t* const __restrict__ vec,
    value_t* const __restrict__ res
) {
    const index_t thread_id = (index_t)blockIdx.x * blockDim.x + threadIdx.x;
    const index_t begin = thread_id * ELEMENTS_PER_THREAD;
    if (begin >= nnz) return;
    const index_t end_unclamped = begin + ELEMENTS_PER_THREAD;
    const index_t end = end_unclamped < nnz ? end_unclamped : nnz;

    index_t row = simple_csr_find_row(row_ptr, nrows, begin);
    index_t row_end = row_ptr[(size_t)row + 1];
    value_t row_sum = 0;

    #pragma unroll
    for (index_t offset = 0; offset < ELEMENTS_PER_THREAD; offset++) {
        const index_t pos = begin + offset;
        if (pos >= end) break;
        while (row + 1 < nrows && pos >= row_end) {
            if (row_sum != value_t()) {
                atomicAdd(&res[row], row_sum);
                row_sum = 0;
            }
            row++;
            row_end = row_ptr[(size_t)row + 1];
        }
        row_sum = spmv_fma(val[pos], vec[col_ind[pos]], row_sum);
    }

    if (row_sum != value_t()) {
        atomicAdd(&res[row], row_sum);
    }
}

int simple_csr_row_spmat_vec_mul_kernel_call(
    const simple_csr_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    word_t block_threads
) {
    if (spmat.nrows == 0) return RETURN_SUCCESS;
    block_threads = csr_dtans_default_block_threads(
        block_threads,
        "CSR_DTANS_SIMPLE_CSR_BLOCK_THREADS",
        SIMPLE_CSR_BLOCK_THREADS
    );
    if (!csr_dtans_block_threads_is_valid(block_threads) || block_threads == 0) return RETURN_ERROR;
    const size_t blocks = csr_dtans_blocks_for_items((size_t)spmat.nrows, block_threads);
    simple_csr_row_spmat_vec_mul_kernel<<<blocks, block_threads>>>(
        spmat.d_row_ptr,
        spmat.d_col_ind,
        spmat.d_val,
        spmat.nrows,
        d_vec,
        d_res
    );
    return RETURN_SUCCESS;
}

int simple_csr_fixed_spmat_vec_mul_kernel_call(
    const simple_csr_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    index_t elements_per_thread,
    word_t block_threads
) {
    if (spmat.nnz == 0) return RETURN_SUCCESS;
    if (elements_per_thread == 0) return RETURN_ERROR;
    if (spmat.nnz > (size_t)((index_t)-1)) return RETURN_ERROR;

    const index_t nnz = (index_t)spmat.nnz;
    block_threads = csr_dtans_default_block_threads(
        block_threads,
        "CSR_DTANS_SIMPLE_CSR_BLOCK_THREADS",
        SIMPLE_CSR_BLOCK_THREADS
    );
    if (!csr_dtans_block_threads_is_valid(block_threads) || block_threads == 0) return RETURN_ERROR;
    const index_t chunks = (nnz + elements_per_thread - 1) / elements_per_thread;
    const size_t blocks = csr_dtans_blocks_for_items((size_t)chunks, block_threads);

    #define LAUNCH_SIMPLE_CSR_FIXED(elements) \
        do { \
            simple_csr_fixed_spmat_vec_mul_kernel<elements><<<blocks, block_threads>>>( \
                spmat.d_row_ptr, \
                spmat.d_col_ind, \
                spmat.d_val, \
                spmat.nrows, \
                nnz, \
                d_vec, \
                d_res \
            ); \
        } while (false)

    switch (elements_per_thread) {
        case 1: LAUNCH_SIMPLE_CSR_FIXED(1); break;
        case 2: LAUNCH_SIMPLE_CSR_FIXED(2); break;
        case 4: LAUNCH_SIMPLE_CSR_FIXED(4); break;
        case 8: LAUNCH_SIMPLE_CSR_FIXED(8); break;
        case 16: LAUNCH_SIMPLE_CSR_FIXED(16); break;
        case 32: LAUNCH_SIMPLE_CSR_FIXED(32); break;
        case 64: LAUNCH_SIMPLE_CSR_FIXED(64); break;
        case 128: LAUNCH_SIMPLE_CSR_FIXED(128); break;
        default: return RETURN_ERROR;
    }

    #undef LAUNCH_SIMPLE_CSR_FIXED
    return RETURN_SUCCESS;
}
