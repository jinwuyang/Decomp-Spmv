#ifndef SIMPLE_CSR_KERNEL_MV_HPP
#define SIMPLE_CSR_KERNEL_MV_HPP

#include <cstddef>

#include "CSR-dtANS/kernel/simple_csr_kernel_MV.h"

int simple_csr_row_spmat_vec_mul_kernel_benchmark(
    const simple_csr_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    value_t* d_scratch_res,
    const size_t runs,
    double& kernel_time_seconds,
    word_t block_threads = 0
);

int simple_csr_fixed_spmat_vec_mul_kernel_benchmark(
    const simple_csr_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    value_t* d_scratch_res,
    const size_t runs,
    double& kernel_time_seconds,
    index_t elements_per_thread,
    word_t block_threads = 0
);

#endif // SIMPLE_CSR_KERNEL_MV_HPP
