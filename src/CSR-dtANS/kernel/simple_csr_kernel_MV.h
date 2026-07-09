#ifndef SIMPLE_CSR_KERNEL_MV_H
#define SIMPLE_CSR_KERNEL_MV_H

#include "CSR-dtANS/simple_csr_matrix.h"

#define SIMPLE_CSR_BLOCK_THREADS 256

int simple_csr_row_spmat_vec_mul_kernel_call(
    const simple_csr_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    word_t block_threads = 0
);

int simple_csr_fixed_spmat_vec_mul_kernel_call(
    const simple_csr_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    index_t elements_per_thread,
    word_t block_threads = 0
);

#endif // SIMPLE_CSR_KERNEL_MV_H
