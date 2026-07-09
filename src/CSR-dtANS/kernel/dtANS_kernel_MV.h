#ifndef DTANS_KERNEL_MV_H
#define DTANS_KERNEL_MV_H

#include "CSR-dtANS/dtANS_matrix.h"

int dtANS_spmat_vec_mul_kernel_prepare();

int dtANS_spmat_vec_mul_kernel_call(
    const dtANS_spmat_t& spmat,
    const value_t* d_vec,
    value_t* d_res,
    word_t block_threads = 0
);

#endif // DTANS_KERNEL_MV_H
