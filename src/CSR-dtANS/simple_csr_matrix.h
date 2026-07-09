#ifndef SIMPLE_CSR_MATRIX_H
#define SIMPLE_CSR_MATRIX_H

#include <cstddef>

#include "configuration.h"

struct simple_csr_spmat_t {
    index_t* d_row_ptr;
    index_t* d_col_ind;
    value_t* d_val;
    index_t nrows;
    size_t nnz;
};

#endif // SIMPLE_CSR_MATRIX_H
