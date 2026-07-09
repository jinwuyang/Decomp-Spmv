#ifndef RANK_FIXED_MATRIX_H
#define RANK_FIXED_MATRIX_H

#include <cstddef>

#include "CSR-dtANS/dtANS_matrix.h"

struct rank_fixed_spmat_t {
    index_t* d_delta_decode_table;
    value_t* d_value_decode_table;
    word_t** d_streams;
    index_t* d_csr_row_ptr;
    index_t* d_warp_start_rows;
    index_t nrows;
    size_t nnz;
    size_t chunk_count;
    word_t pair_bits;
    word_t delta_bits;
    word_t value_bits;
    word_t chunk_words;
    word_t delta_table_size;
    word_t value_table_size;
};

#endif // RANK_FIXED_MATRIX_H
