#ifndef RANK_ROW_DELTA_MATRIX_H
#define RANK_ROW_DELTA_MATRIX_H

#include <cstddef>

#include "CSR-dtANS/dtANS_matrix.h"

struct rank_row_delta_spmat_t {
    index_t* d_delta_decode_table;
    value_t* d_value_decode_table;
    word_t** d_streams;
    index_t* d_group_nnz;
    index_t nrows;
    size_t group_count;
    word_t pair_bits;
    word_t delta_bits;
    word_t value_bits;
    word_t row_bits;
    word_t rows_per_warp;
    word_t delta_table_size;
    word_t value_table_size;
};

#endif // RANK_ROW_DELTA_MATRIX_H
