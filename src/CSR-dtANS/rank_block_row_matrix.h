#ifndef RANK_BLOCK_ROW_MATRIX_H
#define RANK_BLOCK_ROW_MATRIX_H

#include "CSR-dtANS/dtANS_matrix.h"

#define RANK_BLOCK_ROW_THREADS 256

struct rank_block_row_spmat_t {
    index_t* d_delta_decode_table;
    value_t* d_value_decode_table;
    word_t** d_streams;
    index_t* d_csr_row_ptr;
    index_t nrows;
    word_t pair_bits;
    word_t delta_bits;
    word_t value_bits;
    word_t delta_table_size;
    word_t value_table_size;
};

#endif // RANK_BLOCK_ROW_MATRIX_H
