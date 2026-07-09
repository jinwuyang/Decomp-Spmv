#ifndef RANK8_MATRIX_H
#define RANK8_MATRIX_H

#include "CSR-dtANS/dtANS_matrix.h"

#define RANK_AUTO_BITS WORD_T_MAX

struct rank8_spmat_t {
    index_t* d_delta_decode_table;
    value_t* d_value_decode_table;
    word_t** d_streams;
    word_t blocks;
    index_t nrows;
    word_t rows_per_thread;
    word_t pair_bits;
    word_t delta_bits;
    word_t value_bits;
    word_t delta_table_size;
    word_t value_table_size;
};

#endif // RANK8_MATRIX_H
