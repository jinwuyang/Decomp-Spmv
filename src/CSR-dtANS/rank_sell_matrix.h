#ifndef RANK_SELL_MATRIX_H
#define RANK_SELL_MATRIX_H

#include <cstddef>

#include "CSR-dtANS/rank8_matrix.h"

struct rank_sell_spmat_t {
    index_t* d_delta_decode_table;
    value_t* d_value_decode_table;
    word_t* d_packed_stream;
    word_t* d_escape_stream;
    size_t* d_packed_offsets;
    size_t* d_escape_offsets;
    index_t* d_slice_lengths;
    index_t* d_row_lengths;
    index_t nrows;
    index_t ncols;
    index_t slices;
    word_t slice_size;
    word_t pair_bits;
    word_t delta_bits;
    word_t value_bits;
    word_t delta_table_size;
    word_t value_table_size;
    size_t packed_words;
    size_t escape_words;
    size_t sell_slots;
};

#endif // RANK_SELL_MATRIX_H
