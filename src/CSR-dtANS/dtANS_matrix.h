#ifndef DTANS_MATRIX_H
#define DTANS_MATRIX_H

#include <cstdint>

#include "CUDA/platform.h"
#include "configuration.h"
#include "table.h"

#define DELTAS_PER_ITERATION 4
#define VALUES_PER_ITERATION DELTAS_PER_ITERATION
#define WORDS_PER_ITERATION 3

#define BLOCKS_PER_SM 1
#define BLOCK_SIZE_WARPS 32
#define BLOCK_SIZE_THREADS (BLOCK_SIZE_WARPS * WARP_SIZE)

#define SHARED_MEMORY_SIZE_BYTES (sizeof(decoding_table_t<decoding_table_digit_base_payload_entry_t>) + sizeof(decoding_table_t<decoding_table_digit_base_entry_t>) + sizeof(decoding_table_t<value_t>))

#define VALUE_SIZE_WORDS ((sizeof(value_t) + sizeof(word_t) - 1) / sizeof(word_t))
#define DELTA_SIZE_WORDS ((sizeof(index_t) + sizeof(word_t) - 1) / sizeof(word_t))
union value_word_t {
    value_t value;
    word_t word[VALUE_SIZE_WORDS];
};

struct dtANS_spmat_t {
    decoding_table_t<decoding_table_digit_base_payload_entry_t>* d_delta_digit_base_payload_table;
    word_t delta_escape;
    decoding_table_t<decoding_table_digit_base_entry_t>* d_value_digit_base_table;
    decoding_table_t<value_t>* d_value_payload_table;
    word_t value_escape;
    word_t** d_streams;
    word_t blocks;
};

#endif // DTANS_MATRIX_H