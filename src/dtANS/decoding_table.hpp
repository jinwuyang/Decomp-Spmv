#ifndef DECODING_TABLE_HPP
#define DECODING_TABLE_HPP

#include "CUDA/platform.h"
#include "table.h"

decoding_table_digit_base_payload_entry_t decoding_table_entry_from_digit_base_payload(word_t digit, word_t base, word_t payload);
decoding_table_digit_base_entry_t decoding_table_entry_from_digit_base(word_t digit, word_t base, value_t payload);
value_t decoding_table_entry_from_payload(word_t digit, word_t base, value_t payload);

#endif // DECODING_TABLE_HPP