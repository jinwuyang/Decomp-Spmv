#include <cassert>

#include "dtANS/decoding_table.hpp"

#define LOWER_HALF_INTO_UPPER_HALFS_OF_HALFWORDS(word) (((word & 0xFF00U) << 16) | ((word & 0xFFU) << 8))

decoding_table_digit_base_payload_entry_t decoding_table_entry_from_digit_base_payload(word_t digit, word_t base, word_t payload) {
    word_t dbase = base - 1;
    assert(digit <= dbase);
    assert(dbase <= MAX_RETURNED_DBASE);
    assert(payload <= MAX_PAYLOAD);
    return LOWER_HALF_INTO_UPPER_HALFS_OF_HALFWORDS(payload) | (dbase << 16) | digit;
}

// TODO Make these unspecific to payload

decoding_table_digit_base_entry_t decoding_table_entry_from_digit_base(word_t digit, word_t base, value_t payload) {
    word_t dbase = base - 1;
    assert(digit <= dbase);
    assert(dbase <= MAX_RETURNED_DBASE);
    return (dbase << 16) | digit;
}

value_t decoding_table_entry_from_payload(word_t digit, word_t base, value_t payload) {
    (void)digit;
    (void)base;
    return payload;
}
