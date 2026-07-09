#ifndef DECODING_TABLE_CUH
#define DECODING_TABLE_CUH

#include "table.h"

typedef word_t word_2_16_t;
typedef word_t word_2_8_t;

#define HIGHER_HALF_OF_EACH_HALFWORD_SELECTOR 0x3175U
#define HIGHER_HALF_OF_EACH_HALFWORD(word1, word2) __byte_perm(word1, word2, HIGHER_HALF_OF_EACH_HALFWORD_SELECTOR)

#define LOWER_HALF_OF_EACH_HALFWORD_MASK 0x00FF00FFU
#define LOWER_HALF_OF_EACH_HALFWORD(word) (word & LOWER_HALF_OF_EACH_HALFWORD_MASK)

#define LOWER_HALF_MASK 0x0000FFFFU
#define LOWER_HALF(word) (word & LOWER_HALF_MASK)

#define LOWER_QUARTER_MASK 0x000000FFU
#define LOWER_QUARTER(word) (word & LOWER_QUARTER_MASK)

#define UPPER_HALF_SHIFT 16
#define UPPER_HALF(word) (word >> UPPER_HALF_SHIFT)

#define base_FROM_UPPER_HALF_Dbase(word) (UPPER_HALF(word) + 1) // Should compile into a single LEA.HI SASS instruction (or a IMAD.HI)

__device__ inline word_t decoding_table_entry_extract_payload(decoding_table_digit_base_payload_entry_t entry) {
    return LOWER_HALF(HIGHER_HALF_OF_EACH_HALFWORD(entry, entry));
}

__device__ inline word_t decoding_table_entry_extract_digit(decoding_table_digit_base_payload_entry_t entry) {
    return LOWER_QUARTER(entry);
}


__device__ inline void decoding_table_entries_extract_payload(decoding_table_digit_base_payload_entry_t entry1, decoding_table_digit_base_payload_entry_t entry2, word_t& payload1, word_t& payload2) {
    payload1 = HIGHER_HALF_OF_EACH_HALFWORD(0, entry1);
    payload2 = HIGHER_HALF_OF_EACH_HALFWORD(0, entry2);
}

__device__ inline void decoding_table_entries_extract_digit_dbase(decoding_table_digit_base_payload_entry_t entry1, decoding_table_digit_base_payload_entry_t entry2, decoding_table_digit_base_payload_entry_t entry3, decoding_table_digit_base_payload_entry_t entry4, word_t& digit, word_t& dbase) {
    word_2_8_t dbase2_digit2 = LOWER_HALF_OF_EACH_HALFWORD(entry2);
    word_2_8_t dbase4_digit4 = LOWER_HALF_OF_EACH_HALFWORD(entry4);
    word_2_8_t dbase1_digit1 = LOWER_HALF_OF_EACH_HALFWORD(entry1);
    word_2_8_t dbase3_digit3 = LOWER_HALF_OF_EACH_HALFWORD(entry3);
    word_t base2 = base_FROM_UPPER_HALF_Dbase(dbase2_digit2);
    word_t base4 = base_FROM_UPPER_HALF_Dbase(dbase4_digit4);
    word_2_16_t dbase12_digit12 = dbase1_digit1 * base2 + dbase2_digit2;
    word_2_16_t dbase34_digit34 = dbase3_digit3 * base4 + dbase4_digit4;
    word_t base34 = base_FROM_UPPER_HALF_Dbase(dbase34_digit34);
    word_t base12 = base_FROM_UPPER_HALF_Dbase(dbase12_digit12);
    digit = LOWER_HALF(dbase12_digit12) * base34 + LOWER_HALF(dbase34_digit34);
    dbase = base12 * base34 - 1;
}

#endif // DECODING_TABLE_CUH