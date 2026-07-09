#ifndef ENCODE_HPP
#define ENCODE_HPP

#include <ranges>

#include "dtANS/encoding_table.hpp"

template<typename payload1_t, typename payload2_t, typename payload3_t, typename payload4_t>
word_t determine_quartet_dbase(payload1_t payload1, payload2_t payload2, payload3_t payload3, payload4_t payload4, const EncodingTable<payload1_t>& encoding_table1, const EncodingTable<payload2_t>& encoding_table2, const EncodingTable<payload3_t>& encoding_table3, const EncodingTable<payload4_t>& encoding_table4) {
    return encoding_table1.get_indices(payload1).size() * encoding_table2.get_indices(payload2).size() * encoding_table3.get_indices(payload3).size() * encoding_table4.get_indices(payload4).size() - 1;
}


template<typename payload1_t, typename payload2_t, typename payload3_t, typename payload4_t>
void embed_returned_digit_in_indices(word_t digit, const payload1_t payload1, const payload2_t payload2, payload3_t const payload3, const payload4_t payload4, const EncodingTable<payload1_t>& encoding_table1, const EncodingTable<payload2_t>& encoding_table2, const EncodingTable<payload3_t>& encoding_table3, const EncodingTable<payload4_t>& encoding_table4, word_t& index1, word_t& index2, word_t& index3, word_t& index4) {
    assert(digit <= determine_quartet_dbase(payload1, payload2, payload3, payload4, encoding_table1, encoding_table2, encoding_table3, encoding_table4));

    const std::vector<word_t>& offsets4 = encoding_table4.get_indices(payload4);
    word_t digit4 = digit % offsets4.size();
    index4 = offsets4[digit4];
    digit /= offsets4.size();

    const std::vector<word_t>& offsets3 = encoding_table3.get_indices(payload3);
    word_t digit3 = digit % offsets3.size();
    index3 = offsets3[digit3];
    digit /= offsets3.size();

    const std::vector<word_t>& offsets2 = encoding_table2.get_indices(payload2);
    word_t digit2 = digit % offsets2.size();
    index2 = offsets2[digit2];
    digit /= offsets2.size();

    const std::vector<word_t>& offsets1 = encoding_table1.get_indices(payload1);
    word_t digit1 = digit % offsets1.size();
    index1 = offsets1[digit1];

    assert(digit < offsets1.size());
}


template<typename payload1_it_t, typename payload2_it_t, typename payload3_it_t, typename payload4_it_t, typename payload5_it_t, typename payload6_it_t, typename payload7_it_t, typename payload8_it_t,
typename payload1_t, typename payload2_t, typename payload3_t, typename payload4_t, typename payload5_t, typename payload6_t, typename payload7_t, typename payload8_t>
std::vector<word_t> determine_returned_dbases(const payload1_it_t payload1_first, const payload1_it_t payload1_last, const payload2_it_t payload2_first, const payload2_it_t payload2_last, const payload3_it_t payload3_first, const payload3_it_t payload3_last, const payload4_it_t payload4_first, const payload4_it_t payload4_last, const payload5_it_t payload5_first, const payload5_it_t payload5_last, const payload6_it_t payload6_first, const payload6_it_t payload6_last, const payload7_it_t payload7_first, const payload7_it_t payload7_last, const payload8_it_t payload8_first, const payload8_it_t payload8_last,
const EncodingTable<payload1_t>& encoding_table1, const EncodingTable<payload2_t>& encoding_table2, const EncodingTable<payload3_t>& encoding_table3, const EncodingTable<payload4_t>& encoding_table4, const EncodingTable<payload5_t>& encoding_table5, const EncodingTable<payload6_t>& encoding_table6, const EncodingTable<payload7_t>& encoding_table7, const EncodingTable<payload8_t>& encoding_table8) {
    assert((payload1_last - payload1_first) == (payload2_last - payload2_first));
    assert((payload2_last - payload2_first) == (payload3_last - payload3_first));
    assert((payload3_last - payload3_first) == (payload4_last - payload4_first));
    assert((payload4_last - payload4_first) == (payload5_last - payload5_first));
    assert((payload5_last - payload5_first) == (payload6_last - payload6_first));
    assert((payload6_last - payload6_first) == (payload7_last - payload7_first));
    assert((payload7_last - payload7_first) == (payload8_last - payload8_first));

    std::vector<word_t> dbases; dbases.reserve((payload1_last - payload1_first) * 2); // TODO make these 2s be computed
    payload1_it_t it1 = payload1_first;
    payload2_it_t it2 = payload2_first;
    payload3_it_t it3 = payload3_first;
    payload4_it_t it4 = payload4_first;
    payload5_it_t it5 = payload5_first;
    payload6_it_t it6 = payload6_first;
    payload7_it_t it7 = payload7_first;
    payload8_it_t it8 = payload8_first;
    while (it1 < payload1_last && it2 < payload2_last && it3 < payload3_last && it4 < payload4_last && it5 < payload5_last && it6 < payload6_last && it7 < payload7_last && it8 < payload8_last) {
        dbases.push_back(determine_quartet_dbase(*it1++, *it2++, *it3++, *it4++, encoding_table1, encoding_table2, encoding_table3, encoding_table4));
        dbases.push_back(determine_quartet_dbase(*it5++, *it6++, *it7++, *it8++, encoding_table5, encoding_table6, encoding_table7, encoding_table8));
    }
    assert(it1 == payload1_last && it2 == payload2_last && it3 == payload3_last && it4 == payload4_last && it5 == payload5_last && it6 == payload6_last && it7 == payload7_last && it8 == payload8_last);

    return dbases;
}

std::vector<word_t> determine_returned_base_accumulators(const std::vector<word_t> returned_dbases);


template<typename payload1_t, typename payload2_t, typename payload3_t, typename payload4_t>
void encode_quartet(dword_t& returned_digit_accumulator, dword_t& returned_base_accumulator, const word_t returned_base_accumulator_before, std::optional<word_t>& encoded_stream_entry, const word_t returned_dbase, const word_t word, const payload1_t payload1, const payload2_t payload2, const payload3_t payload3, const payload4_t payload4, const EncodingTable<payload1_t>& encoding_table1, const EncodingTable<payload2_t>& encoding_table2, const EncodingTable<payload3_t>& encoding_table3, const EncodingTable<payload4_t>& encoding_table4, word_t& index1, word_t& index2, word_t& index3, word_t& index4) {
    if (returned_base_accumulator <= returned_dbase) {
        returned_digit_accumulator = (returned_digit_accumulator << (8 * sizeof(word_t))) | word;
    } else {
        encoded_stream_entry = word;
    }
    returned_base_accumulator = returned_base_accumulator_before;
    embed_returned_digit_in_indices(returned_digit_accumulator / returned_base_accumulator, payload1, payload2, payload3, payload4, encoding_table1, encoding_table2, encoding_table3, encoding_table4, index1, index2, index3, index4);
    returned_digit_accumulator %= returned_base_accumulator;

    assert(returned_base_accumulator < WORD_T_MAX); // Always true because of assertion in determine_returned_base_accumulators (but useful for clarity)
    assert(returned_digit_accumulator < returned_base_accumulator); // Always true because of modulo operation (but useful for clarity)
}

template<typename payload_t>
word_t encode_tail(const payload_t payload, const EncodingTable<payload_t>& encoding_table) {
    return encoding_table.get_indices(payload)[0];
}

template<typename payload1_t, typename payload2_t, typename payload3_t, typename payload4_t, typename payload5_t, typename payload6_t, typename payload7_t, typename payload8_t,
typename payload1_container_t, typename payload2_container_t, typename payload3_container_t, typename payload4_container_t, typename payload5_container_t, typename payload6_container_t, typename payload7_container_t, typename payload8_container_t>
std::vector<std::optional<word_t>> encode_stream(const payload1_container_t& payload1, const payload2_container_t& payload2, const payload3_container_t& payload3, const payload4_container_t& payload4, const payload5_container_t& payload5, const payload6_container_t& payload6, const payload7_container_t& payload7, const payload8_container_t& payload8, const EncodingTable<payload1_t>& encoding_table1, const EncodingTable<payload2_t>& encoding_table2, const EncodingTable<payload3_t>& encoding_table3, const EncodingTable<payload4_t>& encoding_table4, const EncodingTable<payload5_t>& encoding_table5, const EncodingTable<payload6_t>& encoding_table6, const EncodingTable<payload7_t>& encoding_table7, const EncodingTable<payload8_t>& encoding_table8) {
    assert(payload1.size() >= payload2.size());
    assert(payload2.size() >= payload3.size());
    assert(payload3.size() >= payload4.size());
    assert(payload4.size() >= payload5.size());
    assert(payload5.size() >= payload6.size());
    assert(payload6.size() >= payload7.size());
    assert(payload7.size() >= payload8.size());
    assert(payload8.size() >= 0);
    assert(payload8.size() + 1 >= payload1.size()); // First and last differ by at most one

    if (payload1.size() == 0) return {}; // Nothing to encode

    size_t iterations = payload1.size() - 1;

    word_t index1 = (payload1.size() > iterations) ? encode_tail(payload1.back(), encoding_table1) : 0;
    word_t index2 = (payload2.size() > iterations) ? encode_tail(payload2.back(), encoding_table2) : 0;
    word_t index3 = (payload3.size() > iterations) ? encode_tail(payload3.back(), encoding_table3) : 0;
    word_t index4 = (payload4.size() > iterations) ? encode_tail(payload4.back(), encoding_table4) : 0;
    word_t index5 = (payload5.size() > iterations) ? encode_tail(payload5.back(), encoding_table5) : 0;
    word_t index6 = (payload6.size() > iterations) ? encode_tail(payload6.back(), encoding_table6) : 0;
    word_t index7 = (payload7.size() > iterations) ? encode_tail(payload7.back(), encoding_table7) : 0;
    word_t index8 = (payload8.size() > iterations) ? encode_tail(payload8.back(), encoding_table8) : 0;

    const auto payload1_loop = payload1 | std::views::take(iterations);
    const auto payload2_loop = payload2 | std::views::take(iterations);
    const auto payload3_loop = payload3 | std::views::take(iterations);
    const auto payload4_loop = payload4 | std::views::take(iterations);
    const auto payload5_loop = payload5 | std::views::take(iterations);
    const auto payload6_loop = payload6 | std::views::take(iterations);
    const auto payload7_loop = payload7 | std::views::take(iterations);
    const auto payload8_loop = payload8 | std::views::take(iterations);


    const auto payload1_loop_reverse = payload1_loop | std::views::reverse;
    const auto payload2_loop_reverse = payload2_loop | std::views::reverse;
    const auto payload3_loop_reverse = payload3_loop | std::views::reverse;
    const auto payload4_loop_reverse = payload4_loop | std::views::reverse;
    const auto payload5_loop_reverse = payload5_loop | std::views::reverse;
    const auto payload6_loop_reverse = payload6_loop | std::views::reverse;
    const auto payload7_loop_reverse = payload7_loop | std::views::reverse;
    const auto payload8_loop_reverse = payload8_loop | std::views::reverse;

    word_t word1, word2, word3;
    pack_indices(index1, index2, index3, index4, index5, index6, index7, index8, word1, word2, word3);

    const auto returned_dbases = determine_returned_dbases(payload1_loop.begin(), payload1_loop.end(), payload2_loop.begin(), payload2_loop.end(), payload3_loop.begin(), payload3_loop.end(), payload4_loop.begin(), payload4_loop.end(), payload5_loop.begin(), payload5_loop.end(), payload6_loop.begin(), payload6_loop.end(), payload7_loop.begin(), payload7_loop.end(), payload8_loop.begin(), payload8_loop.end(), encoding_table1, encoding_table2, encoding_table3, encoding_table4, encoding_table5, encoding_table6, encoding_table7, encoding_table8);
    const auto returned_base_accumulators = determine_returned_base_accumulators(returned_dbases);

    std::vector<std::optional<word_t>> encoded_stream(WORDS_PER_ITERATION * (iterations + 1));
    dword_t returned_digit_accumulator = 0, returned_base_accumulator = returned_base_accumulators[2 * iterations];

    auto payload1_it = payload1_loop_reverse.cbegin();
    auto payload2_it = payload2_loop_reverse.cbegin();
    auto payload3_it = payload3_loop_reverse.cbegin();
    auto payload4_it = payload4_loop_reverse.cbegin();
    auto payload5_it = payload5_loop_reverse.cbegin();
    auto payload6_it = payload6_loop_reverse.cbegin();
    auto payload7_it = payload7_loop_reverse.cbegin();
    auto payload8_it = payload8_loop_reverse.cbegin();

    size_t i = iterations - 1;
    while(payload1_it < payload1_loop_reverse.cend() && payload2_it < payload2_loop_reverse.cend() && payload3_it < payload3_loop_reverse.cend() && payload4_it < payload4_loop_reverse.cend() && payload5_it < payload5_loop_reverse.cend() && payload6_it < payload6_loop_reverse.cend() && payload7_it < payload7_loop_reverse.cend() && payload8_it < payload8_loop_reverse.cend()) {
        encode_quartet(returned_digit_accumulator, returned_base_accumulator, returned_base_accumulators[2 * i + 1], encoded_stream[WORDS_PER_ITERATION * (i + 1) + 2], returned_dbases[2 * i + 1], word3, *payload5_it++, *payload6_it++, *payload7_it++, *payload8_it++, encoding_table5, encoding_table6, encoding_table7, encoding_table8, index5, index6, index7, index8);
        encode_quartet(returned_digit_accumulator, returned_base_accumulator, returned_base_accumulators[2 * i], encoded_stream[WORDS_PER_ITERATION * (i + 1) + 1], returned_dbases[2 * i], word2, *payload1_it++, *payload2_it++, *payload3_it++, *payload4_it++, encoding_table1, encoding_table2, encoding_table3, encoding_table4, index1, index2, index3, index4);
        encoded_stream[WORDS_PER_ITERATION * (i + 1)] = word1;
        pack_indices(index1, index2, index3, index4, index5, index6, index7, index8, word1, word2, word3);
        i--;
    }
    assert(i == -1);
    assert(payload1_it == payload1_loop_reverse.cend() && payload2_it == payload2_loop_reverse.cend() && payload3_it == payload3_loop_reverse.cend() && payload4_it == payload4_loop_reverse.cend() && payload5_it == payload5_loop_reverse.cend() && payload6_it == payload6_loop_reverse.cend() && payload7_it == payload7_loop_reverse.cend() && payload8_it == payload8_loop_reverse.cend());
    encoded_stream[2] = word3;
    encoded_stream[1] = word2;
    encoded_stream[0] = word1;

    assert(returned_digit_accumulator == 0);
    assert(returned_base_accumulator == 1);

    return encoded_stream;
}

#endif // ENCODE_HPP