#include "dtANS/encode.hpp"

std::vector<word_t> determine_returned_base_accumulators(const std::vector<word_t> returned_dbases) {
    std::vector<word_t> returned_base_accumulators; returned_base_accumulators.reserve(returned_dbases.size() + 1);
    dword_t returned_base_accumulator = 1;
    returned_base_accumulators.push_back((word_t)returned_base_accumulator);
    for (const word_t& dbase : returned_dbases) {
        returned_base_accumulator *= ((dword_t)dbase) + 1;
        if (returned_base_accumulator >= WORD_T_MAX) returned_base_accumulator >>= 8 * sizeof(word_t);
        assert(returned_base_accumulator < WORD_T_MAX);
        assert(returned_base_accumulator > 0);
        returned_base_accumulators.push_back((word_t)returned_base_accumulator);
    }
    return returned_base_accumulators;
}