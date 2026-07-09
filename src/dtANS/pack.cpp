#include <cassert>

#include "dtANS/pack.hpp"

#define LOWER_DOZEN_MASK 0x00000FFFU
#define LOWER_QUARTET_SHIFT 12
#define UPPER_QUARTET_SHIFT (LOWER_QUARTET_SHIFT + 4)
#define UPPER_DOZEN_SHIFT (UPPER_QUARTET_SHIFT + 4)
#define PACK_DOZENS_AND_QUARTETS(upper_dozen, lower_dozen, upper_quartet, lower_quartet) ((upper_dozen << UPPER_DOZEN_SHIFT) | (upper_quartet << UPPER_QUARTET_SHIFT) | (lower_quartet << LOWER_QUARTET_SHIFT) | lower_dozen )

#define EXTRACT_QUARTET(index, quartet) ((index >> (4 * quartet)) & 0xF)
#define EXTRACT_LOWER_QUARTET(index) EXTRACT_QUARTET(index, 0)
#define EXTRACT_MIDDLE_QUARTET(index) EXTRACT_QUARTET(index, 1)
#define EXTRACT_UPPER_QUARTET(index) EXTRACT_QUARTET(index, 2)

void pack_indices(word_t index1, word_t index2, word_t index3, word_t index4, word_t index5, word_t index6, word_t index7, word_t index8, word_t& word1, word_t& word2, word_t& word3) {
    assert(((index1 | index2 | index3 | index4 | index5 | index6 | index7 | index8) & ~LOWER_DOZEN_MASK) == 0);

    word1 = PACK_DOZENS_AND_QUARTETS(index1, index2, EXTRACT_UPPER_QUARTET(index8), EXTRACT_UPPER_QUARTET(index7));
    word2 = PACK_DOZENS_AND_QUARTETS(index3, index4, EXTRACT_LOWER_QUARTET(index8), EXTRACT_LOWER_QUARTET(index7));
    word3 = PACK_DOZENS_AND_QUARTETS(index5, index6, EXTRACT_MIDDLE_QUARTET(index7), EXTRACT_MIDDLE_QUARTET(index8));
}