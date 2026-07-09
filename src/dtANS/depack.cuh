#ifndef DEPACK_CUH
#define DEPACK_CUH

#include "CUDA/platform.h"

#define LOWER_DOZEN_MASK 0x00000FFFU
#define LOWER_DOZEN(word) (word & LOWER_DOZEN_MASK)

#define UPPER_DOZEN_SHIFT 20
#define UPPER_DOZEN(word) (word >> UPPER_DOZEN_SHIFT)

#define CENTER_EIGHT_TO_BORDER_OF_DOZENS_PERMUTATOR 0x1526U
#define CENTER_EIGHT_TO_BORDER_OF_DOZENS(word1, word2) __byte_perm(word1, word2, CENTER_EIGHT_TO_BORDER_OF_DOZENS_PERMUTATOR)

#define CENTER_EIGHT_TO_CENTER_OF_DOZENS_PERMUTATOR 0x2001U
#define CENTER_EIGHT_TO_CENTER_OF_DOZENS(word) __byte_perm(word, word, CENTER_EIGHT_TO_CENTER_OF_DOZENS_PERMUTATOR)

#define BLEND_DOZENS_MASK 0xF0F00F0FU
#define BLEND_DOZENS(borders, centers, destination) asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(destination) : "r"(borders), "r"(centers), "r"(BLEND_DOZENS_MASK))

__device__ inline void depack_words(word_t word1, word_t word2, word_t word3, word_t& index1, word_t& index2, word_t& index3, word_t& index4, word_t& index5, word_t& index6, word_t& index7, word_t& index8) {
    word_t word4;
    BLEND_DOZENS(CENTER_EIGHT_TO_BORDER_OF_DOZENS(word1, word2), CENTER_EIGHT_TO_CENTER_OF_DOZENS(word3), word4);
    index1 = UPPER_DOZEN(word1);
    index2 = LOWER_DOZEN(word1);
    index3 = UPPER_DOZEN(word2);
    index4 = LOWER_DOZEN(word2);
    index5 = UPPER_DOZEN(word3);
    index6 = LOWER_DOZEN(word3);
    index7 = UPPER_DOZEN(word4);
    index8 = LOWER_DOZEN(word4);
}

#endif // DEPACK_CUH