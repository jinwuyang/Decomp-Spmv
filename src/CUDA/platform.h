#ifndef PLATFORM_H
#define PLATFORM_H

#include <cstdint>

#define WARP_SIZE 32

typedef uint32_t word_t;
#define WORD_T_MAX UINT32_MAX
typedef uint64_t dword_t;

typedef uint32_t thread_mask_t;
#define ALL_THREADS_MASK UINT32_MAX

#endif // PLATFORM_H