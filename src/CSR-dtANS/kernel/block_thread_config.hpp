#ifndef BLOCK_THREAD_CONFIG_HPP
#define BLOCK_THREAD_CONFIG_HPP

#include <cstddef>
#include <cstdlib>

#include "CSR-dtANS/dtANS_matrix.h"
#include "return_codes.h"

inline bool csr_dtans_block_threads_is_valid(const word_t block_threads) {
    return block_threads == 0
        || (block_threads >= WARP_SIZE
            && block_threads <= BLOCK_SIZE_THREADS
            && block_threads % WARP_SIZE == 0
            && (block_threads & (block_threads - 1)) == 0);
}

inline word_t csr_dtans_default_block_threads(
    const word_t requested_block_threads,
    const char* const env_name,
    const word_t fallback_threads
) {
    if (requested_block_threads != 0) return requested_block_threads;

    const char* env_value = std::getenv(env_name);
    if (!env_value || env_value[0] == '\0') {
        env_value = std::getenv("CSR_DTANS_BLOCK_THREADS");
    }
    if (!env_value || env_value[0] == '\0') return fallback_threads;

    char* end = nullptr;
    const unsigned long parsed = std::strtoul(env_value, &end, 10);
    if (end == env_value) return fallback_threads;

    const word_t parsed_threads = (word_t)parsed;
    return csr_dtans_block_threads_is_valid(parsed_threads) && parsed_threads != 0
        ? parsed_threads
        : fallback_threads;
}

inline size_t csr_dtans_blocks_for_items(const size_t items, const word_t block_threads) {
    return (items + block_threads - 1) / block_threads;
}

inline size_t csr_dtans_blocks_for_warps(const size_t warps, const word_t block_threads) {
    const word_t block_warps = block_threads / WARP_SIZE;
    return (warps + block_warps - 1) / block_warps;
}

#define CSR_DTANS_DISPATCH_BLOCK_THREADS(block_threads, case_macro, ...) \
    do { \
        switch (block_threads) { \
            case 32: case_macro(__VA_ARGS__, 32); break; \
            case 64: case_macro(__VA_ARGS__, 64); break; \
            case 128: case_macro(__VA_ARGS__, 128); break; \
            case 256: case_macro(__VA_ARGS__, 256); break; \
            case 512: case_macro(__VA_ARGS__, 512); break; \
            case 1024: case_macro(__VA_ARGS__, 1024); break; \
            default: return RETURN_ERROR; \
        } \
    } while (false)

#endif // BLOCK_THREAD_CONFIG_HPP
