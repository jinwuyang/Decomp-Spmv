#include "CSR-dtANS/rank_row_delta_matrix.hpp"
#include "CSR-dtANS/simple_csr_matrix.hpp"
#include "CSR-dtANS/kernel/rank_row_delta_kernel_MV.hpp"
#include "CSR-dtANS/kernel/simple_csr_kernel_MV.hpp"
#include "return_codes.h"

#if CSR_DTANS_CORE_ALGORITHMS_ONLY

int prepare_simple_csr_matrix(
    const fast_matrix_market::matrix_market_header&,
    const std::vector<size_t>&,
    const std::vector<index_t>&,
    const std::vector<value_t>&,
    size_t&,
    std::vector<index_t>&
) {
    return RETURN_ERROR;
}

int create_simple_csr_matrix(
    simple_csr_spmat_t&,
    const std::vector<index_t>&,
    const std::vector<index_t>&,
    const std::vector<value_t>&
) {
    return RETURN_ERROR;
}

int destroy_simple_csr_matrix(simple_csr_spmat_t&) {
    return RETURN_SUCCESS;
}

int simple_csr_row_spmat_vec_mul_kernel_benchmark(
    const simple_csr_spmat_t&,
    const value_t*,
    value_t*,
    value_t*,
    const size_t,
    double&,
    word_t
) {
    return RETURN_ERROR;
}

int simple_csr_fixed_spmat_vec_mul_kernel_benchmark(
    const simple_csr_spmat_t&,
    const value_t*,
    value_t*,
    value_t*,
    const size_t,
    double&,
    index_t,
    word_t
) {
    return RETURN_ERROR;
}

int prepare_rank_row_delta_matrix(
    const fast_matrix_market::matrix_market_header&,
    const std::vector<size_t>&,
    const std::vector<index_t>&,
    const std::vector<value_t>&,
    size_t&,
    std::vector<word_t>&,
    std::vector<size_t>&,
    std::vector<index_t>&,
    std::vector<index_t>&,
    std::vector<value_t>&,
    word_t,
    word_t,
    word_t&,
    word_t&,
    size_t*,
    size_t*,
    size_t*,
    rank8_compression_stats_t*
) {
    return RETURN_ERROR;
}

int create_rank_row_delta_matrix(
    rank_row_delta_spmat_t&,
    const std::vector<word_t>&,
    const std::vector<size_t>&,
    const std::vector<index_t>&,
    const std::vector<index_t>&,
    const std::vector<value_t>&,
    const index_t,
    const word_t,
    const word_t,
    const word_t,
    const word_t
) {
    return RETURN_ERROR;
}

int destroy_rank_row_delta_matrix(rank_row_delta_spmat_t&) {
    return RETURN_SUCCESS;
}

int rank_row_delta_spmat_vec_mul_kernel_benchmark(
    const rank_row_delta_spmat_t&,
    const value_t*,
    value_t*,
    value_t*,
    const size_t,
    double&,
    word_t
) {
    return RETURN_ERROR;
}

#endif
