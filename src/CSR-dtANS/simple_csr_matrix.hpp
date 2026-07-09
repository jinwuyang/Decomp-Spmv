#ifndef SIMPLE_CSR_MATRIX_HPP
#define SIMPLE_CSR_MATRIX_HPP

#include <cstddef>
#include <vector>

#include <fast_matrix_market/fast_matrix_market.hpp>

#include "CSR-dtANS/simple_csr_matrix.h"

int prepare_simple_csr_matrix(
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_ind,
    const std::vector<value_t>& coo_val,
    size_t& size,
    std::vector<index_t>& csr_row_ptr_trunc
);

int create_simple_csr_matrix(
    simple_csr_spmat_t& simple_csr_mat,
    const std::vector<index_t>& csr_row_ptr_trunc,
    const std::vector<index_t>& coo_col_ind,
    const std::vector<value_t>& coo_val
);

int destroy_simple_csr_matrix(simple_csr_spmat_t& simple_csr_mat);

#endif // SIMPLE_CSR_MATRIX_HPP
