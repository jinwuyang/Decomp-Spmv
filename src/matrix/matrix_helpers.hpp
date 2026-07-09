#ifndef MATRIX_HELPERS_HPP
#define MATRIX_HELPERS_HPP

#include <vector>

#include <fast_matrix_market/fast_matrix_market.hpp>

#include "configuration.h"
#include "data_structures/distribution.hpp"

int compress_row_indices(const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& coo_row_ind, std::vector<index_t>& row_lengths, std::vector<size_t>& csr_row_ptr);

int delta_encode_columns(const fast_matrix_market::matrix_market_header& header, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, std::vector<index_t>& coo_col_delta_ind);

int determine_permutation(const std::vector<index_t>& row_lengths, std::vector<index_t>& permutation);

int compare_vectors(const std::vector<value_t>& res_a, const std::vector<value_t>& res_b, bool& res, value_t threshold = 1e-2);

#endif // MATRIX_HELPERS_HPP