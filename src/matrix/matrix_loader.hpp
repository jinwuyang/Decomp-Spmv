#ifndef MATRIX_LOADER_HPP
#define MATRIX_LOADER_HPP

#include <string>

#include <fast_matrix_market/fast_matrix_market.hpp>

#include "configuration.h"

int load_matrix(const std::string descriptor, fast_matrix_market::matrix_market_header& header, std::vector<index_t>& coo_row_ind, std::vector<index_t>& coo_col_ind, std::vector<value_t>& coo_val, std::vector<index_t>& row_lengths, std::vector<size_t>& csr_row_ptr, size_t& num_nonzeros);

#endif // MATRIX_LOADER_HPP