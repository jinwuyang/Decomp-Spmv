#ifndef MATRIX_MARKET_HPP
#define MATRIX_MARKET_HPP

#include <vector>

#include <fast_matrix_market/fast_matrix_market.hpp>

#include "configuration.h"

int read_matrix_market(const char* filename, fast_matrix_market::matrix_market_header& header, std::vector<index_t>& coo_row_ind, std::vector<index_t>& coo_col_ind, std::vector<value_t>& coo_val, std::vector<index_t>& row_lengths, std::vector<size_t>& csr_row_ptr, size_t& num_nonzeros);

#endif // MATRIX_MARKET_HPP