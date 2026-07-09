#ifndef BARABASI_ALBERT_HPP
#define BARABASI_ALBERT_HPP

#include <vector>

#include <fast_matrix_market/fast_matrix_market.hpp>

#include "configuration.h"

int generate_barabasi_albert_graph(fast_matrix_market::matrix_market_header& header, std::vector<index_t>& coo_row_ind, std::vector<index_t>& coo_col_ind, std::vector<value_t>& coo_val, index_t m0, index_t m, value_t value);

#endif // BARABASI_ALBERT_HPP