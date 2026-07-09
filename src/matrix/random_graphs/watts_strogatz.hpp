#ifndef WATTS_STROGATZ_HPP
#define WATTS_STROGATZ_HPP

#include <vector>

#include <fast_matrix_market/fast_matrix_market.hpp>

#include "configuration.h"

int generate_watts_strogatz_graph(fast_matrix_market::matrix_market_header& header, std::vector<index_t>& coo_row_ind, std::vector<index_t>& coo_col_ind, std::vector<value_t>& coo_val, int K, double beta, value_t value);

#endif // WATTS_STROGATZ_HPP