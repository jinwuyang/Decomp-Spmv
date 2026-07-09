#ifndef KLEMM_EGUILUZ_HPP
#define KLEMM_EGUILUZ_HPP

#include <vector>

#include <fast_matrix_market/fast_matrix_market.hpp>

#include "configuration.h"

int generate_klemm_eguiluz_graph(fast_matrix_market::matrix_market_header& header, std::vector<index_t>& coo_row_ind, std::vector<index_t>& coo_col_ind, std::vector<value_t>& coo_val, index_t m, double a, value_t value);

#endif // KLEMM_EGUILUZ_HPP