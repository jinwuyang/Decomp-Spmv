#ifndef ERDOS_RENYI_HPP
#define ERDOS_RENYI_HPP

#include <vector>

#include <fast_matrix_market/fast_matrix_market.hpp>

#include "configuration.h"

int generate_erdos_renyi_graph(fast_matrix_market::matrix_market_header& header, std::vector<index_t>& coo_row_ind, std::vector<index_t>& coo_col_ind, std::vector<value_t>& coo_val, double p, value_t value);

#endif // ERDOS_RENYI_HPP