#include "matrix/random_graphs/klemm_eguiluz.hpp"
#include "data_structures/distribution.hpp"

#include <iostream>
#include <random>
#include <cassert>
#include <unordered_map>


int generate_klemm_eguiluz_graph(fast_matrix_market::matrix_market_header& header, std::vector<index_t>& coo_row_ind, std::vector<index_t>& coo_col_ind, std::vector<value_t>& coo_val, index_t m, double a, value_t value) {
    assert(header.nrows == header.ncols);

    std::cerr << "Generating Klemm Eguiluz matrix with " << header.nrows << " rows, " << header.ncols << " cols and m/a " << m << "/" << a << "." << std::endl;
    assert(header.nnz == 0);
    assert(coo_row_ind.empty());
    assert(coo_col_ind.empty());
    assert(coo_val.empty());
    m = std::min(m, (index_t)header.nrows);

    std::cerr << "Creating COO arrays." << std::endl;

    header.nnz = m * (m - 1) + m * (header.nrows - m);
    coo_row_ind.reserve(header.nnz);
    coo_col_ind.reserve(header.nnz);
    coo_val = std::vector<value_t>(header.nnz, value);

    double total_probability = 0;
    std::unordered_map<index_t, double> active_nodes;
    std::random_device rd;  // Will be used to obtain a seed for the random number engine
    std::mt19937 gen(rd()); // Standard mersenne_twister_engine seeded with rd()
    std::uniform_real_distribution<> dis(0.0, 1.0);
    for (index_t i = 0; i < m; i++) {
        active_nodes[i] = m + a - 1;
        total_probability += 1.0 / active_nodes[i];
        for (index_t j = 0; j < m; j++) {
            if (i != j) {
                coo_row_ind.push_back(i);
                coo_col_ind.push_back(j);
            }
        }
    }

    Distribution<index_t> degrees;
    for (index_t i = m; i < header.nrows; i++) {
        auto old_end = coo_col_ind.end();
        for (auto& [j, degree] : active_nodes) {
            coo_row_ind.push_back(i);
            coo_col_ind.push_back(j);
            total_probability -= 1.0 / degree;
            degree += 1;
            total_probability += 1.0 / degree;
        }
        std::sort(old_end, coo_col_ind.end());
        active_nodes[i] = a;
        total_probability += 1.0 / active_nodes[i];
        double remaining_probability = total_probability;
        for (auto [j, degree] : active_nodes) {
            if (dis(gen) * remaining_probability * degree < 1.0) {
                degrees.set(degree, degrees[degree] + 1);
                remaining_probability = 0;
                active_nodes.erase(j);
                total_probability -= 1.0 / degree;
                break;
            }
            remaining_probability -= 1.0 / degree;
            assert(remaining_probability >= 0);
        }
        assert(remaining_probability == 0);
    }


    for (auto [i, degree] : active_nodes) {
        degrees.set(degree, degrees[degree] + 1);
    }

    return 0;
}