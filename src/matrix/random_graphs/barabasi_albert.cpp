#include "matrix/random_graphs/barabasi_albert.hpp"
#include "data_structures/distribution.hpp"

#include <iostream>
#include <random>
#include <cassert>


int generate_barabasi_albert_graph(fast_matrix_market::matrix_market_header& header, std::vector<index_t>& coo_row_ind, std::vector<index_t>& coo_col_ind, std::vector<value_t>& coo_val, index_t m0, index_t m, value_t value) {
    assert(header.nrows == header.ncols);

    std::cerr << "Generating Barabasi Albert matrix with " << header.nrows << " rows, " << header.ncols << " cols and m0/m " << m0 << "/" << m << "." << std::endl;
    assert(header.nnz == 0);
    assert(m0 >= m);
    assert(coo_row_ind.empty());
    assert(coo_col_ind.empty());
    assert(coo_val.empty());

    std::cerr << "Creating COO arrays." << std::endl;

    header.nnz = std::max(0L, header.nrows - m0) * m;
    coo_row_ind.reserve(header.nnz);
    coo_col_ind.reserve(header.nnz);
    coo_val = std::vector<value_t>(header.nnz, value);

    std::random_device rd;  // Will be used to obtain a seed for the random number engine
    std::mt19937 gen(rd()); // Standard mersenne_twister_engine seeded with rd()
    Distribution<index_t> degrees;
    if (m0 < header.nrows) {
        Distribution<index_t> equal_distribution;
        for (index_t i = 0; i < m0; i++) {
            equal_distribution.set(i, 1);
        }
        for (index_t j = 0; j < m; j++) {
            index_t neighbor = equal_distribution.draw(gen);
            equal_distribution.set(neighbor, 0);
            coo_row_ind.push_back(m0);
            coo_col_ind.push_back(neighbor);
            degrees.set(neighbor, degrees[neighbor] + 1);
        }
        degrees.set(m0, m);
        std::sort(coo_col_ind.begin(), coo_col_ind.end());
    }

    for (index_t i = m0 + 1; i < header.nrows; i++) {
        auto old_end = coo_col_ind.end();
        Distribution<index_t> remaining_degrees = degrees;
        for (index_t j = 0; j < m; j++) {
            index_t neighbor = remaining_degrees.draw(gen);

            coo_row_ind.push_back(i);
            coo_col_ind.push_back(neighbor);

            remaining_degrees.set(neighbor, 0);
            degrees.set(neighbor, degrees[neighbor] + 1);
        }
        degrees.set(i, m);
        std::sort(old_end, coo_col_ind.end());
        //asm("vzeroupper"); // Seems to break the code here (but make it faster -march=native in the Makefile worked)! https://stackoverflow.com/questions/42358211/adding-a-print-statement-speeds-up-code-by-an-order-of-magnitude
    }

    return 0;
}