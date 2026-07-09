#include "matrix/random_graphs/erdos_renyi.hpp"
#include <cassert>
#include <random>
#include "../coo.hpp"
#include <execution>

int generate_erdos_renyi_graph(fast_matrix_market::matrix_market_header& header, std::vector<index_t>& coo_row_ind, std::vector<index_t>& coo_col_ind, std::vector<value_t>& coo_val, double p, value_t value){
    assert(header.nrows == header.ncols);

    std::cerr << "Generating Erdos Reni matrix with " << header.nrows << " rows, " << header.ncols << " cols and probability " << p << "." << std::endl;
    assert(header.nnz == 0);
    assert(coo_row_ind.empty());
    assert(coo_col_ind.empty());
    assert(coo_val.empty());

    std::cerr << "Creating COO arrays." << std::endl;

    size_t E_nnz = ceil(header.nrows * header.ncols * p);

    std::vector<coo_entry_t> coo_entries; coo_entries. reserve(2 * E_nnz);

    std::random_device rd;  // Will be used to obtain a seed for the random number engine
    std::mt19937 gen(rd()); // Standard mersenne_twister_engine seeded with rd()
    std::uniform_real_distribution<> dis(0.0, 1.0);

    for (index_t i = 0; i < header.nrows; i++) {
        for (index_t j = 0; j < i; j++) { // Off-diagonal
            if (dis(gen) < p) {
                coo_entries.push_back(coo_entry_t(i, j, value));
                coo_entries.push_back(coo_entry_t(j, i, value));
            }
        }
        if (dis(gen) < p) { // Diagonal
            coo_entries.push_back(coo_entry_t(i, i, value));
        }
    }

    std::cerr << "Sorting entries." << std::endl;

    std::sort(std::execution::par_unseq, coo_entries.begin(), coo_entries.end());

    coo_row_ind.reserve(coo_entries.size());
    coo_col_ind.reserve(coo_entries.size());
    coo_val.reserve(coo_entries.size());

    for (size_t i = 0; i < coo_entries.size(); i++) {
        coo_row_ind.push_back(coo_entries[i].row);
        coo_col_ind.push_back(coo_entries[i].col);
        coo_val.push_back(coo_entries[i].val);
    }

    header.nnz = coo_row_ind.size();

    return 0;
}