#include "matrix/random_graphs/watts_strogatz.hpp"
#include <random>
#include <cassert>
#include "../coo.hpp"
#include <execution>


int generate_watts_strogatz_graph(fast_matrix_market::matrix_market_header& header, std::vector<index_t>& coo_row_ind, std::vector<index_t>& coo_col_ind, std::vector<value_t>& coo_val, int K, double beta, value_t value) {
    assert(K % 2 == 0);
    assert(header.nrows == header.ncols);
    assert(header.ncols > K);

    std::cerr << "Generating Watts-Strogatz matrix with " << header.nrows << " rows, " << header.ncols << " cols, K=" << K << " and beta=" << beta << "." << std::endl;
    assert(header.nnz == 0);
    assert(coo_row_ind.empty());
    assert(coo_col_ind.empty());
    assert(coo_val.empty());


    std::vector<coo_entry_t> coo_entries; coo_entries.reserve(header.nrows * K);

    std::random_device rd;  // Will be used to obtain a seed for the random number engine
    std::mt19937 gen(rd()); // Standard mersenne_twister_engine seeded with rd()
    std::uniform_real_distribution<> beta_dis(0.0, 1.0);
    std::uniform_int_distribution<> edge_dis(0, header.ncols - 1);

    // TODO: Avoid multiple edges and self loops
    for (index_t i = 0; i < header.nrows; i++) {
        for (index_t j = 1; j <= K/2; j++) {
            index_t source = i;
            index_t target = (i + j) % header.ncols;
            if (beta_dis(gen) < beta) target = edge_dis(gen);
            coo_entries.push_back(coo_entry_t(source, target, value));
            coo_entries.push_back(coo_entry_t(target, source, value));
        }
    }

    std::cerr << "Sorting entries." << std::endl;

    std::sort(std::execution::par_unseq, coo_entries.begin(), coo_entries.end());

    std::cerr << "Creating COO arrays." << std::endl;

    coo_row_ind.reserve(header.nrows * K);
    coo_col_ind.reserve(header.nrows * K);
    coo_val.reserve(header.nrows * K);

    for (const auto& entry : coo_entries) {
        coo_row_ind.push_back(entry.row);
        coo_col_ind.push_back(entry.col);
        coo_val.push_back(entry.val);
    }

    header.nnz = coo_row_ind.size();

    return 0;
}