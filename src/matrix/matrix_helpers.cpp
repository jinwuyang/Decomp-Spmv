#include <cassert>
#include <vector>
#include <numeric>

#include <fast_matrix_market/fast_matrix_market.hpp>

#include "matrix/matrix_helpers.hpp"
#include "configuration.h"
#include "data_structures/distribution.hpp"
#include "check.hpp"
#include <execution>
#include "CSR-dtANS/dtANS_matrix.h"

int compress_row_indices(const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& coo_row_ind, std::vector<index_t>& row_lengths, std::vector<size_t>& csr_row_ptr) {
    assert(row_lengths.size() == 0);
    assert(csr_row_ptr.size() == 0);

    row_lengths.reserve(header.nrows);
    csr_row_ptr.reserve(header.nrows + 1);
    csr_row_ptr.push_back(0);
    size_t pos = 0;
    for (long row = 0; row < header.nrows; row++) {
        index_t row_length = 0;
        while (pos < coo_row_ind.size() && coo_row_ind[pos] == row) {
            pos++;
            row_length++;
        }
        row_lengths.push_back(row_length);
        csr_row_ptr.push_back(pos);
    }
    assert(pos == coo_row_ind.size());
    assert(row_lengths.size() == header.nrows);
    assert(csr_row_ptr.size() == header.nrows + 1);

    return 0;
}

int delta_encode_columns(const fast_matrix_market::matrix_market_header& header, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, std::vector<index_t>& coo_col_delta_ind) {
    assert(coo_col_delta_ind.size() == 0);
    assert(csr_row_ptr.size() == header.nrows + 1);
    assert(coo_col_ind.size() == csr_row_ptr.back());

    coo_col_delta_ind.resize(coo_col_ind.size());

    for (index_t i = 0; i < header.nrows; i++) {
        if (csr_row_ptr[i] != csr_row_ptr[i+1]) { // Only encode if there are non-zeros in the row
            std::adjacent_difference(coo_col_ind.begin() + csr_row_ptr[i], coo_col_ind.begin() + csr_row_ptr[i + 1], coo_col_delta_ind.begin() + csr_row_ptr[i]);
            coo_col_delta_ind[csr_row_ptr[i]] += 1; // Add 1 to the first element to avoid zero
        }
    }

    return 0;
}

int remove_empty_rows(fast_matrix_market::matrix_market_header& header, std::vector<index_t>& coo_row_ind) {
    auto it = coo_row_ind.begin();
    index_t new_row = -1;
    for (index_t old_row = 0; old_row < header.nrows; old_row++) {
        if (it < coo_row_ind.end() && *it == old_row) new_row++;
        while (it < coo_row_ind.end() && *it == old_row) *it++ = new_row;
        assert(it == coo_row_ind.end() || *it > old_row);
    }
    new_row++;

    std::cerr << "Removed " << header.nrows - new_row << " empty rows." << std::endl;
    header.nrows = new_row;

    return 0;
}

int determine_permutation(const std::vector<index_t>& row_lengths, std::vector<index_t>& permutation) {
    assert(permutation.size() == 0);

    permutation.resize(row_lengths.size());
    std::iota(permutation.begin(), permutation.end(), 0);

    std::sort(std::execution::par_unseq, permutation.begin(), permutation.end(), [&row_lengths](index_t a, index_t b) {
        return row_lengths[a] > row_lengths[b];
    });

    index_t warps = ceil(permutation.size() / 32.0);
    size_t blocks = (warps + BLOCK_SIZE_WARPS - 1) / BLOCK_SIZE_WARPS;
    std::vector<size_t> warp_lengths(warps);
    for (int warp = 0; warp < warps; warp++) {
        warp_lengths[warp] = 0;
        for (int i = warp * 32; i < std::min((warp + 1) * 32, (int)permutation.size()); i++) {
            warp_lengths[warp] += row_lengths[permutation[i]];
        }
    }
    std::vector<std::pair<std::vector<index_t>, size_t>> block_work; block_work.resize(blocks);

    for (int i = 0; i * blocks < warps; i++) {
        std::sort(std::execution::par_unseq, block_work.begin(), block_work.end(), [&warp_lengths](const std::pair<std::vector<index_t>, size_t>& a, const std::pair<std::vector<index_t>, size_t>& b) {
            return a.second < b.second;
        });
        for (int j = 0; j < blocks; j++) {
            if (i * blocks + j >= warps) break;
            block_work[j].first.push_back(i * blocks + j);
            block_work[j].second += warp_lengths[i * blocks + j];
        }
    }

    std::vector<index_t> new_permutation;
    for (int i = 0; i < blocks; i++) {
        for (int j = 0; j < block_work[i].first.size(); j++) {
            new_permutation.insert(new_permutation.end(), permutation.begin() + block_work[i].first[j] * 32, permutation.begin() + std::min((block_work[i].first[j] + 1) * 32, (index_t)permutation.size()));
        }
    }

    assert(new_permutation.size() == permutation.size());
    permutation = new_permutation;

    return 0;
}

int compare_vectors(const std::vector<value_t>& res_a, const std::vector<value_t>& res_b, bool& res, value_t threshold) {
    assert(res_a.size() == res_b.size());

    for (long i = 0; i < res_b.size(); i++) {
        value_t diff = std::abs(res_a[i] - res_b[i]);
        if (diff > threshold && diff / std::max(std::abs(res_a[i]), std::abs(res_b[i])) > threshold) {
            std::cerr << "Vectors differ at index " << i << ": " << res_a[i] << " != " << res_b[i] << std::endl;
            res = false;;
            return 0;
        }
    }

    res = true;
    return 0;
}