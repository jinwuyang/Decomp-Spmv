#ifndef RANK_ROW_DELTA_MATRIX_HPP
#define RANK_ROW_DELTA_MATRIX_HPP

#include <cstddef>
#include <vector>

#include <fast_matrix_market/fast_matrix_market.hpp>

#include "CSR-dtANS/rank8_matrix.hpp"
#include "CSR-dtANS/rank_row_delta_matrix.h"

int prepare_rank_row_delta_matrix(
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_ind,
    const std::vector<value_t>& coo_val,
    size_t& size,
    std::vector<word_t>& stream,
    std::vector<size_t>& offsets,
    std::vector<index_t>& group_nnz,
    std::vector<index_t>& delta_decode_table,
    std::vector<value_t>& value_decode_table,
    word_t pair_bits,
    word_t rows_per_warp,
    word_t& delta_bits,
    word_t& value_bits,
    size_t* escape_bytes = nullptr,
    size_t* delta_escape_bytes = nullptr,
    size_t* value_escape_bytes = nullptr,
    rank8_compression_stats_t* stats = nullptr
);

int create_rank_row_delta_matrix(
    rank_row_delta_spmat_t& rank_row_delta_mat,
    const std::vector<word_t>& stream,
    const std::vector<size_t>& offsets,
    const std::vector<index_t>& group_nnz,
    const std::vector<index_t>& delta_decode_table,
    const std::vector<value_t>& value_decode_table,
    const index_t nrows,
    const word_t pair_bits,
    const word_t delta_bits,
    const word_t value_bits,
    const word_t rows_per_warp
);

int destroy_rank_row_delta_matrix(rank_row_delta_spmat_t& rank_row_delta_mat);

#endif // RANK_ROW_DELTA_MATRIX_HPP
