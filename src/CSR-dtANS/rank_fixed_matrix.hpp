#ifndef RANK_FIXED_MATRIX_HPP
#define RANK_FIXED_MATRIX_HPP

#include <cstddef>
#include <vector>

#include <fast_matrix_market/fast_matrix_market.hpp>

#include "CSR-dtANS/rank8_matrix.hpp"
#include "CSR-dtANS/rank_fixed_matrix.h"

int prepare_rank_fixed_matrix(
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& row_lengths,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_ind,
    const std::vector<value_t>& coo_val,
    size_t& size,
    std::vector<word_t>& stream,
    std::vector<size_t>& offsets,
    std::vector<index_t>& warp_start_rows,
    std::vector<index_t>& delta_decode_table,
    std::vector<value_t>& value_decode_table,
    word_t pair_bits,
    word_t chunk_words,
    word_t& delta_bits,
    word_t& value_bits,
    size_t* escape_bytes = nullptr,
    size_t* delta_escape_bytes = nullptr,
    size_t* value_escape_bytes = nullptr,
    rank8_compression_stats_t* stats = nullptr
);

int create_rank_fixed_matrix(
    rank_fixed_spmat_t& rank_fixed_mat,
    const std::vector<word_t>& stream,
    const std::vector<size_t>& offsets,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& warp_start_rows,
    const std::vector<index_t>& delta_decode_table,
    const std::vector<value_t>& value_decode_table,
    const index_t nrows,
    const word_t pair_bits,
    const word_t delta_bits,
    const word_t value_bits,
    const word_t chunk_words
);

int destroy_rank_fixed_matrix(rank_fixed_spmat_t& rank_fixed_mat);

#endif // RANK_FIXED_MATRIX_HPP
