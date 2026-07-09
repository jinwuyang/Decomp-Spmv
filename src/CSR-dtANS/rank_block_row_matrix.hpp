#ifndef RANK_BLOCK_ROW_MATRIX_HPP
#define RANK_BLOCK_ROW_MATRIX_HPP

#include <cstddef>
#include <vector>

#include <fast_matrix_market/fast_matrix_market.hpp>

#include "CSR-dtANS/rank8_matrix.hpp"
#include "CSR-dtANS/rank_block_row_matrix.h"

int prepare_rank_block_row_matrix(
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& row_lengths,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_ind,
    const std::vector<value_t>& coo_val,
    size_t& size,
    std::vector<word_t>& stream,
    std::vector<size_t>& offsets,
    std::vector<index_t>& delta_decode_table,
    std::vector<value_t>& value_decode_table,
    word_t pair_bits,
    word_t& delta_bits,
    word_t& value_bits,
    size_t* escape_bytes = nullptr,
    size_t* delta_escape_bytes = nullptr,
    size_t* value_escape_bytes = nullptr,
    rank8_compression_stats_t* stats = nullptr
);

int create_rank_block_row_matrix(
    rank_block_row_spmat_t& mat,
    const std::vector<word_t>& stream,
    const std::vector<size_t>& offsets,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& delta_decode_table,
    const std::vector<value_t>& value_decode_table,
    index_t nrows,
    word_t pair_bits,
    word_t delta_bits,
    word_t value_bits
);

int destroy_rank_block_row_matrix(rank_block_row_spmat_t& mat);

#endif // RANK_BLOCK_ROW_MATRIX_HPP
