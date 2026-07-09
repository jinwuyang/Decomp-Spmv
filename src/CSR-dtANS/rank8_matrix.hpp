#ifndef RANK8_MATRIX_HPP
#define RANK8_MATRIX_HPP

#include <cstddef>
#include <string>
#include <vector>

#include <fast_matrix_market/fast_matrix_market.hpp>

#include "CSR-dtANS/rank8_matrix.h"

struct rank8_compression_stats_t {
    std::string selected_config;
    word_t pair_bits = 0;
    word_t delta_bits = 0;
    word_t value_bits = 0;
    size_t escape_bytes = (size_t)-1;
    size_t delta_escape_bytes = (size_t)-1;
    size_t value_escape_bytes = (size_t)-1;
    size_t theoretical_base_words = 0;
    size_t base_words = 0;
    size_t header_warp_ops = 0;
    size_t packed_warp_ops = 0;
    size_t escape_warp_ops = 0;
    size_t delta_escape_warp_ops = 0;
    size_t value_escape_warp_ops = 0;
    size_t pair_slot_ops = 0;
    size_t active_pair_ops = 0;
    size_t x_read_128b_ops = 0;
    size_t shared_table_copy_128b_ops = 0;
    size_t global_table_lookup_128b_ops = 0;
    size_t shared_table_lookup_score = 0;
    size_t selection_score = 0;
    size_t model_score = 0;
};

int prepare_rank8_matrix(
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
    index_t& blocks,
    word_t pair_bits,
    word_t& delta_bits,
    word_t& value_bits,
    std::vector<index_t> permutation = std::vector<index_t>(),
    size_t* escape_bytes = nullptr,
    size_t* delta_escape_bytes = nullptr,
    size_t* value_escape_bytes = nullptr,
    rank8_compression_stats_t* stats = nullptr,
    word_t rows_per_thread = 1
);

int create_rank8_matrix(
    rank8_spmat_t& rank8_mat,
    const std::vector<word_t>& stream,
    const std::vector<size_t>& offsets,
    const std::vector<index_t>& delta_decode_table,
    const std::vector<value_t>& value_decode_table,
    const word_t pair_bits,
    const word_t delta_bits,
    const word_t value_bits,
    const index_t blocks,
    const index_t nrows,
    const word_t rows_per_thread = 1
);

int destroy_rank8_matrix(rank8_spmat_t& rank8_mat);

#endif // RANK8_MATRIX_HPP
