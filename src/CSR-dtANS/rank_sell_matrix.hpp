#ifndef RANK_SELL_MATRIX_HPP
#define RANK_SELL_MATRIX_HPP

#include <cstddef>
#include <vector>

#include <fast_matrix_market/fast_matrix_market.hpp>

#include "CSR-dtANS/rank8_matrix.hpp"
#include "CSR-dtANS/rank_sell_matrix.h"

bool rank_sell_slice_size_is_supported(word_t slice_size);

int rank_sell_compute_slice_layout_gpu(
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& row_lengths,
    const word_t slice_size,
    std::vector<index_t>& slice_lengths,
    std::vector<size_t>& slice_slot_offsets
);

int prepare_rank_sell_matrix(
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& row_lengths,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_ind,
    const std::vector<value_t>& coo_val,
    size_t& size,
    std::vector<word_t>& packed_stream,
    std::vector<word_t>& escape_stream,
    std::vector<size_t>& packed_offsets,
    std::vector<size_t>& escape_offsets,
    std::vector<index_t>& slice_lengths,
    std::vector<index_t>& delta_decode_table,
    std::vector<value_t>& value_decode_table,
    word_t pair_bits,
    word_t& delta_bits,
    word_t& value_bits,
    word_t slice_size,
    rank8_compression_stats_t* stats = nullptr
);

int create_rank_sell_matrix(
    rank_sell_spmat_t& rank_sell_mat,
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& row_lengths,
    const std::vector<word_t>& packed_stream,
    const std::vector<word_t>& escape_stream,
    const std::vector<size_t>& packed_offsets,
    const std::vector<size_t>& escape_offsets,
    const std::vector<index_t>& slice_lengths,
    const std::vector<index_t>& delta_decode_table,
    const std::vector<value_t>& value_decode_table,
    word_t pair_bits,
    word_t delta_bits,
    word_t value_bits,
    word_t slice_size
);

int destroy_rank_sell_matrix(rank_sell_spmat_t& rank_sell_mat);

#endif // RANK_SELL_MATRIX_HPP
