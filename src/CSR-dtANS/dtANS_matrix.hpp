#ifndef DTANS_MATRIX_HPP
#define DTANS_MATRIX_HPP

#include <fast_matrix_market/fast_matrix_market.hpp>

#include "CSR-dtANS/dtANS_matrix.h"

#include "dtANS/encoding_table.hpp"

int prepare_dtANS_matrix(const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& row_lengths, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, size_t& size, std::vector<word_t>& stream, std::vector<size_t>& offsets, decoding_table_t<decoding_table_digit_base_payload_entry_t>& delta_digit_base_payload_table, decoding_table_t<decoding_table_digit_base_entry_t>& value_digit_base_table, decoding_table_t<value_t>& value_payload_table, word_t& delta_escape, word_t& value_escape, index_t& blocks, std::vector<index_t> permutation = std::vector<index_t>());
int create_dtANS_matrix(dtANS_spmat_t& dtANS_mat, const std::vector<word_t>& stream, const std::vector<size_t>& offsets, const decoding_table_t<decoding_table_digit_base_payload_entry_t>& delta_digit_base_payload_table, const decoding_table_t<decoding_table_digit_base_entry_t>& value_digit_base_table, const decoding_table_t<value_t>& value_payload_table, const word_t delta_escape, const word_t value_escape, const index_t blocks);
int destroy_dtANS_matrix(dtANS_spmat_t& dtANS_mat);

#endif // DTANS_MATRIX_HPP