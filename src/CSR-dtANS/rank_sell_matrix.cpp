#include <algorithm>
#include <cassert>
#include <execution>
#include <iostream>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <vector>

#include "CSR-dtANS/rank_sell_matrix.hpp"
#include "CUDA/cuda_helpers.hpp"
#include "check.hpp"
#include "data_structures/counting_iterator.hpp"
#include "matrix/matrix_helpers.hpp"
#include "return_codes.h"
#include "timing_context.hpp"
#include "utils.h"

namespace {

template <typename payload_t>
struct sell_ranked_payload_t {
    payload_t payload;
    size_t frequency;
};

template <typename payload_t>
using sell_rank_map_t = std::unordered_map<payload_t, word_t>;

size_t sell_rank_ceil_div(const size_t value, const size_t divisor) {
    return (value + divisor - 1) / divisor;
}

word_t sell_rank_pairs_per_word(const word_t pair_bits) {
    assert(pair_bits > 0);
    assert(8 * sizeof(word_t) % pair_bits == 0);
    return 8 * sizeof(word_t) / pair_bits;
}

uint64_t sell_rank_max_rank(const word_t bits) {
    assert(bits <= 8 * sizeof(word_t));
    return bits == 8 * sizeof(word_t) ? WORD_T_MAX : ((1ULL << bits) - 1);
}

word_t sell_rank_bits_mask(const word_t bits) {
    assert(bits <= 8 * sizeof(word_t));
    return bits == 8 * sizeof(word_t) ? WORD_T_MAX : ((1U << bits) - 1);
}

bool sell_rank_pair_bits_is_supported(const word_t pair_bits) {
    return pair_bits == 0 || pair_bits == 1 || pair_bits == 2 || pair_bits == 4
        || pair_bits == 8 || pair_bits == 16 || pair_bits == 32;
}

int validate_sell_rank_bits(const word_t pair_bits, const word_t delta_bits, const word_t value_bits) {
    if (!sell_rank_pair_bits_is_supported(pair_bits)) {
        std::cerr << "SELL-RANK requires pair_bits in {0,1,2,4,8,16,32}, got "
                  << pair_bits << std::endl;
        return RETURN_ERROR;
    }
    if (delta_bits > pair_bits || value_bits > pair_bits || delta_bits + value_bits != pair_bits) {
        std::cerr << "SELL-RANK" << pair_bits << " requires m+n=" << pair_bits
                  << ", got m=" << delta_bits << " n=" << value_bits << std::endl;
        return RETURN_ERROR;
    }
    return RETURN_SUCCESS;
}

template <typename payload_t>
std::vector<sell_ranked_payload_t<payload_t>> sell_rank_payloads_by_frequency(
    const std::vector<payload_t>& payloads
) {
    std::unordered_map<payload_t, size_t> frequencies;
    frequencies.reserve(payloads.size());
    for (const payload_t& payload : payloads) {
        frequencies[payload]++;
    }

    std::vector<sell_ranked_payload_t<payload_t>> ranked_payloads;
    ranked_payloads.reserve(frequencies.size());
    for (const auto& [payload, frequency] : frequencies) {
        ranked_payloads.push_back({payload, frequency});
    }

    std::sort(ranked_payloads.begin(), ranked_payloads.end(), [](const auto& a, const auto& b) {
        if (a.frequency != b.frequency) return a.frequency > b.frequency;
        return a.payload < b.payload;
    });
    return ranked_payloads;
}

template <typename payload_t>
size_t sell_rank_covered_payload_count(
    const std::vector<sell_ranked_payload_t<payload_t>>& ranked_payloads,
    const word_t bits
) {
    const size_t table_entries = std::min<uint64_t>(sell_rank_max_rank(bits), ranked_payloads.size());
    size_t covered = 0;
    for (size_t rank = 0; rank < table_entries; rank++) {
        covered += ranked_payloads[rank].frequency;
    }
    return covered;
}

template <typename payload_t>
void build_sell_rank_tables_from_ranking(
    const std::vector<sell_ranked_payload_t<payload_t>>& ranked_payloads,
    const word_t bits,
    std::vector<payload_t>& decode_table,
    sell_rank_map_t<payload_t>& ranks
) {
    const size_t table_entries = std::min<uint64_t>(sell_rank_max_rank(bits), ranked_payloads.size());
    decode_table.assign(table_entries + 1, payload_t());
    ranks.clear();
    if (table_entries == 0) return;

    ranks.reserve(table_entries);
    for (size_t rank = 1; rank <= table_entries; rank++) {
        const payload_t payload = ranked_payloads[rank - 1].payload;
        decode_table[rank] = payload;
        ranks[payload] = (word_t)rank;
    }
}

template <typename payload_t>
word_t sell_rank_lookup_code(
    const sell_rank_map_t<payload_t>& ranks,
    const payload_t payload
) {
    const auto it = ranks.find(payload);
    return it == ranks.end() ? 0 : it->second;
}

size_t count_sell_rank_slice_escape_words(
    const index_t slice,
    const word_t slice_size,
    const std::vector<index_t>& slice_lengths,
    const std::vector<index_t>& row_lengths,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_delta_ind,
    const std::vector<value_t>& coo_val,
    const sell_rank_map_t<index_t>& delta_ranks,
    const sell_rank_map_t<value_t>& value_ranks,
    const word_t pair_bits,
    const word_t delta_bits,
    const word_t value_bits
) {
    const bool delta_has_rank_bits = delta_bits > 0;
    const bool value_has_rank_bits = value_bits > 0;
    size_t escape_words = 0;
    const index_t row_begin = slice * slice_size;
    const index_t slice_length = slice_lengths[slice];

    for (index_t slice_col = 0; slice_col < slice_length; slice_col++) {
        for (word_t lane = 0; lane < slice_size; lane++) {
            const index_t row = row_begin + lane;
            if ((size_t)row >= row_lengths.size() || slice_col >= row_lengths[row]) continue;
            const size_t nnz = csr_row_ptr[row] + slice_col;
            const word_t delta_rank = delta_has_rank_bits
                ? sell_rank_lookup_code(delta_ranks, coo_col_delta_ind[nnz])
                : 0;
            const bool delta_escaped = pair_bits == 0 || !delta_has_rank_bits || delta_rank == 0;
            if (delta_escaped) escape_words++;
        }
        for (word_t value_word = 0; value_word < VALUE_SIZE_WORDS; value_word++) {
            for (word_t lane = 0; lane < slice_size; lane++) {
                const index_t row = row_begin + lane;
                if ((size_t)row >= row_lengths.size() || slice_col >= row_lengths[row]) continue;
                const size_t nnz = csr_row_ptr[row] + slice_col;
                const word_t value_rank = value_has_rank_bits
                    ? sell_rank_lookup_code(value_ranks, coo_val[nnz])
                    : 0;
                const bool value_escaped = pair_bits == 0 || !value_has_rank_bits || value_rank == 0;
                if (value_escaped) escape_words++;
            }
        }
    }
    return escape_words;
}

void fill_sell_rank_slice(
    const index_t slice,
    const word_t slice_size,
    const std::vector<index_t>& slice_lengths,
    const std::vector<size_t>& packed_offsets,
    const std::vector<size_t>& escape_offsets,
    const std::vector<index_t>& row_lengths,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_delta_ind,
    const std::vector<value_t>& coo_val,
    const sell_rank_map_t<index_t>& delta_ranks,
    const sell_rank_map_t<value_t>& value_ranks,
    const word_t pair_bits,
    const word_t delta_bits,
    const word_t value_bits,
    std::vector<word_t>& packed_stream,
    std::vector<word_t>& escape_stream
) {
    const bool has_packed_base = pair_bits != 0;
    const bool delta_has_rank_bits = delta_bits > 0;
    const bool value_has_rank_bits = value_bits > 0;
    const word_t pairs_per_word = has_packed_base ? sell_rank_pairs_per_word(pair_bits) : 1;
    const word_t value_mask = value_has_rank_bits ? sell_rank_bits_mask(value_bits) : 0;
    const index_t row_begin = slice * slice_size;
    const index_t slice_length = slice_lengths[slice];
    const size_t packed_base = packed_offsets[slice];
    size_t escape_pos = escape_offsets[slice];

    for (index_t slice_col = 0; slice_col < slice_length; slice_col++) {
        for (word_t lane = 0; lane < slice_size; lane++) {
            const index_t row = row_begin + lane;
            const bool active = (size_t)row < row_lengths.size() && slice_col < row_lengths[row];
            word_t delta_rank = 0;
            word_t value_rank = 0;
            bool delta_escaped = false;
            bool value_escaped = false;
            if (active) {
                const size_t nnz = csr_row_ptr[row] + slice_col;
                delta_rank = delta_has_rank_bits
                    ? sell_rank_lookup_code(delta_ranks, coo_col_delta_ind[nnz])
                    : 0;
                value_rank = value_has_rank_bits
                    ? sell_rank_lookup_code(value_ranks, coo_val[nnz])
                    : 0;
                delta_escaped = pair_bits == 0 || !delta_has_rank_bits || delta_rank == 0;
                value_escaped = pair_bits == 0 || !value_has_rank_bits || value_rank == 0;
            }

            if (has_packed_base) {
                word_t pair = 0;
                if (active) {
                    pair = value_rank & value_mask;
                    if (delta_has_rank_bits) pair |= delta_rank << value_bits;
                }
                const size_t local_slot = (size_t)slice_col * slice_size + lane;
                const size_t packed_word = packed_base + local_slot / pairs_per_word;
                const word_t pair_id = local_slot % pairs_per_word;
                packed_stream[packed_word] |= pair << (pair_id * pair_bits);
            }

            if (active && delta_escaped) {
                const size_t nnz = csr_row_ptr[row] + slice_col;
                escape_stream[escape_pos++] = coo_col_delta_ind[nnz];
            }
        }

        for (word_t value_word = 0; value_word < VALUE_SIZE_WORDS; value_word++) {
            for (word_t lane = 0; lane < slice_size; lane++) {
                const index_t row = row_begin + lane;
                const bool active = (size_t)row < row_lengths.size() && slice_col < row_lengths[row];
                if (!active) continue;
                const size_t nnz = csr_row_ptr[row] + slice_col;
                const word_t value_rank = value_has_rank_bits
                    ? sell_rank_lookup_code(value_ranks, coo_val[nnz])
                    : 0;
                const bool value_escaped = pair_bits == 0 || !value_has_rank_bits || value_rank == 0;
                if (value_escaped) {
                    const value_word_t value { .value = coo_val[nnz] };
                    escape_stream[escape_pos++] = value.word[value_word];
                }
            }
        }
    }
    assert(escape_pos == escape_offsets[slice + 1]);
}

void tune_sell_rank_bits(
    const std::vector<sell_ranked_payload_t<index_t>>& ranked_deltas,
    const std::vector<sell_ranked_payload_t<value_t>>& ranked_values,
    const std::vector<index_t>& slice_lengths,
    const std::vector<size_t>& slice_slot_offsets,
    const word_t pair_bits,
    const word_t slice_size,
    word_t& delta_bits,
    word_t& value_bits
) {
    size_t best_score = std::numeric_limits<size_t>::max();
    word_t best_delta_bits = 0;
    word_t best_value_bits = pair_bits;
    const size_t sell_slots = slice_slot_offsets.empty() ? 0 : slice_slot_offsets.back();
    const size_t packed_words = pair_bits == 0 ? 0 : sell_rank_ceil_div(sell_slots, sell_rank_pairs_per_word(pair_bits));
    const size_t padded_slots = sell_slots;
    (void)slice_lengths;
    (void)slice_size;
    size_t total_delta_payloads = 0;
    for (const auto& payload : ranked_deltas) total_delta_payloads += payload.frequency;
    size_t total_value_payloads = 0;
    for (const auto& payload : ranked_values) total_value_payloads += payload.frequency;

    for (word_t candidate_delta_bits = 0; candidate_delta_bits <= pair_bits; candidate_delta_bits++) {
        const word_t candidate_value_bits = pair_bits - candidate_delta_bits;
        const size_t covered_deltas = sell_rank_covered_payload_count(ranked_deltas, candidate_delta_bits);
        const size_t covered_values = sell_rank_covered_payload_count(ranked_values, candidate_value_bits);
        const size_t escaped_deltas = total_delta_payloads - covered_deltas;
        const size_t escaped_values = total_value_payloads - covered_values;

        size_t table_score = ((size_t)1 << std::min<word_t>(candidate_delta_bits, 20))
            + ((size_t)1 << std::min<word_t>(candidate_value_bits, 20));
        size_t score = packed_words
            + padded_slots / 32
            + escaped_deltas
            + VALUE_SIZE_WORDS * escaped_values
            + table_score / 64;
        if (score < best_score) {
            best_score = score;
            best_delta_bits = candidate_delta_bits;
            best_value_bits = candidate_value_bits;
        }
    }

    delta_bits = best_delta_bits;
    value_bits = best_value_bits;
    std::cerr << "SELL-RANK" << pair_bits << " auto-tuned m=" << delta_bits
              << " n=" << value_bits
              << " model_score=" << best_score
              << std::endl;
}

} // namespace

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
    rank8_compression_stats_t* stats
) {
    if (!rank_sell_slice_size_is_supported(slice_size)) {
        std::cerr << "SELL-RANK supports slice_size in {1,2,4,8,16,32}, got "
                  << slice_size << std::endl;
        return RETURN_ERROR;
    }
    const bool auto_tune_bits = delta_bits == RANK_AUTO_BITS && value_bits == RANK_AUTO_BITS;
    if (!auto_tune_bits) {
        CHECK_CALL(validate_sell_rank_bits(pair_bits, delta_bits, value_bits));
    } else if (!sell_rank_pair_bits_is_supported(pair_bits)) {
        CHECK_CALL(validate_sell_rank_bits(pair_bits, 0, 0));
    }

    assert(row_lengths.size() == (size_t)header.nrows);
    assert(csr_row_ptr.size() == (size_t)header.nrows + 1);
    assert(coo_col_ind.size() == coo_val.size());

    std::vector<size_t> slice_slot_offsets;
    {
        TimingContext timing("Computing SELL-RANK slice layout on GPU");
        CHECK_CALL(rank_sell_compute_slice_layout_gpu(header, row_lengths, slice_size, slice_lengths, slice_slot_offsets));
    }

    std::vector<index_t> coo_col_delta_ind;
    {
        TimingContext timing("Delta encoding columns for SELL-RANK");
        CHECK_CALL(delta_encode_columns(header, csr_row_ptr, coo_col_ind, coo_col_delta_ind));
    }

    std::vector<sell_ranked_payload_t<index_t>> ranked_deltas;
    {
        TimingContext timing("Ranking SELL-RANK deltas");
        ranked_deltas = sell_rank_payloads_by_frequency(coo_col_delta_ind);
    }

    std::vector<sell_ranked_payload_t<value_t>> ranked_values;
    {
        TimingContext timing("Ranking SELL-RANK values");
        ranked_values = sell_rank_payloads_by_frequency(coo_val);
    }

    if (auto_tune_bits) {
        TimingContext timing("Auto-tuning SELL-RANK bit split");
        tune_sell_rank_bits(
            ranked_deltas,
            ranked_values,
            slice_lengths,
            slice_slot_offsets,
            pair_bits,
            slice_size,
            delta_bits,
            value_bits
        );
    }
    CHECK_CALL(validate_sell_rank_bits(pair_bits, delta_bits, value_bits));

    sell_rank_map_t<index_t> delta_ranks;
    {
        TimingContext timing("Building SELL-RANK delta table");
        build_sell_rank_tables_from_ranking(ranked_deltas, delta_bits, delta_decode_table, delta_ranks);
    }

    sell_rank_map_t<value_t> value_ranks;
    {
        TimingContext timing("Building SELL-RANK value table");
        build_sell_rank_tables_from_ranking(ranked_values, value_bits, value_decode_table, value_ranks);
    }

    const index_t slices = (header.nrows + slice_size - 1) / slice_size;
    const size_t sell_slots = slice_slot_offsets.empty() ? 0 : slice_slot_offsets.back();
    const size_t pairs_per_word = pair_bits == 0 ? 1 : sell_rank_pairs_per_word(pair_bits);
    packed_offsets.assign((size_t)slices + 1, 0);
    escape_offsets.assign((size_t)slices + 1, 0);

    {
        TimingContext timing("Counting SELL-RANK stream offsets");
        for (index_t slice = 0; slice < slices; slice++) {
            const size_t slice_slots = (size_t)slice_lengths[slice] * slice_size;
            const size_t slice_packed_words = pair_bits == 0 ? 0 : sell_rank_ceil_div(slice_slots, pairs_per_word);
            packed_offsets[slice + 1] = packed_offsets[slice] + slice_packed_words;
            escape_offsets[slice + 1] = escape_offsets[slice] + count_sell_rank_slice_escape_words(
                slice,
                slice_size,
                slice_lengths,
                row_lengths,
                csr_row_ptr,
                coo_col_delta_ind,
                coo_val,
                delta_ranks,
                value_ranks,
                pair_bits,
                delta_bits,
                value_bits
            );
        }
    }

    packed_stream.assign(packed_offsets.back(), 0);
    escape_stream.assign(escape_offsets.back(), 0);

    {
        TimingContext timing("Compressing using SELL-RANK");
        std::for_each(std::execution::par_unseq, counting_iterator(0), counting_iterator(slices), [&](index_t slice) {
            fill_sell_rank_slice(
                slice,
                slice_size,
                slice_lengths,
                packed_offsets,
                escape_offsets,
                row_lengths,
                csr_row_ptr,
                coo_col_delta_ind,
                coo_val,
                delta_ranks,
                value_ranks,
                pair_bits,
                delta_bits,
                value_bits,
                packed_stream,
                escape_stream
            );
        });
    }

    const size_t escaped_deltas = coo_col_delta_ind.size() - sell_rank_covered_payload_count(ranked_deltas, delta_bits);
    const size_t escaped_values = coo_val.size() - sell_rank_covered_payload_count(ranked_values, value_bits);
    const size_t stream_bytes = (packed_stream.size() + escape_stream.size()) * sizeof(word_t);
    const size_t offset_bytes = (packed_offsets.size() + escape_offsets.size()) * sizeof(size_t);
    const size_t slice_length_bytes = slice_lengths.size() * sizeof(index_t);
    const size_t row_length_bytes = row_lengths.size() * sizeof(index_t);
    const size_t table_bytes = delta_decode_table.size() * sizeof(index_t)
        + value_decode_table.size() * sizeof(value_t);
    size = stream_bytes + offset_bytes + slice_length_bytes + row_length_bytes + table_bytes;
    CHECK_CALL(check_free_memory(size));

    const size_t packed_128b_ops = sell_rank_ceil_div(packed_stream.size() * sizeof(word_t), 128);
    const size_t escape_128b_ops = sell_rank_ceil_div(escape_stream.size() * sizeof(word_t), 128);
    if (stats) {
        stats->selected_config = "CSR-dtANS_RANK_SELL" + std::to_string(pair_bits)
            + "_S" + std::to_string(slice_size)
            + "_M" + std::to_string(delta_bits)
            + "_N" + std::to_string(value_bits);
        stats->pair_bits = pair_bits;
        stats->delta_bits = delta_bits;
        stats->value_bits = value_bits;
        stats->escape_bytes = escape_stream.size() * sizeof(word_t);
        stats->delta_escape_bytes = escaped_deltas * sizeof(index_t);
        stats->value_escape_bytes = escaped_values * sizeof(value_t);
        stats->theoretical_base_words = pair_bits == 0 ? 0 : sell_rank_ceil_div(coo_col_delta_ind.size(), pairs_per_word);
        stats->base_words = packed_stream.size();
        stats->packed_warp_ops = packed_128b_ops;
        stats->escape_warp_ops = escape_128b_ops;
        stats->selection_score = packed_128b_ops + escape_128b_ops;
    }

    std::cerr << "SELL-RANK size breakdown: rank" << pair_bits
              << " slice=" << slice_size
              << " m=" << delta_bits
              << " n=" << value_bits
              << " slices=" << slices
              << " sell_slots=" << sell_slots
              << " packed_words=" << packed_stream.size()
              << " escape_words=" << escape_stream.size()
              << " escaped_deltas=" << escaped_deltas
              << " escaped_values=" << escaped_values
              << " total_bytes=" << size
              << std::endl;

    return RETURN_SUCCESS;
}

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
) {
    CHECK_CALL(validate_sell_rank_bits(pair_bits, delta_bits, value_bits));

    std::vector<word_t> packed_stream_for_device = packed_stream.empty()
        ? std::vector<word_t>{0}
        : packed_stream;
    std::vector<word_t> escape_stream_for_device = escape_stream.empty()
        ? std::vector<word_t>{0}
        : escape_stream;

    word_t* d_packed_stream = nullptr;
    word_t* d_escape_stream = nullptr;
    size_t* d_packed_offsets = nullptr;
    size_t* d_escape_offsets = nullptr;
    index_t* d_slice_lengths = nullptr;
    index_t* d_row_lengths = nullptr;
    index_t* d_delta_decode_table = nullptr;
    value_t* d_value_decode_table = nullptr;

    CHECK_CALL(copy_vector_to_device(d_packed_stream, packed_stream_for_device));
    CHECK_CALL(copy_vector_to_device(d_escape_stream, escape_stream_for_device));
    CHECK_CALL(copy_vector_to_device(d_packed_offsets, packed_offsets));
    CHECK_CALL(copy_vector_to_device(d_escape_offsets, escape_offsets));
    CHECK_CALL(copy_vector_to_device(d_slice_lengths, slice_lengths));
    CHECK_CALL(copy_vector_to_device(d_row_lengths, row_lengths));
    CHECK_CALL(copy_vector_to_device(d_delta_decode_table, delta_decode_table));
    CHECK_CALL(copy_vector_to_device(d_value_decode_table, value_decode_table));

    size_t sell_slots = 0;
    for (const index_t slice_length : slice_lengths) {
        sell_slots += (size_t)slice_length * slice_size;
    }

    rank_sell_mat = rank_sell_spmat_t {
        .d_delta_decode_table = d_delta_decode_table,
        .d_value_decode_table = d_value_decode_table,
        .d_packed_stream = d_packed_stream,
        .d_escape_stream = d_escape_stream,
        .d_packed_offsets = d_packed_offsets,
        .d_escape_offsets = d_escape_offsets,
        .d_slice_lengths = d_slice_lengths,
        .d_row_lengths = d_row_lengths,
        .nrows = header.nrows,
        .ncols = header.ncols,
        .slices = (index_t)slice_lengths.size(),
        .slice_size = slice_size,
        .pair_bits = pair_bits,
        .delta_bits = delta_bits,
        .value_bits = value_bits,
        .delta_table_size = (word_t)delta_decode_table.size(),
        .value_table_size = (word_t)value_decode_table.size(),
        .packed_words = packed_stream.size(),
        .escape_words = escape_stream.size(),
        .sell_slots = sell_slots
    };

    return RETURN_SUCCESS;
}

int destroy_rank_sell_matrix(rank_sell_spmat_t& rank_sell_mat) {
    CHECK_CUDA(cudaFree(rank_sell_mat.d_delta_decode_table));
    CHECK_CUDA(cudaFree(rank_sell_mat.d_value_decode_table));
    CHECK_CUDA(cudaFree(rank_sell_mat.d_packed_stream));
    CHECK_CUDA(cudaFree(rank_sell_mat.d_escape_stream));
    CHECK_CUDA(cudaFree(rank_sell_mat.d_packed_offsets));
    CHECK_CUDA(cudaFree(rank_sell_mat.d_escape_offsets));
    CHECK_CUDA(cudaFree(rank_sell_mat.d_slice_lengths));
    CHECK_CUDA(cudaFree(rank_sell_mat.d_row_lengths));
    return RETURN_SUCCESS;
}
