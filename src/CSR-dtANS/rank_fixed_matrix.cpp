#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <iostream>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <vector>

#include "CSR-dtANS/rank_fixed_matrix.hpp"
#include "CUDA/cuda_helpers.hpp"
#include "check.hpp"
#include "matrix/matrix_helpers.hpp"
#include "return_codes.h"
#include "timing_context.hpp"

namespace {

template <typename payload_t>
struct ranked_payload_t {
    payload_t payload;
    size_t frequency;
};

template <typename payload_t>
using rank_map_t = std::unordered_map<payload_t, word_t>;

template <typename payload_t>
using rank_index_map_t = std::unordered_map<payload_t, size_t>;

struct rank_fixed_escape_ops_t {
    size_t delta_128b_ops = 0;
    size_t value_128b_ops = 0;
    size_t total_128b_ops = 0;
};

word_t rank_fixed_pairs_per_word(const word_t pair_bits) {
    assert(pair_bits > 0);
    assert(8 * sizeof(word_t) % pair_bits == 0);
    return 8 * sizeof(word_t) / pair_bits;
}

word_t rank_fixed_bits_mask(const word_t bits) {
    assert(bits <= 8 * sizeof(word_t));
    return bits == 8 * sizeof(word_t) ? WORD_T_MAX : ((1U << bits) - 1);
}

uint64_t rank_fixed_max_rank(const word_t bits) {
    assert(bits <= 8 * sizeof(word_t));
    return bits == 8 * sizeof(word_t) ? WORD_T_MAX : ((1ULL << bits) - 1);
}

size_t rank_fixed_ceil_div(const size_t value, const size_t divisor) {
    return (value + divisor - 1) / divisor;
}

bool rank_fixed_pair_bits_is_supported(const word_t pair_bits) {
    return pair_bits == 0 || pair_bits == 1 || pair_bits == 2 || pair_bits == 4 || pair_bits == 8 || pair_bits == 16 || pair_bits == 32;
}

bool rank_fixed_bits_are_auto(const word_t delta_bits, const word_t value_bits) {
    return delta_bits == RANK_AUTO_BITS && value_bits == RANK_AUTO_BITS;
}

int validate_rank_fixed_bits(const word_t pair_bits, const word_t chunk_words, const word_t delta_bits, const word_t value_bits) {
    if (!rank_fixed_pair_bits_is_supported(pair_bits)) {
        std::cerr << "rank fixed format requires pair_bits in {0,1,2,4,8,16,32}, got "
                  << pair_bits << std::endl;
        return RETURN_ERROR;
    }
    if (chunk_words == 0) {
        std::cerr << "rank fixed format requires chunk_words > 0" << std::endl;
        return RETURN_ERROR;
    }
    if (delta_bits > pair_bits || value_bits > pair_bits || delta_bits + value_bits != pair_bits) {
        std::cerr << "rank fixed" << pair_bits << " requires delta_bits + value_bits == "
                  << pair_bits << ", got " << delta_bits << " + " << value_bits << std::endl;
        return RETURN_ERROR;
    }
    return RETURN_SUCCESS;
}

template <typename payload_t>
std::vector<ranked_payload_t<payload_t>> rank_fixed_payloads_by_frequency(
    const std::vector<payload_t>& payloads
) {
    std::unordered_map<payload_t, size_t> frequencies;
    frequencies.reserve(payloads.size());
    for (const payload_t& payload : payloads) {
        frequencies[payload]++;
    }

    std::vector<ranked_payload_t<payload_t>> ranked_payloads;
    ranked_payloads.reserve(frequencies.size());
    for (const auto& [payload, frequency] : frequencies) {
        ranked_payloads.push_back({payload, frequency});
    }

    std::sort(ranked_payloads.begin(), ranked_payloads.end(), [](const ranked_payload_t<payload_t>& a, const ranked_payload_t<payload_t>& b) {
        if (a.frequency != b.frequency) return a.frequency > b.frequency;
        return a.payload < b.payload;
    });

    return ranked_payloads;
}

template <typename payload_t>
size_t rank_fixed_covered_payload_count(
    const std::vector<ranked_payload_t<payload_t>>& ranked_payloads,
    const word_t bits
) {
    const uint64_t max_rank = rank_fixed_max_rank(bits);
    const size_t table_entries = std::min<uint64_t>(max_rank, ranked_payloads.size());

    size_t covered = 0;
    for (size_t rank = 0; rank < table_entries; rank++) {
        covered += ranked_payloads[rank].frequency;
    }
    return covered;
}

template <typename payload_t>
size_t rank_fixed_decode_table_entries(
    const std::vector<ranked_payload_t<payload_t>>& ranked_payloads,
    const word_t bits
) {
    return std::min<uint64_t>(rank_fixed_max_rank(bits), ranked_payloads.size()) + 1;
}

template <typename payload_t>
rank_index_map_t<payload_t> rank_fixed_payload_rank_indices(
    const std::vector<ranked_payload_t<payload_t>>& ranked_payloads
) {
    rank_index_map_t<payload_t> rank_indices;
    rank_indices.reserve(ranked_payloads.size());
    for (size_t i = 0; i < ranked_payloads.size(); i++) {
        rank_indices[ranked_payloads[i].payload] = i + 1;
    }
    return rank_indices;
}

template <typename payload_t>
bool rank_fixed_payload_escaped(
    const payload_t& payload,
    const rank_index_map_t<payload_t>& rank_indices,
    const word_t bits
) {
    const auto it = rank_indices.find(payload);
    assert(it != rank_indices.end());
    return it->second > rank_fixed_max_rank(bits);
}

template <typename payload_t>
void build_rank_fixed_tables_from_ranking(
    const std::vector<ranked_payload_t<payload_t>>& ranked_payloads,
    const word_t bits,
    std::vector<payload_t>& decode_table,
    rank_map_t<payload_t>& ranks
) {
    assert(decode_table.empty());
    assert(ranks.empty());

    const uint64_t max_rank = rank_fixed_max_rank(bits);
    const size_t table_entries = std::min<uint64_t>(max_rank, ranked_payloads.size());
    decode_table.assign(table_entries + 1, payload_t());
    if (table_entries == 0) return;

    ranks.reserve(table_entries);
    for (size_t rank = 1; rank <= table_entries; rank++) {
        const payload_t payload = ranked_payloads[rank - 1].payload;
        decode_table[rank] = payload;
        ranks[payload] = (word_t)rank;
    }
}

rank_fixed_escape_ops_t estimate_rank_fixed_escape_128b_ops(
    const std::vector<index_t>& coo_col_delta_ind,
    const std::vector<value_t>& coo_val,
    const rank_index_map_t<index_t>& delta_rank_indices,
    const rank_index_map_t<value_t>& value_rank_indices,
    const word_t pair_bits,
    const word_t chunk_words,
    const word_t delta_bits,
    const word_t value_bits
) {
    assert(coo_col_delta_ind.size() == coo_val.size());
    if (pair_bits == 0) {
        const size_t pairs_per_chunk = chunk_words;
        const size_t chunk_count = rank_fixed_ceil_div(coo_val.size(), pairs_per_chunk);
        const size_t warp_count = rank_fixed_ceil_div(chunk_count, WARP_SIZE);
        rank_fixed_escape_ops_t ops;
        for (size_t warp = 0; warp < warp_count; warp++) {
            for (word_t pair_id = 0; pair_id < chunk_words; pair_id++) {
                bool has_active = false;
                for (word_t lane = 0; lane < WARP_SIZE; lane++) {
                    const size_t chunk = warp * WARP_SIZE + lane;
                    const size_t nnz = chunk * pairs_per_chunk + pair_id;
                    if (chunk < chunk_count && nnz < coo_val.size()) {
                        has_active = true;
                        break;
                    }
                }
                if (has_active) {
                    ops.delta_128b_ops++;
                    ops.value_128b_ops += VALUE_SIZE_WORDS;
                }
            }
        }
        ops.total_128b_ops = ops.delta_128b_ops + ops.value_128b_ops;
        return ops;
    }
    const size_t pairs_per_word = rank_fixed_pairs_per_word(pair_bits);
    const size_t pairs_per_chunk = (size_t)chunk_words * pairs_per_word;
    const size_t chunk_count = rank_fixed_ceil_div(coo_val.size(), pairs_per_chunk);
    const size_t warp_count = rank_fixed_ceil_div(chunk_count, WARP_SIZE);

    rank_fixed_escape_ops_t ops;
    for (size_t warp = 0; warp < warp_count; warp++) {
        for (word_t chunk_word = 0; chunk_word < chunk_words; chunk_word++) {
            for (word_t pair_id = 0; pair_id < pairs_per_word; pair_id++) {
                bool has_delta_escape = false;
                bool has_value_escape = false;
                for (word_t lane = 0; lane < WARP_SIZE; lane++) {
                    const size_t chunk = warp * WARP_SIZE + lane;
                    const size_t nnz = chunk * pairs_per_chunk + (size_t)chunk_word * pairs_per_word + pair_id;
                    if (chunk >= chunk_count || nnz >= coo_val.size()) continue;
                    has_delta_escape |= rank_fixed_payload_escaped(coo_col_delta_ind[nnz], delta_rank_indices, delta_bits);
                    has_value_escape |= rank_fixed_payload_escaped(coo_val[nnz], value_rank_indices, value_bits);
                }
                if (has_delta_escape) ops.delta_128b_ops++;
                if (has_value_escape) ops.value_128b_ops += VALUE_SIZE_WORDS;
            }
        }
    }
    ops.total_128b_ops = ops.delta_128b_ops + ops.value_128b_ops;
    return ops;
}

size_t estimate_rank_fixed_chunk_count(
    const size_t nnz,
    const word_t pair_bits,
    const word_t chunk_words
) {
    if (pair_bits == 0) return rank_fixed_ceil_div(nnz, chunk_words);
    const size_t pairs_per_word = rank_fixed_pairs_per_word(pair_bits);
    const size_t pairs_per_chunk = (size_t)chunk_words * pairs_per_word;
    return rank_fixed_ceil_div(nnz, pairs_per_chunk);
}

size_t rank_fixed_pairs_per_chunk(
    const word_t pair_bits,
    const word_t chunk_words
) {
    return pair_bits == 0 ? chunk_words : (size_t)chunk_words * rank_fixed_pairs_per_word(pair_bits);
}

size_t rank_fixed_base_words(
    const size_t warp_count,
    const word_t pair_bits,
    const word_t chunk_words
) {
    return pair_bits == 0 ? 0 : warp_count * chunk_words * WARP_SIZE;
}

size_t rank_fixed_metadata_128b_ops(
    const size_t nrows,
    const size_t chunk_count
) {
    const size_t warp_count = rank_fixed_ceil_div(chunk_count, WARP_SIZE);
    const size_t csr_row_ptr_bytes = (nrows + 1) * sizeof(index_t);
    const size_t stream_offsets_bytes = (warp_count + 1) * sizeof(word_t*);
    const size_t warp_start_rows_bytes = warp_count * sizeof(index_t);
    return rank_fixed_ceil_div(csr_row_ptr_bytes, 128)
        + rank_fixed_ceil_div(stream_offsets_bytes, 128)
        + rank_fixed_ceil_div(warp_start_rows_bytes, 128);
}

size_t estimate_rank_fixed_size(
    const fast_matrix_market::matrix_market_header& header,
    const size_t nnz,
    const size_t escaped_deltas,
    const size_t escaped_values,
    const size_t delta_table_entries,
    const size_t value_table_entries,
    const word_t pair_bits,
    const word_t chunk_words
) {
    const size_t chunk_count = estimate_rank_fixed_chunk_count(nnz, pair_bits, chunk_words);
    const size_t warp_count = rank_fixed_ceil_div(chunk_count, WARP_SIZE);
    const size_t base_words = rank_fixed_base_words(warp_count, pair_bits, chunk_words);
    const size_t escape_words = escaped_deltas + escaped_values * VALUE_SIZE_WORDS;
    return base_words * sizeof(word_t)
        + escape_words * sizeof(word_t)
        + (header.nrows + 1) * sizeof(index_t)
        + (warp_count + 1) * sizeof(word_t*)
        + warp_count * sizeof(index_t)
        + delta_table_entries * sizeof(index_t)
        + value_table_entries * sizeof(value_t);
}

void build_rank_fixed_chunk_deltas(
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_ind,
    const size_t pairs_per_chunk,
    std::vector<index_t>& coo_col_delta_ind,
    std::vector<index_t>& warp_start_rows
) {
    assert(coo_col_delta_ind.empty());
    assert(warp_start_rows.empty());
    const size_t nnz = coo_col_ind.size();
    const size_t nrows = csr_row_ptr.size() - 1;
    const size_t chunk_count = rank_fixed_ceil_div(nnz, pairs_per_chunk);
    const size_t warp_count = rank_fixed_ceil_div(chunk_count, WARP_SIZE);
    coo_col_delta_ind.resize(nnz);
    warp_start_rows.reserve(warp_count);

    size_t row = 0;
    for (size_t chunk = 0; chunk < chunk_count; chunk++) {
        const size_t chunk_begin = chunk * pairs_per_chunk;
        const size_t chunk_end = std::min(nnz, chunk_begin + pairs_per_chunk);
        while (row + 1 < nrows && csr_row_ptr[row + 1] <= chunk_begin) row++;
        if (chunk % WARP_SIZE == 0) {
            warp_start_rows.push_back((index_t)row);
        }

        size_t current_row = row;
        index_t previous_col = WORD_T_MAX;
        for (size_t nnz_index = chunk_begin; nnz_index < chunk_end; nnz_index++) {
            while (current_row + 1 < nrows && csr_row_ptr[current_row + 1] <= nnz_index) {
                current_row++;
                previous_col = WORD_T_MAX;
            }
            const index_t col = coo_col_ind[nnz_index];
            coo_col_delta_ind[nnz_index] = col - previous_col;
            previous_col = col;
        }
    }
}

void tune_rank_fixed_bits(
    const std::vector<ranked_payload_t<index_t>>& ranked_deltas,
    const std::vector<ranked_payload_t<value_t>>& ranked_values,
    const rank_index_map_t<index_t>& delta_rank_indices,
    const rank_index_map_t<value_t>& value_rank_indices,
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& coo_col_delta_ind,
    const std::vector<value_t>& coo_val,
    const word_t pair_bits,
    const word_t chunk_words,
    word_t& delta_bits,
    word_t& value_bits
) {
    if (pair_bits == 0) {
        delta_bits = 0;
        value_bits = 0;
        const size_t chunk_count = estimate_rank_fixed_chunk_count(coo_col_delta_ind.size(), pair_bits, chunk_words);
        const size_t header_128b_ops = rank_fixed_metadata_128b_ops(header.nrows, chunk_count);
        const rank_fixed_escape_ops_t escape_ops = estimate_rank_fixed_escape_128b_ops(
            coo_col_delta_ind,
            coo_val,
            delta_rank_indices,
            value_rank_indices,
            pair_bits,
            chunk_words,
            delta_bits,
            value_bits
        );
        const size_t estimated_size = estimate_rank_fixed_size(
            header,
            coo_col_delta_ind.size(),
            coo_col_delta_ind.size(),
            coo_val.size(),
            1,
            1,
            pair_bits,
            chunk_words
        );
        std::cerr << "rank fixed0 auto-tuned m=0 n=0"
                  << " elements_per_thread=" << chunk_words
                  << " base_128B_ops=0"
                  << " total_128B_est=" << (header_128b_ops + escape_ops.total_128b_ops)
                  << " estimated_size_bytes=" << estimated_size
                  << " escape_bytes=" << (coo_col_delta_ind.size() * sizeof(index_t) + coo_val.size() * sizeof(value_t))
                  << std::endl;
        return;
    }

    size_t best_selection_score = std::numeric_limits<size_t>::max();
    size_t best_size = std::numeric_limits<size_t>::max();
    size_t best_escape_bytes = std::numeric_limits<size_t>::max();
    word_t best_delta_bits = pair_bits / 2;
    word_t best_value_bits = pair_bits - best_delta_bits;

    const size_t chunk_count = estimate_rank_fixed_chunk_count(coo_col_delta_ind.size(), pair_bits, chunk_words);
    const size_t warp_count = rank_fixed_ceil_div(chunk_count, WARP_SIZE);
    const size_t base_words = warp_count * chunk_words * WARP_SIZE;
    const size_t header_128b_ops = rank_fixed_metadata_128b_ops(header.nrows, chunk_count);
    const size_t base_128b_ops = rank_fixed_ceil_div(base_words, WARP_SIZE);

    for (word_t candidate_delta_bits = 0; candidate_delta_bits <= pair_bits; candidate_delta_bits++) {
        const word_t candidate_value_bits = pair_bits - candidate_delta_bits;
        const size_t escaped_deltas = coo_col_delta_ind.size() - rank_fixed_covered_payload_count(ranked_deltas, candidate_delta_bits);
        const size_t escaped_values = coo_val.size() - rank_fixed_covered_payload_count(ranked_values, candidate_value_bits);
        const rank_fixed_escape_ops_t escape_ops = estimate_rank_fixed_escape_128b_ops(
            coo_col_delta_ind,
            coo_val,
            delta_rank_indices,
            value_rank_indices,
            pair_bits,
            chunk_words,
            candidate_delta_bits,
            candidate_value_bits
        );
        const size_t escape_128b_ops = escape_ops.total_128b_ops;
        const size_t selection_score = header_128b_ops + base_128b_ops + escape_128b_ops;
        const size_t candidate_size = estimate_rank_fixed_size(
            header,
            coo_col_delta_ind.size(),
            escaped_deltas,
            escaped_values,
            rank_fixed_decode_table_entries(ranked_deltas, candidate_delta_bits),
            rank_fixed_decode_table_entries(ranked_values, candidate_value_bits),
            pair_bits,
            chunk_words
        );
        const size_t escape_bytes = escaped_deltas * sizeof(index_t) + escaped_values * sizeof(value_t);

        if (selection_score < best_selection_score
            || (selection_score == best_selection_score && candidate_size < best_size)
            || (selection_score == best_selection_score && candidate_size == best_size && escape_bytes < best_escape_bytes)
            || (selection_score == best_selection_score && candidate_size == best_size && escape_bytes == best_escape_bytes && candidate_delta_bits < best_delta_bits)) {
            best_selection_score = selection_score;
            best_size = candidate_size;
            best_escape_bytes = escape_bytes;
            best_delta_bits = candidate_delta_bits;
            best_value_bits = candidate_value_bits;
        }
    }

    delta_bits = best_delta_bits;
    value_bits = best_value_bits;
    std::cerr << "rank fixed" << pair_bits << " auto-tuned m=" << delta_bits
              << " n=" << value_bits
              << " chunk_words=" << chunk_words
              << " base_128B_ops=" << base_128b_ops
              << " total_128B_est=" << best_selection_score
              << " estimated_size_bytes=" << best_size
              << " escape_bytes=" << best_escape_bytes
              << std::endl;
}

struct rank_fixed_pair_encoding_t {
    word_t pair;
    word_t delta_rank;
    word_t value_rank;
    index_t delta;
    value_word_t value;
};

rank_fixed_pair_encoding_t encode_rank_fixed_pair(
    const index_t delta,
    const value_t value,
    const rank_map_t<index_t>& delta_ranks,
    const rank_map_t<value_t>& value_ranks,
    const word_t value_bits
) {
    const auto delta_it = delta_ranks.find(delta);
    const auto value_it = value_ranks.find(value);
    const word_t delta_rank = delta_it == delta_ranks.end() ? 0 : delta_it->second;
    const word_t value_rank = value_it == value_ranks.end() ? 0 : value_it->second;

    word_t pair = value_rank & rank_fixed_bits_mask(value_bits);
    if (value_bits != 8 * sizeof(word_t)) pair |= delta_rank << value_bits;
    return rank_fixed_pair_encoding_t {
        .pair = pair,
        .delta_rank = delta_rank,
        .value_rank = value_rank,
        .delta = delta,
        .value = value_word_t { .value = value }
    };
}

} // namespace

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
    size_t* escape_bytes,
    size_t* delta_escape_bytes,
    size_t* value_escape_bytes,
    rank8_compression_stats_t* stats
) {
    const bool auto_tune_bits = rank_fixed_bits_are_auto(delta_bits, value_bits);
    if (!auto_tune_bits) {
        CHECK_CALL(validate_rank_fixed_bits(pair_bits, chunk_words, delta_bits, value_bits));
    } else if (!rank_fixed_pair_bits_is_supported(pair_bits) || chunk_words == 0) {
        CHECK_CALL(validate_rank_fixed_bits(pair_bits, chunk_words, 0, pair_bits));
    }

    assert(coo_col_ind.size() == coo_val.size());
    assert(row_lengths.size() == header.nrows);
    assert(csr_row_ptr.size() == header.nrows + 1);
    assert(stream.empty());
    assert(offsets.empty());
    assert(warp_start_rows.empty());
    assert(delta_decode_table.empty());
    assert(value_decode_table.empty());

    const size_t pairs_per_chunk = rank_fixed_pairs_per_chunk(pair_bits, chunk_words);
    std::vector<index_t> coo_col_delta_ind;
    {
        TimingContext timing("Delta encoding CSR chunks for rank fixed");
        build_rank_fixed_chunk_deltas(csr_row_ptr, coo_col_ind, pairs_per_chunk, coo_col_delta_ind, warp_start_rows);
    }

    std::vector<ranked_payload_t<index_t>> ranked_deltas;
    {
        TimingContext timing("Ranking rank fixed" + std::to_string(pair_bits) + " deltas");
        ranked_deltas = rank_fixed_payloads_by_frequency(coo_col_delta_ind);
    }

    std::vector<ranked_payload_t<value_t>> ranked_values;
    {
        TimingContext timing("Ranking rank fixed" + std::to_string(pair_bits) + " values");
        ranked_values = rank_fixed_payloads_by_frequency(coo_val);
    }

    rank_index_map_t<index_t> delta_rank_indices;
    rank_index_map_t<value_t> value_rank_indices;
    {
        TimingContext timing("Building rank fixed" + std::to_string(pair_bits) + " rank index maps");
        delta_rank_indices = rank_fixed_payload_rank_indices(ranked_deltas);
        value_rank_indices = rank_fixed_payload_rank_indices(ranked_values);
    }

    if (auto_tune_bits) {
        TimingContext timing("Auto-tuning rank fixed" + std::to_string(pair_bits) + " bit split");
        tune_rank_fixed_bits(
            ranked_deltas,
            ranked_values,
            delta_rank_indices,
            value_rank_indices,
            header,
            coo_col_delta_ind,
            coo_val,
            pair_bits,
            chunk_words,
            delta_bits,
            value_bits
        );
    }
    CHECK_CALL(validate_rank_fixed_bits(pair_bits, chunk_words, delta_bits, value_bits));

    const size_t escaped_deltas = coo_col_delta_ind.size() - rank_fixed_covered_payload_count(ranked_deltas, delta_bits);
    const size_t escaped_values = coo_val.size() - rank_fixed_covered_payload_count(ranked_values, value_bits);
    const size_t delta_escape_bytes_local = escaped_deltas * sizeof(index_t);
    const size_t value_escape_bytes_local = escaped_values * sizeof(value_t);
    const size_t escape_bytes_local = delta_escape_bytes_local + value_escape_bytes_local;
    if (escape_bytes) *escape_bytes = escape_bytes_local;
    if (delta_escape_bytes) *delta_escape_bytes = delta_escape_bytes_local;
    if (value_escape_bytes) *value_escape_bytes = value_escape_bytes_local;

    if (pair_bits == 0) {
        delta_decode_table.assign(1, index_t());
        value_decode_table.assign(1, value_t());

        {
            TimingContext timing("Compressing using rank fixed0");
            const size_t estimated_chunks = estimate_rank_fixed_chunk_count(coo_val.size(), pair_bits, chunk_words);
            const size_t warp_count = rank_fixed_ceil_div(estimated_chunks, WARP_SIZE);
            stream.reserve(escaped_deltas + escaped_values * VALUE_SIZE_WORDS);
            offsets.reserve(warp_count + 1);

            index_t lane_deltas[WARP_SIZE];
            value_word_t lane_values[WARP_SIZE];
            bool lane_active[WARP_SIZE];

            for (size_t warp = 0; warp < warp_count; warp++) {
                std::vector<word_t> warp_escape_words;
                offsets.push_back(stream.size());
                for (word_t pair_id = 0; pair_id < chunk_words; pair_id++) {
                    for (word_t lane = 0; lane < WARP_SIZE; lane++) {
                        const size_t chunk = warp * WARP_SIZE + lane;
                        const size_t nnz = chunk * pairs_per_chunk + pair_id;
                        lane_active[lane] = chunk < estimated_chunks && nnz < coo_val.size();
                        lane_deltas[lane] = 0;
                        lane_values[lane] = value_word_t { .value = value_t() };
                        if (!lane_active[lane]) continue;
                        lane_deltas[lane] = coo_col_delta_ind[nnz];
                        lane_values[lane] = value_word_t { .value = coo_val[nnz] };
                    }

                    for (word_t lane = 0; lane < WARP_SIZE; lane++) {
                        if (lane_active[lane]) warp_escape_words.push_back(lane_deltas[lane]);
                    }
                    for (word_t value_word = 0; value_word < VALUE_SIZE_WORDS; value_word++) {
                        for (word_t lane = 0; lane < WARP_SIZE; lane++) {
                            if (lane_active[lane]) {
                                warp_escape_words.push_back(lane_values[lane].word[value_word]);
                            }
                        }
                    }
                }
                stream.insert(stream.end(), warp_escape_words.cbegin(), warp_escape_words.cend());
            }
            offsets.push_back(stream.size());
        }

        const size_t chunk_count = estimate_rank_fixed_chunk_count(coo_val.size(), pair_bits, chunk_words);
        const size_t warp_count = rank_fixed_ceil_div(chunk_count, WARP_SIZE);
        const size_t base_words = 0;
        const size_t stream_words = stream.size();
        const size_t escape_words = stream_words;
        const size_t metadata_bytes = csr_row_ptr.size() * sizeof(index_t)
            + offsets.size() * sizeof(word_t*)
            + warp_start_rows.size() * sizeof(index_t);
        const size_t delta_table_bytes = delta_decode_table.size() * sizeof(index_t);
        const size_t value_table_bytes = value_decode_table.size() * sizeof(value_t);
        size = stream_words * sizeof(word_t)
            + metadata_bytes
            + delta_table_bytes
            + value_table_bytes;

        const size_t header_128b_ops = rank_fixed_metadata_128b_ops(header.nrows, chunk_count);
        const rank_fixed_escape_ops_t escape_ops = estimate_rank_fixed_escape_128b_ops(
            coo_col_delta_ind,
            coo_val,
            delta_rank_indices,
            value_rank_indices,
            pair_bits,
            chunk_words,
            delta_bits,
            value_bits
        );
        if (stats) {
            stats->pair_bits = pair_bits;
            stats->delta_bits = delta_bits;
            stats->value_bits = value_bits;
            stats->escape_bytes = escape_bytes_local;
            stats->delta_escape_bytes = delta_escape_bytes_local;
            stats->value_escape_bytes = value_escape_bytes_local;
            stats->theoretical_base_words = 0;
            stats->base_words = base_words;
            stats->header_warp_ops = header_128b_ops;
            stats->packed_warp_ops = 0;
            stats->delta_escape_warp_ops = escape_ops.delta_128b_ops;
            stats->value_escape_warp_ops = escape_ops.value_128b_ops;
            stats->escape_warp_ops = escape_ops.total_128b_ops;
            stats->pair_slot_ops = chunk_count * chunk_words;
            stats->active_pair_ops = coo_val.size();
            stats->x_read_128b_ops = 0;
            stats->selection_score = header_128b_ops + escape_ops.total_128b_ops;
            stats->model_score = stats->selection_score;
        }

        std::cerr << "rank fixed0 size breakdown: m=0 n=0"
                  << " elements_per_thread=" << chunk_words
                  << " chunks=" << chunk_count
                  << " warps=" << warp_count
                  << " stream_words=" << stream_words
                  << " base_words=" << base_words
                  << " base_bytes=0"
                  << " escape_words=" << escape_words
                  << " escape_bytes=" << (escape_words * sizeof(word_t))
                  << " escape_128B_ops=" << escape_ops.total_128b_ops
                  << " metadata_bytes=" << metadata_bytes
                  << " delta_table_entries=" << delta_decode_table.size()
                  << " delta_table_bytes=" << delta_table_bytes
                  << " value_table_entries=" << value_decode_table.size()
                  << " value_table_bytes=" << value_table_bytes
                  << " total_bytes=" << size
                  << std::endl;

        return RETURN_SUCCESS;
    }

    const word_t pairs_per_word = rank_fixed_pairs_per_word(pair_bits);

    rank_map_t<index_t> delta_ranks;
    {
        TimingContext timing("Building rank fixed" + std::to_string(pair_bits) + " delta table");
        build_rank_fixed_tables_from_ranking(ranked_deltas, delta_bits, delta_decode_table, delta_ranks);
    }

    rank_map_t<value_t> value_ranks;
    {
        TimingContext timing("Building rank fixed" + std::to_string(pair_bits) + " value table");
        build_rank_fixed_tables_from_ranking(ranked_values, value_bits, value_decode_table, value_ranks);
    }

    {
        TimingContext timing("Compressing using rank fixed" + std::to_string(pair_bits));
        const size_t estimated_chunks = estimate_rank_fixed_chunk_count(coo_val.size(), pair_bits, chunk_words);
        const size_t warp_count = rank_fixed_ceil_div(estimated_chunks, WARP_SIZE);
        stream.reserve(warp_count * chunk_words * WARP_SIZE + escaped_deltas + escaped_values * VALUE_SIZE_WORDS);
        offsets.reserve(warp_count + 1);

        word_t lane_delta_ranks[WARP_SIZE];
        word_t lane_value_ranks[WARP_SIZE];
        index_t lane_deltas[WARP_SIZE];
        value_word_t lane_values[WARP_SIZE];
        bool lane_active[WARP_SIZE];

        for (size_t warp = 0; warp < warp_count; warp++) {
            std::vector<word_t> warp_base_words(chunk_words * WARP_SIZE, 0);
            std::vector<word_t> warp_escape_words;
            offsets.push_back(stream.size());
            for (word_t chunk_word = 0; chunk_word < chunk_words; chunk_word++) {
                for (word_t pair_id = 0; pair_id < pairs_per_word; pair_id++) {
                    for (word_t lane = 0; lane < WARP_SIZE; lane++) {
                        const size_t chunk = warp * WARP_SIZE + lane;
                        const size_t nnz = chunk * pairs_per_chunk + (size_t)chunk_word * pairs_per_word + pair_id;
                        lane_active[lane] = chunk < estimated_chunks && nnz < coo_val.size();
                        lane_delta_ranks[lane] = 0;
                        lane_value_ranks[lane] = 0;
                        lane_deltas[lane] = 0;
                        lane_values[lane] = value_word_t { .value = value_t() };
                        if (!lane_active[lane]) continue;

                        const rank_fixed_pair_encoding_t encoding = encode_rank_fixed_pair(
                            coo_col_delta_ind[nnz],
                            coo_val[nnz],
                            delta_ranks,
                            value_ranks,
                            value_bits
                        );
                        lane_delta_ranks[lane] = encoding.delta_rank;
                        lane_value_ranks[lane] = encoding.value_rank;
                        lane_deltas[lane] = encoding.delta;
                        lane_values[lane] = encoding.value;

                        word_t& packed_word = warp_base_words[(size_t)chunk_word * WARP_SIZE + lane];
                        if (pair_bits == 8 * sizeof(word_t)) {
                            packed_word = encoding.pair;
                        } else {
                            packed_word |= encoding.pair << (pair_id * pair_bits);
                        }
                    }

                    for (word_t lane = 0; lane < WARP_SIZE; lane++) {
                        if (lane_active[lane] && lane_delta_ranks[lane] == 0) {
                            warp_escape_words.push_back(lane_deltas[lane]);
                        }
                    }
                    for (word_t value_word = 0; value_word < VALUE_SIZE_WORDS; value_word++) {
                        for (word_t lane = 0; lane < WARP_SIZE; lane++) {
                            if (lane_active[lane] && lane_value_ranks[lane] == 0) {
                                warp_escape_words.push_back(lane_values[lane].word[value_word]);
                            }
                        }
                    }
                }
            }
            stream.insert(stream.end(), warp_base_words.cbegin(), warp_base_words.cend());
            stream.insert(stream.end(), warp_escape_words.cbegin(), warp_escape_words.cend());
        }
        offsets.push_back(stream.size());
    }

    const size_t chunk_count = estimate_rank_fixed_chunk_count(coo_val.size(), pair_bits, chunk_words);
    const size_t warp_count = rank_fixed_ceil_div(chunk_count, WARP_SIZE);
    const size_t base_words = warp_count * chunk_words * WARP_SIZE;
    const size_t stream_words = stream.size();
    const size_t escape_words = stream_words - base_words;
    const size_t metadata_bytes = csr_row_ptr.size() * sizeof(index_t)
        + offsets.size() * sizeof(word_t*)
        + warp_start_rows.size() * sizeof(index_t);
    const size_t delta_table_bytes = delta_decode_table.size() * sizeof(index_t);
    const size_t value_table_bytes = value_decode_table.size() * sizeof(value_t);
    size = stream_words * sizeof(word_t)
        + metadata_bytes
        + delta_table_bytes
        + value_table_bytes;

    const size_t header_128b_ops = rank_fixed_metadata_128b_ops(header.nrows, chunk_count);
    const size_t base_128b_ops = rank_fixed_ceil_div(base_words, WARP_SIZE);
    const rank_fixed_escape_ops_t escape_ops = estimate_rank_fixed_escape_128b_ops(
        coo_col_delta_ind,
        coo_val,
        delta_rank_indices,
        value_rank_indices,
        pair_bits,
        chunk_words,
        delta_bits,
        value_bits
    );
    if (stats) {
        stats->pair_bits = pair_bits;
        stats->delta_bits = delta_bits;
        stats->value_bits = value_bits;
        stats->escape_bytes = escape_bytes_local;
        stats->delta_escape_bytes = delta_escape_bytes_local;
        stats->value_escape_bytes = value_escape_bytes_local;
        stats->theoretical_base_words = rank_fixed_ceil_div(coo_col_delta_ind.size(), pairs_per_word);
        stats->base_words = base_words;
        stats->header_warp_ops = header_128b_ops;
        stats->packed_warp_ops = base_128b_ops;
        stats->delta_escape_warp_ops = escape_ops.delta_128b_ops;
        stats->value_escape_warp_ops = escape_ops.value_128b_ops;
        stats->escape_warp_ops = escape_ops.total_128b_ops;
        stats->selection_score = header_128b_ops + base_128b_ops + escape_ops.total_128b_ops;
        stats->model_score = stats->selection_score;
    }

    std::cerr << "rank fixed" << pair_bits << " size breakdown: m=" << delta_bits
              << " n=" << value_bits
              << " chunk_words=" << chunk_words
              << " chunks=" << chunk_count
              << " warps=" << warp_count
              << " stream_words=" << stream_words
              << " base_words=" << base_words
              << " base_bytes=" << (base_words * sizeof(word_t))
              << " escape_words=" << escape_words
              << " escape_bytes=" << (escape_words * sizeof(word_t))
              << " escape_128B_ops=" << escape_ops.total_128b_ops
              << " metadata_bytes=" << metadata_bytes
              << " delta_table_entries=" << delta_decode_table.size()
              << " delta_table_bytes=" << delta_table_bytes
              << " value_table_entries=" << value_decode_table.size()
              << " value_table_bytes=" << value_table_bytes
              << " total_bytes=" << size
              << std::endl;

    return RETURN_SUCCESS;
}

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
) {
    CHECK_CALL(validate_rank_fixed_bits(pair_bits, chunk_words, delta_bits, value_bits));
    assert(csr_row_ptr.size() == (size_t)nrows + 1);
    const size_t chunk_count = estimate_rank_fixed_chunk_count(csr_row_ptr.back(), pair_bits, chunk_words);
    const size_t warp_count = rank_fixed_ceil_div(chunk_count, WARP_SIZE);
    assert(offsets.size() == warp_count + 1);
    assert(warp_start_rows.size() == warp_count);

    std::vector<word_t> stream_copy = stream.empty() ? std::vector<word_t>{0} : stream;

    word_t* d_stream;
    CHECK_CALL(copy_vector_to_device(d_stream, stream_copy));

    word_t** d_streams;
    std::vector<word_t*> streams_with_offset;
    streams_with_offset.reserve(offsets.size());
    for (const size_t offset : offsets) {
        streams_with_offset.push_back(d_stream + offset);
    }
    CHECK_CALL(copy_vector_to_device(d_streams, streams_with_offset));

    std::vector<index_t> csr_row_ptr_trunc;
    csr_row_ptr_trunc.reserve(csr_row_ptr.size());
    for (const size_t row_ptr : csr_row_ptr) {
        assert(row_ptr <= std::numeric_limits<index_t>::max());
        csr_row_ptr_trunc.push_back((index_t)row_ptr);
    }

    index_t* d_csr_row_ptr;
    CHECK_CALL(copy_vector_to_device(d_csr_row_ptr, csr_row_ptr_trunc));

    index_t* d_warp_start_rows;
    std::vector<index_t> warp_start_rows_copy = warp_start_rows.empty() ? std::vector<index_t>{0} : warp_start_rows;
    CHECK_CALL(copy_vector_to_device(d_warp_start_rows, warp_start_rows_copy));

    index_t* d_delta_decode_table;
    CHECK_CALL(copy_vector_to_device(d_delta_decode_table, delta_decode_table));

    value_t* d_value_decode_table;
    CHECK_CALL(copy_vector_to_device(d_value_decode_table, value_decode_table));

    rank_fixed_mat = rank_fixed_spmat_t {
        .d_delta_decode_table = d_delta_decode_table,
        .d_value_decode_table = d_value_decode_table,
        .d_streams = d_streams,
        .d_csr_row_ptr = d_csr_row_ptr,
        .d_warp_start_rows = d_warp_start_rows,
        .nrows = nrows,
        .nnz = csr_row_ptr.back(),
        .chunk_count = chunk_count,
        .pair_bits = pair_bits,
        .delta_bits = delta_bits,
        .value_bits = value_bits,
        .chunk_words = chunk_words,
        .delta_table_size = (word_t)delta_decode_table.size(),
        .value_table_size = (word_t)value_decode_table.size()
    };

    return RETURN_SUCCESS;
}

int destroy_rank_fixed_matrix(rank_fixed_spmat_t& rank_fixed_mat) {
    CHECK_CUDA(cudaFree(rank_fixed_mat.d_delta_decode_table));
    CHECK_CUDA(cudaFree(rank_fixed_mat.d_value_decode_table));
    word_t* d_stream;
    CHECK_CUDA(cudaMemcpy(&d_stream, rank_fixed_mat.d_streams, sizeof(word_t*), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_stream));
    CHECK_CUDA(cudaFree(rank_fixed_mat.d_streams));
    CHECK_CUDA(cudaFree(rank_fixed_mat.d_csr_row_ptr));
    CHECK_CUDA(cudaFree(rank_fixed_mat.d_warp_start_rows));
    return RETURN_SUCCESS;
}
