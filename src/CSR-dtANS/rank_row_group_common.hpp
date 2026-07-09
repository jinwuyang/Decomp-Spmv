#ifndef RANK_ROW_GROUP_COMMON_HPP
#define RANK_ROW_GROUP_COMMON_HPP

#include <algorithm>
#include <array>
#include <cassert>
#include <execution>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include "CSR-dtANS/rank8_matrix.hpp"
#include "data_structures/counting_iterator.hpp"
#include "return_codes.h"
#include "timing_context.hpp"

namespace rank_row_group_common {

template <typename payload_t>
struct ranked_payload_t {
    payload_t payload;
    size_t frequency;
};

template <typename payload_t>
using rank_map_t = std::unordered_map<payload_t, word_t>;

inline size_t ceil_div(const size_t value, const size_t divisor) {
    return (value + divisor - 1) / divisor;
}

inline size_t align_up(const size_t value, const size_t alignment) {
    return ceil_div(value, alignment) * alignment;
}

inline bool pair_bits_supported(const word_t pair_bits) {
    return pair_bits == 0 || pair_bits == 1 || pair_bits == 2 || pair_bits == 4
        || pair_bits == 8 || pair_bits == 16 || pair_bits == 32;
}

inline word_t pairs_per_word(const word_t pair_bits) {
    return pair_bits == 0 ? 1 : (8 * sizeof(word_t) / pair_bits);
}

inline word_t bits_mask(const word_t bits) {
    return bits == 8 * sizeof(word_t) ? WORD_T_MAX : ((1U << bits) - 1);
}

inline uint64_t max_rank(const word_t bits) {
    return bits == 8 * sizeof(word_t) ? WORD_T_MAX : ((1ULL << bits) - 1);
}

inline int validate_bits(const word_t pair_bits, const word_t delta_bits, const word_t value_bits, const char* label) {
    if (!pair_bits_supported(pair_bits)) {
        std::cerr << label << " requires pair_bits in {0,1,2,4,8,16,32}, got "
                  << pair_bits << std::endl;
        return RETURN_ERROR;
    }
    if (delta_bits > pair_bits || value_bits > pair_bits || delta_bits + value_bits != pair_bits) {
        std::cerr << label << " requires delta_bits + value_bits == pair_bits, got "
                  << delta_bits << " + " << value_bits << " != " << pair_bits << std::endl;
        return RETURN_ERROR;
    }
    return RETURN_SUCCESS;
}

inline int delta_encode_columns(
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_ind,
    std::vector<index_t>& coo_col_delta_ind
) {
    if (csr_row_ptr.size() != (size_t)header.nrows + 1) return RETURN_ERROR;
    coo_col_delta_ind.assign(coo_col_ind.size(), 0);
    for (index_t row = 0; row < header.nrows; row++) {
        const size_t row_begin = csr_row_ptr[row];
        const size_t row_end = csr_row_ptr[(size_t)row + 1];
        if (row_begin == row_end) continue;
        coo_col_delta_ind[row_begin] = coo_col_ind[row_begin] + 1;
        for (size_t pos = row_begin + 1; pos < row_end; pos++) {
            coo_col_delta_ind[pos] = coo_col_ind[pos] - coo_col_ind[pos - 1];
        }
    }
    return RETURN_SUCCESS;
}

template <typename payload_t>
std::vector<ranked_payload_t<payload_t>> rank_payloads_by_frequency(const std::vector<payload_t>& payloads) {
    std::unordered_map<payload_t, size_t> frequencies;
    frequencies.reserve(payloads.size());
    for (const payload_t& payload : payloads) frequencies[payload]++;

    std::vector<ranked_payload_t<payload_t>> ranked;
    ranked.reserve(frequencies.size());
    for (const auto& [payload, frequency] : frequencies) ranked.push_back({payload, frequency});
    std::sort(ranked.begin(), ranked.end(), [](const ranked_payload_t<payload_t>& a, const ranked_payload_t<payload_t>& b) {
        if (a.frequency != b.frequency) return a.frequency > b.frequency;
        return a.payload < b.payload;
    });
    return ranked;
}

template <typename payload_t>
size_t covered_payload_count(const std::vector<ranked_payload_t<payload_t>>& ranked, const word_t bits) {
    const size_t entries = std::min<uint64_t>(max_rank(bits), ranked.size());
    size_t covered = 0;
    for (size_t i = 0; i < entries; i++) covered += ranked[i].frequency;
    return covered;
}

template <typename payload_t>
void build_tables(
    const std::vector<ranked_payload_t<payload_t>>& ranked,
    const word_t bits,
    std::vector<payload_t>& decode_table,
    rank_map_t<payload_t>& ranks
) {
    const size_t entries = std::min<uint64_t>(max_rank(bits), ranked.size());
    decode_table.assign(entries + 1, payload_t());
    ranks.clear();
    if (entries == 0) return;
    ranks.reserve(entries);
    for (size_t rank = 1; rank <= entries; rank++) {
        const payload_t payload = ranked[rank - 1].payload;
        decode_table[rank] = payload;
        ranks[payload] = (word_t)rank;
    }
}

inline size_t decode_table_entries(const size_t ranked_size, const word_t bits) {
    return std::min<uint64_t>(max_rank(bits), ranked_size) + 1;
}

template <size_t GROUP_THREADS>
struct access_stats_t {
    size_t base_words = 0;
    size_t base_128b_ops = 0;
    size_t escape_128b_ops = 0;
    size_t delta_escape_128b_ops = 0;
    size_t value_escape_128b_ops = 0;
    size_t pair_slot_ops = 0;
    size_t active_pair_ops = 0;
};

struct pair_encoding_t {
    word_t pair = 0;
    word_t delta_rank = 0;
    word_t value_rank = 0;
    index_t delta = 0;
    value_word_t value { .value = value_t() };
};

inline pair_encoding_t encode_pair(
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
    const word_t value_mask = bits_mask(value_bits);
    word_t pair = value_rank & value_mask;
    if (value_bits < 8 * sizeof(word_t)) pair |= delta_rank << value_bits;
    return pair_encoding_t {
        .pair = pair,
        .delta_rank = delta_rank,
        .value_rank = value_rank,
        .delta = delta,
        .value = value_word_t { .value = value }
    };
}

template <size_t GROUP_THREADS>
void append_row_stream(
    const size_t row,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_delta_ind,
    const std::vector<value_t>& coo_val,
    const rank_map_t<index_t>& delta_ranks,
    const rank_map_t<value_t>& value_ranks,
    const word_t pair_bits,
    const word_t value_bits,
    std::vector<word_t>& stream,
    access_stats_t<GROUP_THREADS>& stats
) {
    constexpr size_t GROUP_WARPS = GROUP_THREADS / WARP_SIZE;
    const size_t row_begin = csr_row_ptr[row];
    const size_t row_end = csr_row_ptr[row + 1];
    const size_t row_len = row_end - row_begin;
    const size_t row_stream_begin = stream.size();
    stats.active_pair_ops += row_len;

    if constexpr (GROUP_THREADS > WARP_SIZE) {
        stream.resize(stream.size() + 1 + GROUP_WARPS, 0);
    }

    if (pair_bits == 0) {
        std::array<std::vector<word_t>, GROUP_WARPS> warp_escape_words;
        const size_t rounds = ceil_div(row_len, GROUP_THREADS);
        for (size_t round = 0; round < rounds; round++) {
            for (size_t warp = 0; warp < GROUP_WARPS; warp++) {
                for (word_t lane = 0; lane < WARP_SIZE; lane++) {
                    const size_t local_thread = warp * WARP_SIZE + lane;
                    const size_t element = round * GROUP_THREADS + local_thread;
                    if (element < row_len) {
                        warp_escape_words[warp].push_back(coo_col_delta_ind[row_begin + element]);
                    }
                }
                for (word_t value_word = 0; value_word < VALUE_SIZE_WORDS; value_word++) {
                    for (word_t lane = 0; lane < WARP_SIZE; lane++) {
                        const size_t local_thread = warp * WARP_SIZE + lane;
                        const size_t element = round * GROUP_THREADS + local_thread;
                        if (element < row_len) {
                            const value_word_t value { .value = coo_val[row_begin + element] };
                            warp_escape_words[warp].push_back(value.word[value_word]);
                        }
                    }
                }
            }
        }

        if constexpr (GROUP_THREADS == WARP_SIZE) {
            stream.insert(stream.end(), warp_escape_words[0].cbegin(), warp_escape_words[0].cend());
        } else {
            for (size_t warp = 0; warp < GROUP_WARPS; warp++) {
                stream[row_stream_begin + 1 + warp] = (word_t)(stream.size() - row_stream_begin);
                stream.insert(stream.end(), warp_escape_words[warp].cbegin(), warp_escape_words[warp].cend());
            }
        }
        stats.delta_escape_128b_ops += rounds * GROUP_WARPS;
        stats.value_escape_128b_ops += rounds * GROUP_WARPS * VALUE_SIZE_WORDS;
        stats.escape_128b_ops += rounds * GROUP_WARPS * (1 + VALUE_SIZE_WORDS);
        stats.pair_slot_ops += rounds * GROUP_THREADS;
        return;
    }

    const word_t ppw = pairs_per_word(pair_bits);
    const size_t base_words = ceil_div(row_len, ppw);
    const size_t base_words_padded = align_up(base_words, GROUP_THREADS);
    const size_t base_rounds = base_words_padded / GROUP_THREADS;
    std::vector<word_t> base(base_words_padded, 0);
    std::array<std::vector<word_t>, GROUP_WARPS> warp_escape_words;

    for (size_t round = 0; round < base_rounds; round++) {
        for (word_t pair_id = 0; pair_id < ppw; pair_id++) {
            for (size_t warp = 0; warp < GROUP_WARPS; warp++) {
                bool saw_delta_escape = false;
                bool saw_value_escape = false;
                for (word_t lane = 0; lane < WARP_SIZE; lane++) {
                    const size_t local_thread = warp * WARP_SIZE + lane;
                    const size_t word_idx = round * GROUP_THREADS + local_thread;
                    const size_t element = word_idx * ppw + pair_id;
                    if (word_idx >= base_words || element >= row_len) continue;

                    const pair_encoding_t encoding = encode_pair(
                        coo_col_delta_ind[row_begin + element],
                        coo_val[row_begin + element],
                        delta_ranks,
                        value_ranks,
                        value_bits
                    );
                    if (pair_bits == 8 * sizeof(word_t)) {
                        base[word_idx] = encoding.pair;
                    } else {
                        base[word_idx] |= encoding.pair << (pair_id * pair_bits);
                    }
                    if (encoding.delta_rank == 0) {
                        saw_delta_escape = true;
                        warp_escape_words[warp].push_back(encoding.delta);
                    }
                }
                for (word_t value_word = 0; value_word < VALUE_SIZE_WORDS; value_word++) {
                    for (word_t lane = 0; lane < WARP_SIZE; lane++) {
                        const size_t local_thread = warp * WARP_SIZE + lane;
                        const size_t word_idx = round * GROUP_THREADS + local_thread;
                        const size_t element = word_idx * ppw + pair_id;
                        if (word_idx >= base_words || element >= row_len) continue;
                        const pair_encoding_t encoding = encode_pair(
                            coo_col_delta_ind[row_begin + element],
                            coo_val[row_begin + element],
                            delta_ranks,
                            value_ranks,
                            value_bits
                        );
                        if (encoding.value_rank == 0) {
                            saw_value_escape = true;
                            warp_escape_words[warp].push_back(encoding.value.word[value_word]);
                        }
                    }
                }
                if (saw_delta_escape) {
                    stats.delta_escape_128b_ops++;
                    stats.escape_128b_ops++;
                }
                if (saw_value_escape) {
                    stats.value_escape_128b_ops += VALUE_SIZE_WORDS;
                    stats.escape_128b_ops += VALUE_SIZE_WORDS;
                }
            }
        }
    }

    if constexpr (GROUP_THREADS > WARP_SIZE) {
        stream[row_stream_begin] = (word_t)base_words_padded;
    }
    stream.insert(stream.end(), base.cbegin(), base.cend());
    if constexpr (GROUP_THREADS == WARP_SIZE) {
        stream.insert(stream.end(), warp_escape_words[0].cbegin(), warp_escape_words[0].cend());
    } else {
        for (size_t warp = 0; warp < GROUP_WARPS; warp++) {
            stream[row_stream_begin + 1 + warp] = (word_t)(stream.size() - row_stream_begin);
            stream.insert(stream.end(), warp_escape_words[warp].cbegin(), warp_escape_words[warp].cend());
        }
    }

    stats.base_words += base_words_padded;
    stats.base_128b_ops += base_words_padded / WARP_SIZE;
    stats.pair_slot_ops += base_words * ppw;
}

template <size_t GROUP_THREADS>
access_stats_t<GROUP_THREADS> count_escape_ops(
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_delta_ind,
    const std::vector<value_t>& coo_val,
    const rank_map_t<index_t>& delta_ranks,
    const rank_map_t<value_t>& value_ranks,
    const word_t pair_bits,
    const word_t value_bits
) {
    constexpr size_t GROUP_WARPS = GROUP_THREADS / WARP_SIZE;
    access_stats_t<GROUP_THREADS> stats;
    for (size_t row = 0; row < (size_t)header.nrows; row++) {
        const size_t row_begin = csr_row_ptr[row];
        const size_t row_len = csr_row_ptr[row + 1] - row_begin;
        stats.active_pair_ops += row_len;
        if (pair_bits == 0) {
            const size_t rounds = ceil_div(row_len, GROUP_THREADS);
            stats.delta_escape_128b_ops += rounds * GROUP_WARPS;
            stats.value_escape_128b_ops += rounds * GROUP_WARPS * VALUE_SIZE_WORDS;
            stats.escape_128b_ops += rounds * GROUP_WARPS * (1 + VALUE_SIZE_WORDS);
            stats.pair_slot_ops += rounds * GROUP_THREADS;
            continue;
        }

        const word_t ppw = pairs_per_word(pair_bits);
        const size_t base_words = ceil_div(row_len, ppw);
        const size_t base_words_padded = align_up(base_words, GROUP_THREADS);
        stats.base_words += base_words_padded;
        stats.base_128b_ops += base_words_padded / WARP_SIZE;
        stats.pair_slot_ops += base_words * ppw;

        const size_t rounds = base_words_padded / GROUP_THREADS;
        for (size_t round = 0; round < rounds; round++) {
            for (word_t pair_id = 0; pair_id < ppw; pair_id++) {
                for (size_t warp = 0; warp < GROUP_WARPS; warp++) {
                    bool saw_delta_escape = false;
                    bool saw_value_escape = false;
                    for (word_t lane = 0; lane < WARP_SIZE; lane++) {
                        const size_t local_thread = warp * WARP_SIZE + lane;
                        const size_t word_idx = round * GROUP_THREADS + local_thread;
                        const size_t element = word_idx * ppw + pair_id;
                        if (word_idx >= base_words || element >= row_len) continue;
                        const index_t delta = coo_col_delta_ind[row_begin + element];
                        const value_t value = coo_val[row_begin + element];
                        saw_delta_escape |= delta_ranks.find(delta) == delta_ranks.end();
                        saw_value_escape |= value_ranks.find(value) == value_ranks.end();
                    }
                    if (saw_delta_escape) {
                        stats.delta_escape_128b_ops++;
                        stats.escape_128b_ops++;
                    }
                    if (saw_value_escape) {
                        stats.value_escape_128b_ops += VALUE_SIZE_WORDS;
                        stats.escape_128b_ops += VALUE_SIZE_WORDS;
                    }
                }
            }
        }
    }
    return stats;
}

template <size_t GROUP_THREADS>
void tune_bits(
    const std::vector<ranked_payload_t<index_t>>& ranked_deltas,
    const std::vector<ranked_payload_t<value_t>>& ranked_values,
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_delta_ind,
    const std::vector<value_t>& coo_val,
    const word_t pair_bits,
    word_t& delta_bits,
    word_t& value_bits
) {
    size_t best_score = std::numeric_limits<size_t>::max();
    size_t best_escape_bytes = std::numeric_limits<size_t>::max();
    word_t best_delta_bits = pair_bits / 2;
    for (word_t candidate_delta_bits = 0; candidate_delta_bits <= pair_bits; candidate_delta_bits++) {
        const word_t candidate_value_bits = pair_bits - candidate_delta_bits;
        std::vector<index_t> delta_decode_table;
        std::vector<value_t> value_decode_table;
        rank_map_t<index_t> delta_ranks;
        rank_map_t<value_t> value_ranks;
        build_tables(ranked_deltas, candidate_delta_bits, delta_decode_table, delta_ranks);
        build_tables(ranked_values, candidate_value_bits, value_decode_table, value_ranks);
        const access_stats_t<GROUP_THREADS> access = count_escape_ops<GROUP_THREADS>(
            header,
            csr_row_ptr,
            coo_col_delta_ind,
            coo_val,
            delta_ranks,
            value_ranks,
            pair_bits,
            candidate_value_bits
        );
        const size_t escaped_deltas = coo_col_delta_ind.size() - covered_payload_count(ranked_deltas, candidate_delta_bits);
        const size_t escaped_values = coo_val.size() - covered_payload_count(ranked_values, candidate_value_bits);
        const size_t escape_bytes = escaped_deltas * sizeof(index_t) + escaped_values * sizeof(value_t);
        const size_t score = access.base_128b_ops + access.escape_128b_ops;
        const word_t default_delta = pair_bits / 2;
        const word_t best_dist = best_delta_bits > default_delta ? best_delta_bits - default_delta : default_delta - best_delta_bits;
        const word_t cand_dist = candidate_delta_bits > default_delta ? candidate_delta_bits - default_delta : default_delta - candidate_delta_bits;
        if (score < best_score
            || (score == best_score && escape_bytes < best_escape_bytes)
            || (score == best_score && escape_bytes == best_escape_bytes && cand_dist < best_dist)) {
            best_score = score;
            best_escape_bytes = escape_bytes;
            best_delta_bits = candidate_delta_bits;
        }
    }
    delta_bits = best_delta_bits;
    value_bits = pair_bits - delta_bits;
}

template <size_t GROUP_THREADS>
int prepare_matrix(
    const char* label,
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
    size_t* escape_bytes,
    size_t* delta_escape_bytes,
    size_t* value_escape_bytes,
    rank8_compression_stats_t* stats
) {
    const bool auto_bits = delta_bits == RANK_AUTO_BITS && value_bits == RANK_AUTO_BITS;
    if (!auto_bits) {
        const int status = validate_bits(pair_bits, delta_bits, value_bits, label);
        if (status != RETURN_SUCCESS) return status;
    } else if (!pair_bits_supported(pair_bits)) {
        const int status = validate_bits(pair_bits, 0, 0, label);
        if (status != RETURN_SUCCESS) return status;
    }
    assert(row_lengths.size() == (size_t)header.nrows);
    assert(csr_row_ptr.size() == (size_t)header.nrows + 1);
    assert(coo_col_ind.size() == coo_val.size());
    assert(stream.empty());
    assert(offsets.empty());

    std::vector<index_t> coo_col_delta_ind;
    {
        TimingContext timing(std::string("Delta encoding columns for ") + label);
        const int status = delta_encode_columns(header, csr_row_ptr, coo_col_ind, coo_col_delta_ind);
        if (status != RETURN_SUCCESS) return status;
    }

    std::vector<ranked_payload_t<index_t>> ranked_deltas;
    {
        TimingContext timing(std::string("Ranking ") + label + " deltas");
        ranked_deltas = rank_payloads_by_frequency(coo_col_delta_ind);
    }
    std::vector<ranked_payload_t<value_t>> ranked_values;
    {
        TimingContext timing(std::string("Ranking ") + label + " values");
        ranked_values = rank_payloads_by_frequency(coo_val);
    }

    if (auto_bits) {
        TimingContext timing(std::string("Auto-tuning ") + label + " bit split");
        tune_bits<GROUP_THREADS>(
            ranked_deltas,
            ranked_values,
            header,
            csr_row_ptr,
            coo_col_delta_ind,
            coo_val,
            pair_bits,
            delta_bits,
            value_bits
        );
    }
    {
        const int status = validate_bits(pair_bits, delta_bits, value_bits, label);
        if (status != RETURN_SUCCESS) return status;
    }

    rank_map_t<index_t> delta_ranks;
    rank_map_t<value_t> value_ranks;
    {
        TimingContext timing(std::string("Building ") + label + " delta table");
        build_tables(ranked_deltas, delta_bits, delta_decode_table, delta_ranks);
    }
    {
        TimingContext timing(std::string("Building ") + label + " value table");
        build_tables(ranked_values, value_bits, value_decode_table, value_ranks);
    }

    const size_t escaped_deltas = coo_col_delta_ind.size() - covered_payload_count(ranked_deltas, delta_bits);
    const size_t escaped_values = coo_val.size() - covered_payload_count(ranked_values, value_bits);
    const size_t delta_escape_bytes_local = escaped_deltas * sizeof(index_t);
    const size_t value_escape_bytes_local = escaped_values * sizeof(value_t);
    const size_t escape_bytes_local = delta_escape_bytes_local + value_escape_bytes_local;
    if (escape_bytes) *escape_bytes = escape_bytes_local;
    if (delta_escape_bytes) *delta_escape_bytes = delta_escape_bytes_local;
    if (value_escape_bytes) *value_escape_bytes = value_escape_bytes_local;

    access_stats_t<GROUP_THREADS> access;
    {
        TimingContext timing(std::string("Compressing using ") + label);
        offsets.reserve((size_t)header.nrows + 1);
        offsets.push_back(0);
        for (size_t row = 0; row < (size_t)header.nrows; row++) {
            append_row_stream<GROUP_THREADS>(
                row,
                csr_row_ptr,
                coo_col_delta_ind,
                coo_val,
                delta_ranks,
                value_ranks,
                pair_bits,
                value_bits,
                stream,
                access
            );
            offsets.push_back(stream.size());
        }
    }

    const size_t stream_bytes = stream.size() * sizeof(word_t);
    const size_t offsets_bytes = offsets.size() * sizeof(word_t*);
    const size_t csr_row_ptr_bytes = csr_row_ptr.size() * sizeof(index_t);
    const size_t delta_table_bytes = delta_decode_table.size() * sizeof(index_t);
    const size_t value_table_bytes = value_decode_table.size() * sizeof(value_t);
    size = stream_bytes + offsets_bytes + csr_row_ptr_bytes + delta_table_bytes + value_table_bytes;

    if (stats) {
        stats->pair_bits = pair_bits;
        stats->delta_bits = delta_bits;
        stats->value_bits = value_bits;
        stats->escape_bytes = escape_bytes_local;
        stats->delta_escape_bytes = delta_escape_bytes_local;
        stats->value_escape_bytes = value_escape_bytes_local;
        stats->theoretical_base_words = pair_bits == 0 ? 0 : ceil_div(coo_col_delta_ind.size(), pairs_per_word(pair_bits));
        stats->base_words = access.base_words;
        stats->header_warp_ops = ceil_div(csr_row_ptr_bytes + offsets_bytes, 128);
        stats->packed_warp_ops = access.base_128b_ops;
        stats->delta_escape_warp_ops = access.delta_escape_128b_ops;
        stats->value_escape_warp_ops = access.value_escape_128b_ops;
        stats->escape_warp_ops = access.escape_128b_ops;
        stats->pair_slot_ops = access.pair_slot_ops;
        stats->active_pair_ops = access.active_pair_ops;
        stats->selection_score = stats->header_warp_ops + access.base_128b_ops + access.escape_128b_ops;
        stats->model_score = stats->selection_score;
    }

    std::cerr << label << " size breakdown: m=" << delta_bits
              << " n=" << value_bits
              << " group_threads=" << GROUP_THREADS
              << " stream_words=" << stream.size()
              << " stream_bytes=" << stream_bytes
              << " base_words=" << access.base_words
              << " base_128B_ops=" << access.base_128b_ops
              << " escape_128B_ops=" << access.escape_128b_ops
              << " offsets_bytes=" << offsets_bytes
              << " csr_row_ptr_bytes=" << csr_row_ptr_bytes
              << " delta_table_entries=" << delta_decode_table.size()
              << " value_table_entries=" << value_decode_table.size()
              << " total_bytes=" << size
              << std::endl;
    return RETURN_SUCCESS;
}

} // namespace rank_row_group_common

#endif // RANK_ROW_GROUP_COMMON_HPP
