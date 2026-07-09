#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <execution>
#include <iostream>
#include <limits>
#include <unordered_map>
#include <vector>

#include "CSR-dtANS/rank_row_delta_matrix.hpp"
#include "CUDA/cuda_helpers.hpp"
#include "check.hpp"
#include "data_structures/counting_iterator.hpp"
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

struct row_delta_entry_t {
    index_t row_delta;
    index_t col;
    value_t value;
};

word_t row_delta_pairs_per_word(const word_t pair_bits) {
    if (pair_bits == 0) return 1;
    return (8 * sizeof(word_t)) / pair_bits;
}

bool row_delta_pair_bits_is_supported(const word_t pair_bits) {
    return pair_bits == 0 || pair_bits == 1 || pair_bits == 2 || pair_bits == 4 || pair_bits == 8 || pair_bits == 16 || pair_bits == 32;
}

bool row_delta_is_power_of_two(const word_t value) {
    return value != 0 && (value & (value - 1)) == 0;
}

word_t row_delta_log2(const word_t value) {
    word_t bits = 0;
    word_t x = value;
    while (x > 1) {
        x >>= 1;
        bits++;
    }
    return bits;
}

uint64_t row_delta_max_rank(const word_t bits) {
    return bits == 32 ? WORD_T_MAX : ((1ULL << bits) - 1);
}

size_t row_delta_ceil_div(const size_t value, const size_t divisor) {
    return (value + divisor - 1) / divisor;
}

int validate_row_delta_config(const word_t pair_bits, const word_t rows_per_warp, const word_t delta_bits, const word_t value_bits) {
    if (!row_delta_pair_bits_is_supported(pair_bits)) {
        std::cerr << "rank row-delta requires pair_bits in {1,2,4,8,16,32}, got " << pair_bits << std::endl;
        return RETURN_ERROR;
    }
    if (!row_delta_is_power_of_two(rows_per_warp) || rows_per_warp > WARP_SIZE) {
        std::cerr << "rank row-delta requires rows_per_warp to be a power of two in [1,32], got "
                  << rows_per_warp << std::endl;
        return RETURN_ERROR;
    }
    const word_t row_bits = row_delta_log2(rows_per_warp);
    if (row_bits > pair_bits || delta_bits > pair_bits || value_bits > pair_bits || delta_bits + value_bits + row_bits != pair_bits) {
        std::cerr << "rank row-delta" << pair_bits << " requires m+n+b == "
                  << pair_bits << ", got " << delta_bits << " + "
                  << value_bits << " + " << row_bits << std::endl;
        return RETURN_ERROR;
    }
    return RETURN_SUCCESS;
}

template <typename payload_t>
std::vector<ranked_payload_t<payload_t>> row_delta_rank_payloads_by_frequency(const std::vector<payload_t>& payloads) {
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
size_t row_delta_covered_payload_count(const std::vector<ranked_payload_t<payload_t>>& ranked, const word_t bits) {
    const size_t table_entries = std::min<uint64_t>(row_delta_max_rank(bits), ranked.size());
    size_t covered = 0;
    for (size_t i = 0; i < table_entries; i++) covered += ranked[i].frequency;
    return covered;
}

template <typename payload_t>
void row_delta_build_rank_tables(const std::vector<ranked_payload_t<payload_t>>& ranked, const word_t bits, std::vector<payload_t>& decode_table, rank_map_t<payload_t>& ranks) {
    const size_t table_entries = std::min<uint64_t>(row_delta_max_rank(bits), ranked.size());
    decode_table.assign(table_entries + 1, payload_t());
    ranks.clear();
    ranks.reserve(table_entries);
    for (size_t rank = 1; rank <= table_entries; rank++) {
        const payload_t payload = ranked[rank - 1].payload;
        decode_table[rank] = payload;
        ranks[payload] = (word_t)rank;
    }
}

void collect_row_delta_group_entries(
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_ind,
    const std::vector<value_t>& coo_val,
    const index_t nrows,
    const size_t group,
    const word_t rows_per_warp,
    std::vector<row_delta_entry_t>& entries
) {
    entries.clear();
    const size_t row_base = group * rows_per_warp;
    const size_t row_end = std::min((size_t)nrows, row_base + rows_per_warp);
    for (size_t row = row_base; row < row_end; row++) {
        for (size_t idx = csr_row_ptr[row]; idx < csr_row_ptr[row + 1]; idx++) {
            entries.push_back(row_delta_entry_t {
                .row_delta = (index_t)(row - row_base),
                .col = coo_col_ind[idx],
                .value = coo_val[idx]
            });
        }
    }
    std::sort(entries.begin(), entries.end(), [](const row_delta_entry_t& a, const row_delta_entry_t& b) {
        if (a.col != b.col) return a.col < b.col;
        return a.row_delta < b.row_delta;
    });
}

void row_delta_collect_payloads(
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_ind,
    const std::vector<value_t>& coo_val,
    const word_t rows_per_warp,
    std::vector<index_t>& col_deltas,
    std::vector<value_t>& values
) {
    const size_t group_count = row_delta_ceil_div((size_t)header.nrows, rows_per_warp);
    std::vector<row_delta_entry_t> entries;
    for (size_t group = 0; group < group_count; group++) {
        collect_row_delta_group_entries(csr_row_ptr, coo_col_ind, coo_val, header.nrows, group, rows_per_warp, entries);
        index_t previous_col = -1;
        for (const row_delta_entry_t& entry : entries) {
            col_deltas.push_back(entry.col - previous_col);
            values.push_back(entry.value);
            previous_col = entry.col;
        }
    }
}

void row_delta_pack_group(
    const std::vector<row_delta_entry_t>& entries,
    const rank_map_t<index_t>& delta_ranks,
    const rank_map_t<value_t>& value_ranks,
    const word_t pair_bits,
    const word_t delta_bits,
    const word_t value_bits,
    const word_t row_bits,
    std::vector<word_t>& out
) {
    const word_t pairs_per_word = row_delta_pairs_per_word(pair_bits);
    const size_t pairs_per_round = (size_t)WARP_SIZE * pairs_per_word;
    const bool has_base_words = pair_bits != 0;
    index_t previous_col_for_pack = -1;

    for (size_t round_begin = 0; round_begin < entries.size(); round_begin += pairs_per_round) {
        const size_t base_offset = out.size();
        if (has_base_words) out.resize(out.size() + WARP_SIZE, 0);
        for (word_t pair_id = 0; pair_id < pairs_per_word; pair_id++) {
            std::vector<index_t> lane_deltas(WARP_SIZE, 0);
            std::vector<value_word_t> lane_values(WARP_SIZE);
            std::vector<word_t> lane_delta_ranks(WARP_SIZE, 0);
            std::vector<word_t> lane_value_ranks(WARP_SIZE, 0);
            std::vector<bool> lane_active(WARP_SIZE, false);

            for (word_t lane = 0; lane < WARP_SIZE; lane++) {
                const size_t entry_index = round_begin + (size_t)pair_id * WARP_SIZE + lane;
                if (entry_index >= entries.size()) continue;
                lane_active[lane] = true;
                const row_delta_entry_t& entry = entries[entry_index];
                const index_t delta = entry.col - previous_col_for_pack;
                previous_col_for_pack = entry.col;
                lane_deltas[lane] = delta;
                lane_values[lane].value = entry.value;

                const auto delta_it = delta_ranks.find(delta);
                if (delta_it != delta_ranks.end()) lane_delta_ranks[lane] = delta_it->second;
                const auto value_it = value_ranks.find(entry.value);
                if (value_it != value_ranks.end()) lane_value_ranks[lane] = value_it->second;

                const word_t pair = (delta_bits == 0 ? 0 : (lane_delta_ranks[lane] << (value_bits + row_bits)))
                    | (value_bits == 0 ? 0 : (lane_value_ranks[lane] << row_bits))
                    | (word_t)entry.row_delta;
                if (has_base_words) {
                    if (pair_bits == 32) {
                        out[base_offset + lane] = pair;
                    } else {
                        out[base_offset + lane] |= pair << (pair_id * pair_bits);
                    }
                }
            }

            for (word_t lane = 0; lane < WARP_SIZE; lane++) {
                if (lane_active[lane] && (delta_bits == 0 || lane_delta_ranks[lane] == 0)) out.push_back(lane_deltas[lane]);
            }
            for (word_t value_word = 0; value_word < VALUE_SIZE_WORDS; value_word++) {
                for (word_t lane = 0; lane < WARP_SIZE; lane++) {
                    if (lane_active[lane] && (value_bits == 0 || lane_value_ranks[lane] == 0)) {
                        out.push_back(lane_values[lane].word[value_word]);
                    }
                }
            }
        }
    }
}

} // namespace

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
    size_t* escape_bytes,
    size_t* delta_escape_bytes,
    size_t* value_escape_bytes,
    rank8_compression_stats_t* stats
) {
    const word_t row_bits = row_delta_log2(rows_per_warp);
    if (delta_bits == RANK_AUTO_BITS && value_bits == RANK_AUTO_BITS) {
        const word_t payload_bits = pair_bits - row_bits;
        delta_bits = payload_bits / 2;
        value_bits = payload_bits - delta_bits;
    }
    CHECK_CALL(validate_row_delta_config(pair_bits, rows_per_warp, delta_bits, value_bits));
    assert(csr_row_ptr.size() == (size_t)header.nrows + 1);
    assert(coo_col_ind.size() == coo_val.size());
    assert(group_nnz.empty());

    std::vector<index_t> col_deltas;
    std::vector<value_t> values;
    col_deltas.reserve(coo_val.size());
    values.reserve(coo_val.size());
    {
        TimingContext timing("Collecting row-delta sorted payloads");
        row_delta_collect_payloads(header, csr_row_ptr, coo_col_ind, coo_val, rows_per_warp, col_deltas, values);
    }

    const auto ranked_deltas = row_delta_rank_payloads_by_frequency(col_deltas);
    const auto ranked_values = row_delta_rank_payloads_by_frequency(values);
    rank_map_t<index_t> delta_ranks;
    rank_map_t<value_t> value_ranks;
    row_delta_build_rank_tables(ranked_deltas, delta_bits, delta_decode_table, delta_ranks);
    row_delta_build_rank_tables(ranked_values, value_bits, value_decode_table, value_ranks);

    const size_t escaped_deltas = col_deltas.size() - row_delta_covered_payload_count(ranked_deltas, delta_bits);
    const size_t escaped_values = values.size() - row_delta_covered_payload_count(ranked_values, value_bits);
    const size_t delta_escape_bytes_local = escaped_deltas * sizeof(index_t);
    const size_t value_escape_bytes_local = escaped_values * sizeof(value_t);
    const size_t escape_bytes_local = delta_escape_bytes_local + value_escape_bytes_local;
    if (escape_bytes) *escape_bytes = escape_bytes_local;
    if (delta_escape_bytes) *delta_escape_bytes = delta_escape_bytes_local;
    if (value_escape_bytes) *value_escape_bytes = value_escape_bytes_local;

    const size_t group_count = row_delta_ceil_div((size_t)header.nrows, rows_per_warp);
    std::vector<std::vector<word_t>> group_streams(group_count);
    group_nnz.assign(group_count, 0);
    {
        TimingContext timing("Compressing using rank row-delta");
        std::for_each(std::execution::par_unseq, counting_iterator((size_t)0), counting_iterator(group_count),
            [&](const size_t group) {
                std::vector<row_delta_entry_t> entries;
                collect_row_delta_group_entries(csr_row_ptr, coo_col_ind, coo_val, header.nrows, group, rows_per_warp, entries);
                group_nnz[group] = (index_t)entries.size();
                row_delta_pack_group(entries, delta_ranks, value_ranks, pair_bits, delta_bits, value_bits, row_bits, group_streams[group]);
            }
        );
    }

    offsets.reserve(group_count + 1);
    offsets.push_back(0);
    size_t stream_words = 0;
    for (const std::vector<word_t>& group_data : group_streams) {
        stream_words += group_data.size();
        offsets.push_back(stream_words);
    }
    stream.reserve(stream_words == 0 ? 1 : stream_words);
    for (std::vector<word_t>& group_data : group_streams) stream.insert(stream.end(), group_data.begin(), group_data.end());
    if (stream.empty()) stream.push_back(0);

    const size_t stream_bytes = stream.size() * sizeof(word_t);
    const size_t offsets_bytes = offsets.size() * sizeof(word_t*);
    const size_t group_nnz_bytes = group_nnz.size() * sizeof(index_t);
    const size_t delta_table_bytes = delta_decode_table.size() * sizeof(index_t);
    const size_t value_table_bytes = value_decode_table.size() * sizeof(value_t);
    size = stream_bytes + offsets_bytes + group_nnz_bytes + delta_table_bytes + value_table_bytes;

    const word_t pairs_per_word = row_delta_pairs_per_word(pair_bits);
    size_t base_words = 0;
    if (pair_bits != 0) {
        const size_t pairs_per_round = (size_t)WARP_SIZE * pairs_per_word;
        for (const index_t nnz : group_nnz) {
            base_words += row_delta_ceil_div((size_t)nnz, pairs_per_round) * WARP_SIZE;
        }
    }
    const size_t escape_words = stream_words - base_words;

    if (stats) {
        stats->pair_bits = pair_bits;
        stats->delta_bits = delta_bits;
        stats->value_bits = value_bits;
        stats->escape_bytes = escape_bytes_local;
        stats->delta_escape_bytes = delta_escape_bytes_local;
        stats->value_escape_bytes = value_escape_bytes_local;
        stats->theoretical_base_words = pair_bits == 0 ? 0 : row_delta_ceil_div(coo_val.size(), pairs_per_word);
        stats->base_words = base_words;
        stats->packed_warp_ops = row_delta_ceil_div(stats->base_words, WARP_SIZE);
        stats->escape_warp_ops = row_delta_ceil_div(escape_words, WARP_SIZE);
        stats->selection_score = stats->packed_warp_ops + stats->escape_warp_ops;
        stats->model_score = stats->selection_score;
    }

    std::cerr << "rank row-delta size breakdown: rank" << pair_bits
              << " m=" << delta_bits
              << " n=" << value_bits
              << " b=" << row_bits
              << " rows_per_warp=" << rows_per_warp
              << " groups=" << group_count
              << " stream_words=" << stream.size()
              << " stream_bytes=" << stream_bytes
              << " escape_bytes=" << escape_bytes_local
              << " offsets_bytes=" << offsets_bytes
              << " group_nnz_bytes=" << group_nnz_bytes
              << " total_bytes=" << size
              << std::endl;
    return RETURN_SUCCESS;
}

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
) {
    CHECK_CALL(validate_row_delta_config(pair_bits, rows_per_warp, delta_bits, value_bits));
    const size_t group_count = row_delta_ceil_div((size_t)nrows, rows_per_warp);
    assert(offsets.size() == group_count + 1);
    assert(group_nnz.size() == group_count);

    word_t* d_stream;
    CHECK_CALL(copy_vector_to_device(d_stream, stream));

    std::vector<word_t*> streams_with_offset;
    streams_with_offset.reserve(offsets.size());
    for (const size_t offset : offsets) streams_with_offset.push_back(d_stream + offset);
    word_t** d_streams;
    CHECK_CALL(copy_vector_to_device(d_streams, streams_with_offset));

    index_t* d_group_nnz;
    CHECK_CALL(copy_vector_to_device(d_group_nnz, group_nnz));

    index_t* d_delta_decode_table;
    CHECK_CALL(copy_vector_to_device(d_delta_decode_table, delta_decode_table));

    value_t* d_value_decode_table;
    CHECK_CALL(copy_vector_to_device(d_value_decode_table, value_decode_table));

    rank_row_delta_mat = rank_row_delta_spmat_t {
        .d_delta_decode_table = d_delta_decode_table,
        .d_value_decode_table = d_value_decode_table,
        .d_streams = d_streams,
        .d_group_nnz = d_group_nnz,
        .nrows = nrows,
        .group_count = group_count,
        .pair_bits = pair_bits,
        .delta_bits = delta_bits,
        .value_bits = value_bits,
        .row_bits = row_delta_log2(rows_per_warp),
        .rows_per_warp = rows_per_warp,
        .delta_table_size = (word_t)delta_decode_table.size(),
        .value_table_size = (word_t)value_decode_table.size()
    };
    return RETURN_SUCCESS;
}

int destroy_rank_row_delta_matrix(rank_row_delta_spmat_t& rank_row_delta_mat) {
    CHECK_CUDA(cudaFree(rank_row_delta_mat.d_delta_decode_table));
    CHECK_CUDA(cudaFree(rank_row_delta_mat.d_value_decode_table));
    word_t* d_stream;
    CHECK_CUDA(cudaMemcpy(&d_stream, rank_row_delta_mat.d_streams, sizeof(word_t*), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_stream));
    CHECK_CUDA(cudaFree(rank_row_delta_mat.d_streams));
    CHECK_CUDA(cudaFree(rank_row_delta_mat.d_group_nnz));
    return RETURN_SUCCESS;
}
