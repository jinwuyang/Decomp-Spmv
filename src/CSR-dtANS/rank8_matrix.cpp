#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdlib>
#include <execution>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <unordered_map>
#include <vector>

#include "CSR-dtANS/rank8_matrix.hpp"
#include "CUDA/cuda_helpers.hpp"
#include "check.hpp"
#include "data_structures/counting_iterator.hpp"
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

word_t rank_pairs_per_word(const word_t pair_bits) {
    assert(pair_bits > 0);
    assert(8 * sizeof(word_t) % pair_bits == 0);
    return 8 * sizeof(word_t) / pair_bits;
}

bool rank_has_packed_base_words(const word_t pair_bits) {
    return pair_bits != 0;
}

word_t rank_bits_mask(const word_t bits) {
    assert(bits <= 8 * sizeof(word_t));
    return bits == 8 * sizeof(word_t) ? WORD_T_MAX : ((1U << bits) - 1);
}

uint64_t rank_max_rank(const word_t bits) {
    assert(bits <= 8 * sizeof(word_t));
    return bits == 8 * sizeof(word_t) ? WORD_T_MAX : ((1ULL << bits) - 1);
}

template <typename payload_t>
std::vector<ranked_payload_t<payload_t>> rank_payloads_by_frequency(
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
size_t covered_payload_count(
    const std::vector<ranked_payload_t<payload_t>>& ranked_payloads,
    const word_t bits
) {
    assert(bits <= 8 * sizeof(word_t));
    const uint64_t max_rank = rank_max_rank(bits);
    const size_t table_entries = std::min<uint64_t>(max_rank, ranked_payloads.size());

    size_t covered = 0;
    for (size_t rank = 0; rank < table_entries; rank++) {
        covered += ranked_payloads[rank].frequency;
    }
    return covered;
}

template <typename payload_t>
size_t rank_decode_table_entries(
    const std::vector<ranked_payload_t<payload_t>>& ranked_payloads,
    const word_t bits
) {
    assert(bits <= 8 * sizeof(word_t));
    return std::min<uint64_t>(rank_max_rank(bits), ranked_payloads.size()) + 1;
}

template <typename payload_t>
void build_rank_tables_from_ranking(
    const std::vector<ranked_payload_t<payload_t>>& ranked_payloads,
    const std::vector<payload_t>& payloads,
    const word_t bits,
    std::vector<payload_t>& decode_table,
    rank_map_t<payload_t>& ranks
) {
    assert(bits <= 8 * sizeof(word_t));
    assert(decode_table.empty());
    assert(ranks.empty());

    const uint64_t max_rank = rank_max_rank(bits);
    const size_t table_entries = std::min<uint64_t>(max_rank, ranked_payloads.size());
    decode_table.assign(table_entries + 1, payload_t());
    if (table_entries == 0 || payloads.empty()) return;

    ranks.reserve(table_entries);
    for (size_t rank = 1; rank <= table_entries; rank++) {
        const payload_t payload = ranked_payloads[rank - 1].payload;
        decode_table[rank] = payload;
        ranks[payload] = (word_t)rank;
    }
}

enum class rank8_stream_word_kind_t {
    header,
    base,
    delta_escape,
    value_escape
};

struct rank8_stream_word_t {
    std::optional<word_t> value;
    rank8_stream_word_kind_t kind;
};

struct rank8_access_stats_t {
    size_t base_words = 0;
    size_t header_warp_ops = 0;
    size_t packed_warp_ops = 0;
    size_t escape_warp_ops = 0;
    size_t delta_escape_warp_ops = 0;
    size_t value_escape_warp_ops = 0;
    size_t pair_slot_ops = 0;
    size_t active_pair_ops = 0;
    size_t x_read_128b_ops = 0;
};

inline std::optional<word_t> rank8_optional_word(const bool write, const word_t value) {
    if (write) return value;
    return std::nullopt;
}

inline void pack_rank8_value_escape(std::vector<rank8_stream_word_t>& data, const value_t value, const bool escaped) {
    value_word_t value_word { .value = value };
    for (word_t i = 0; i < VALUE_SIZE_WORDS; i++) {
        data.push_back({
            .value = rank8_optional_word(escaped, value_word.word[i]),
            .kind = rank8_stream_word_kind_t::value_escape
        });
    }
}

inline void pack_rank8_delta_escape(std::vector<rank8_stream_word_t>& data, const index_t delta, const bool escaped) {
    data.push_back({
        .value = rank8_optional_word(escaped, delta),
        .kind = rank8_stream_word_kind_t::delta_escape
    });
}

template<typename delta_container_t, typename value_container_t>
void rank8_pack_pair_data(
    const delta_container_t& deltas,
    const value_container_t& values,
    const rank_map_t<index_t>& delta_ranks,
    const rank_map_t<value_t>& value_ranks,
    const word_t pair_bits,
    const word_t delta_bits,
    const word_t value_bits,
    std::vector<rank8_stream_word_t>& thread_data
) {
    assert(deltas.size() == values.size());
    if (deltas.empty()) return;

    if (!rank_has_packed_base_words(pair_bits)) {
        auto deltas_cit = deltas.cbegin();
        auto values_cit = values.cbegin();
        for (; deltas_cit != deltas.cend(); deltas_cit++, values_cit++) {
            pack_rank8_delta_escape(thread_data, *deltas_cit, true);
            pack_rank8_value_escape(thread_data, *values_cit, true);
        }
        return;
    }

    const word_t pairs_per_word = rank_pairs_per_word(pair_bits);
    const word_t value_mask = rank_bits_mask(value_bits);
    auto deltas_cit = deltas.cbegin();
    auto values_cit = values.cbegin();

    while (deltas_cit != deltas.cend()) {
        word_t packed_word = 0;
        word_t pair_count = 0;
        auto group_delta_begin = deltas_cit;
        auto group_value_begin = values_cit;

        for (; pair_count < pairs_per_word && deltas_cit != deltas.cend(); pair_count++, deltas_cit++, values_cit++) {
            const auto delta_it = delta_ranks.find(*deltas_cit);
            const auto value_it = value_ranks.find(*values_cit);
            const word_t delta_rank = delta_it == delta_ranks.end() ? 0 : delta_it->second;
            const word_t value_rank = value_it == value_ranks.end() ? 0 : value_it->second;
            word_t pair = value_rank & value_mask;
            if (delta_bits) pair |= delta_rank << value_bits;
            packed_word |= pair << (pair_count * pair_bits);
        }

        thread_data.push_back({
            .value = packed_word,
            .kind = rank8_stream_word_kind_t::base
        });

        auto group_delta_it = group_delta_begin;
        auto group_value_it = group_value_begin;
        for (word_t pair = 0; pair < pair_count; pair++, group_delta_it++, group_value_it++) {
            const bool delta_escaped = delta_ranks.find(*group_delta_it) == delta_ranks.end();
            const bool value_escaped = value_ranks.find(*group_value_it) == value_ranks.end();
            pack_rank8_delta_escape(thread_data, *group_delta_it, delta_escaped);
            pack_rank8_value_escape(thread_data, *group_value_it, value_escaped);
        }
    }
}

void rank8_pack_thread_rows_data(
    const size_t first_row_pos,
    const word_t rows_per_thread,
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& row_lengths,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_delta_ind,
    const std::vector<value_t>& coo_val,
    const std::vector<index_t>& permutation,
    const rank_map_t<index_t>& delta_ranks,
    const rank_map_t<value_t>& value_ranks,
    const word_t pair_bits,
    const word_t delta_bits,
    const word_t value_bits,
    std::vector<rank8_stream_word_t>& thread_data
) {
    assert(thread_data.empty());

    size_t total_length = 0;
    std::array<index_t, 8> rows {};
    std::array<word_t, 8> lengths {};
    for (word_t local_row = 0; local_row < rows_per_thread; local_row++) {
        const size_t row_pos = first_row_pos + local_row;
        if (row_pos < (size_t)header.nrows) {
            const index_t row = permutation[row_pos];
            rows[local_row] = row;
            lengths[local_row] = row_lengths[row];
            total_length += lengths[local_row];
        }
        thread_data.push_back({
            .value = lengths[local_row],
            .kind = rank8_stream_word_kind_t::header
        });
    }

    if (total_length == 0) return;

    std::vector<index_t> deltas;
    std::vector<value_t> values;
    deltas.reserve(total_length);
    values.reserve(total_length);
    for (word_t local_row = 0; local_row < rows_per_thread; local_row++) {
        const index_t row_length = lengths[local_row];
        if (row_length == 0) continue;
        const index_t row = rows[local_row];
        const size_t row_begin = csr_row_ptr[row];
        deltas.insert(deltas.end(), coo_col_delta_ind.cbegin() + row_begin, coo_col_delta_ind.cbegin() + row_begin + row_length);
        values.insert(values.end(), coo_val.cbegin() + row_begin, coo_val.cbegin() + row_begin + row_length);
    }

    rank8_pack_pair_data(deltas, values, delta_ranks, value_ranks, pair_bits, delta_bits, value_bits, thread_data);
}

void rank8_interleave_warp_data(
    const std::vector<std::vector<rank8_stream_word_t>>& threads_data,
    std::vector<word_t>* warp_data,
    rank8_access_stats_t* stats
) {
    assert(threads_data.size() == WARP_SIZE);

    word_t longest_stream = 0;
    word_t stream_sum = 0;
    for (const std::vector<rank8_stream_word_t>& thread_data : threads_data) {
        longest_stream = std::max(longest_stream, (word_t)thread_data.size());
        stream_sum += thread_data.size();
    }

    if (warp_data) warp_data->reserve(warp_data->size() + stream_sum);
    for (size_t i = 0; i < longest_stream; i++) {
        bool saw_header = false;
        bool saw_base = false;
        bool saw_delta_escape = false;
        bool saw_value_escape = false;
        for (int thread = 0; thread < WARP_SIZE; thread++) {
            if (i < threads_data[thread].size() && threads_data[thread][i].value.has_value()) {
                const rank8_stream_word_t& word = threads_data[thread][i];
                if (warp_data) warp_data->push_back(word.value.value());
                switch (word.kind) {
                    case rank8_stream_word_kind_t::header:
                        saw_header = true;
                        if (stats) stats->base_words++;
                        break;
                    case rank8_stream_word_kind_t::base:
                        saw_base = true;
                        if (stats) stats->base_words++;
                        break;
                    case rank8_stream_word_kind_t::delta_escape:
                        saw_delta_escape = true;
                        break;
                    case rank8_stream_word_kind_t::value_escape:
                        saw_value_escape = true;
                        break;
                }
            }
        }
        if (stats) {
            if (saw_header) stats->header_warp_ops++;
            if (saw_base) stats->packed_warp_ops++;
            if (saw_delta_escape) stats->delta_escape_warp_ops++;
            if (saw_value_escape) stats->value_escape_warp_ops++;
        }
    }

    if (stats) stats->escape_warp_ops = stats->delta_escape_warp_ops + stats->value_escape_warp_ops;
    if (warp_data) assert(warp_data->size() <= stream_sum);
}

size_t rank_ceil_div(const size_t value, const size_t divisor) {
    return (value + divisor - 1) / divisor;
}

size_t rank_align_up(const size_t value, const size_t alignment) {
    return rank_ceil_div(value, alignment) * alignment;
}

size_t rank_table_shared_memory_bytes(const size_t delta_table_entries, const size_t value_table_entries) {
    return rank_align_up(delta_table_entries * sizeof(index_t), alignof(value_t))
        + value_table_entries * sizeof(value_t);
}

size_t rank_model_shared_memory_limit_bytes() {
    static std::optional<size_t> cached_limit;
    if (cached_limit.has_value()) return cached_limit.value();

    constexpr size_t fallback_shared_memory_limit = 48 * 1024;
    int device = 0;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) {
        cudaGetLastError();
        cached_limit = fallback_shared_memory_limit;
        return cached_limit.value();
    }

    int max_shared_memory_size = 0;
    status = cudaDeviceGetAttribute(&max_shared_memory_size, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (status != cudaSuccess || max_shared_memory_size <= 0) {
        cudaGetLastError();
        status = cudaDeviceGetAttribute(&max_shared_memory_size, cudaDevAttrMaxSharedMemoryPerBlock, device);
    }
    if (status != cudaSuccess || max_shared_memory_size <= 0) {
        cudaGetLastError();
        cached_limit = fallback_shared_memory_limit;
        return cached_limit.value();
    }

    cached_limit = (size_t)max_shared_memory_size;
    return cached_limit.value();
}

size_t rank_saturating_add(const size_t a, const size_t b) {
    const size_t max_value = std::numeric_limits<size_t>::max();
    if (max_value - a < b) return max_value;
    return a + b;
}

size_t rank_saturating_mul(const size_t a, const size_t b) {
    const size_t max_value = std::numeric_limits<size_t>::max();
    if (a != 0 && b > max_value / a) return max_value;
    return a * b;
}

size_t rank_model_weight(const char* const env_name, const size_t fallback) {
    const char* const env_value = std::getenv(env_name);
    if (!env_value || env_value[0] == '\0') return fallback;

    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(env_value, &end, 10);
    if (end == env_value) return fallback;
    return (size_t)parsed;
}

void rank8_add_warp_execution_stats(
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& row_lengths,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_ind,
    const std::vector<index_t>& permutation,
    const word_t pair_bits,
    const index_t warp,
    const word_t rows_per_thread,
    rank8_access_stats_t& stats
) {
    std::array<std::vector<index_t>, WARP_SIZE> lane_cols;
    size_t max_length = 0;
    for (word_t lane = 0; lane < WARP_SIZE; lane++) {
        const size_t logical_thread = (size_t)WARP_SIZE * warp + lane;
        size_t total_length = 0;
        for (word_t local_row = 0; local_row < rows_per_thread; local_row++) {
            const size_t row_pos = logical_thread * rows_per_thread + local_row;
            if (row_pos < (size_t)header.nrows) {
                const index_t row = permutation[row_pos];
                total_length += row_lengths[row];
                stats.active_pair_ops += row_lengths[row];
            }
        }
        lane_cols[lane].reserve(total_length);
        for (word_t local_row = 0; local_row < rows_per_thread; local_row++) {
            const size_t row_pos = logical_thread * rows_per_thread + local_row;
            if (row_pos >= (size_t)header.nrows) continue;
            const index_t row = permutation[row_pos];
            const size_t row_begin = csr_row_ptr[row];
            const size_t row_end = row_begin + row_lengths[row];
            for (size_t pos = row_begin; pos < row_end; pos++) {
                lane_cols[lane].push_back(coo_col_ind[pos]);
            }
        }
        max_length = std::max(max_length, lane_cols[lane].size());

        if (rank_has_packed_base_words(pair_bits)) {
            const word_t pairs_per_word = rank_pairs_per_word(pair_bits);
            stats.pair_slot_ops += rank_ceil_div(lane_cols[lane].size(), pairs_per_word) * pairs_per_word;
        } else {
            stats.pair_slot_ops += lane_cols[lane].size();
        }
    }

    std::array<size_t, WARP_SIZE> x_lines {};
    for (size_t element = 0; element < max_length; element++) {
        size_t line_count = 0;
        for (word_t lane = 0; lane < WARP_SIZE; lane++) {
            if (element >= lane_cols[lane].size()) continue;
            const index_t col = lane_cols[lane][element];
            const size_t line = ((size_t)col * sizeof(value_t)) / 128;
            bool seen = false;
            for (size_t i = 0; i < line_count; i++) {
                if (x_lines[i] == line) {
                    seen = true;
                    break;
                }
            }
            if (!seen) x_lines[line_count++] = line;
        }
        stats.x_read_128b_ops += line_count;
    }
}

struct rank8_model_stats_t {
    size_t model_score = 0;
    size_t stream_128b_ops = 0;
    size_t x_read_128b_ops = 0;
    size_t pair_slot_ops = 0;
    size_t active_pair_ops = 0;
    size_t shared_table_bytes = 0;
    size_t shared_table_copy_128b_ops = 0;
    size_t global_table_lookup_128b_ops = 0;
    size_t shared_table_lookup_score = 0;
    size_t escape_event_score = 0;
    bool use_shared_tables = false;
};

rank8_model_stats_t estimate_rank8_model_score(
    const rank8_access_stats_t& access_stats,
    const size_t nnz,
    const size_t escaped_deltas,
    const size_t escaped_values,
    const size_t delta_table_entries,
    const size_t value_table_entries,
    const size_t blocks
) {
    rank8_model_stats_t model;
    model.stream_128b_ops = access_stats.header_warp_ops
        + access_stats.packed_warp_ops
        + access_stats.escape_warp_ops;
    model.x_read_128b_ops = access_stats.x_read_128b_ops;
    model.pair_slot_ops = access_stats.pair_slot_ops;
    model.active_pair_ops = access_stats.active_pair_ops;

    const size_t nonescaped_deltas = nnz - escaped_deltas;
    const size_t nonescaped_values = nnz - escaped_values;
    if (nonescaped_deltas + nonescaped_values != 0) {
        model.shared_table_bytes = rank_table_shared_memory_bytes(delta_table_entries, value_table_entries);
        model.use_shared_tables = model.shared_table_bytes <= rank_model_shared_memory_limit_bytes();

        if (model.use_shared_tables) {
            model.shared_table_copy_128b_ops = rank_saturating_mul(blocks, rank_ceil_div(model.shared_table_bytes, 128));
            model.shared_table_lookup_score = rank_ceil_div(nonescaped_deltas + nonescaped_values, 128);
        } else {
            model.global_table_lookup_128b_ops =
                rank_ceil_div(nonescaped_deltas, WARP_SIZE)
                + rank_saturating_mul(VALUE_SIZE_WORDS, rank_ceil_div(nonescaped_values, WARP_SIZE));
        }
    }
    model.escape_event_score = escaped_deltas + rank_saturating_mul(escaped_values, VALUE_SIZE_WORDS);

    // Weighted ordinal score. Defaults are intentionally exposed through env vars so
    // large benchmark CSVs can tune the model without recompilation.
    model.model_score = 0;
    model.model_score = rank_saturating_add(model.model_score, rank_saturating_mul(model.stream_128b_ops, rank_model_weight("CSR_DTANS_MODEL_STREAM_128B_W", 1000)));
    model.model_score = rank_saturating_add(model.model_score, rank_saturating_mul(model.x_read_128b_ops, rank_model_weight("CSR_DTANS_MODEL_X_128B_W", 1300)));
    model.model_score = rank_saturating_add(model.model_score, rank_saturating_mul(model.pair_slot_ops, rank_model_weight("CSR_DTANS_MODEL_RANK_PAIR_SLOT_W", 28)));
    model.model_score = rank_saturating_add(model.model_score, rank_saturating_mul(model.active_pair_ops, rank_model_weight("CSR_DTANS_MODEL_RANK_ACTIVE_PAIR_W", 8)));
    model.model_score = rank_saturating_add(model.model_score, rank_saturating_mul(access_stats.escape_warp_ops, rank_model_weight("CSR_DTANS_MODEL_ESCAPE_WARP_EXTRA_W", 2200)));
    model.model_score = rank_saturating_add(model.model_score, rank_saturating_mul(model.escape_event_score, rank_model_weight("CSR_DTANS_MODEL_ESCAPE_EVENT_W", 18)));
    model.model_score = rank_saturating_add(model.model_score, rank_saturating_mul(model.shared_table_copy_128b_ops, rank_model_weight("CSR_DTANS_MODEL_SHARED_COPY_128B_W", 1800)));
    model.model_score = rank_saturating_add(model.model_score, rank_saturating_mul(model.global_table_lookup_128b_ops, rank_model_weight("CSR_DTANS_MODEL_GLOBAL_TABLE_128B_W", 9000)));
    model.model_score = rank_saturating_add(model.model_score, rank_saturating_mul(model.shared_table_lookup_score, rank_model_weight("CSR_DTANS_MODEL_SHARED_LOOKUP_W", 120)));
    return model;
}

rank8_access_stats_t count_rank8_warp_accesses(
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& row_lengths,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_ind,
    const std::vector<index_t>& coo_col_delta_ind,
    const std::vector<value_t>& coo_val,
    const std::vector<index_t>& permutation,
    const rank_map_t<index_t>& delta_ranks,
    const rank_map_t<value_t>& value_ranks,
    const word_t pair_bits,
    const word_t delta_bits,
    const word_t value_bits,
    const word_t rows_per_thread,
    const index_t warp
) {
    rank8_access_stats_t stats;
    std::vector<std::vector<rank8_stream_word_t>> threads_data;
    threads_data.reserve(WARP_SIZE);
    for (index_t thread = WARP_SIZE * warp; thread < WARP_SIZE * (warp + 1); thread++) {
        std::vector<rank8_stream_word_t> thread_data;
        const size_t first_row_pos = (size_t)thread * rows_per_thread;
        rank8_pack_thread_rows_data(
            first_row_pos,
            rows_per_thread,
            header,
            row_lengths,
            csr_row_ptr,
            coo_col_delta_ind,
            coo_val,
            permutation,
            delta_ranks,
            value_ranks,
            pair_bits,
            delta_bits,
            value_bits,
            thread_data
        );
        threads_data.push_back(std::move(thread_data));
    }
    rank8_interleave_warp_data(threads_data, nullptr, &stats);
    rank8_add_warp_execution_stats(header, row_lengths, csr_row_ptr, coo_col_ind, permutation, pair_bits, warp, rows_per_thread, stats);
    return stats;
}

rank8_access_stats_t count_rank8_matrix_accesses(
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& row_lengths,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_ind,
    const std::vector<index_t>& coo_col_delta_ind,
    const std::vector<value_t>& coo_val,
    const std::vector<index_t>& permutation,
    const rank_map_t<index_t>& delta_ranks,
    const rank_map_t<value_t>& value_ranks,
    const word_t pair_bits,
    const word_t delta_bits,
    const word_t value_bits,
    const word_t rows_per_thread
) {
    const size_t logical_threads = rank_ceil_div((size_t)header.nrows, rows_per_thread);
    const index_t blocks = (logical_threads + BLOCK_SIZE_THREADS - 1) / BLOCK_SIZE_THREADS;
    std::vector<rank8_access_stats_t> warp_access_stats(blocks * BLOCK_SIZE_WARPS);
    std::for_each(std::execution::par_unseq, counting_iterator(0), counting_iterator(blocks * BLOCK_SIZE_WARPS),
        [&] (index_t warp) {
            warp_access_stats[warp] = count_rank8_warp_accesses(header, row_lengths, csr_row_ptr, coo_col_ind, coo_col_delta_ind, coo_val, permutation, delta_ranks, value_ranks, pair_bits, delta_bits, value_bits, rows_per_thread, warp);
        }
    );

    rank8_access_stats_t total_access_stats;
    for (const rank8_access_stats_t& warp_stats : warp_access_stats) {
        total_access_stats.base_words += warp_stats.base_words;
        total_access_stats.header_warp_ops += warp_stats.header_warp_ops;
        total_access_stats.packed_warp_ops += warp_stats.packed_warp_ops;
        total_access_stats.delta_escape_warp_ops += warp_stats.delta_escape_warp_ops;
        total_access_stats.value_escape_warp_ops += warp_stats.value_escape_warp_ops;
        total_access_stats.escape_warp_ops += warp_stats.escape_warp_ops;
        total_access_stats.pair_slot_ops += warp_stats.pair_slot_ops;
        total_access_stats.active_pair_ops += warp_stats.active_pair_ops;
        total_access_stats.x_read_128b_ops += warp_stats.x_read_128b_ops;
    }
    return total_access_stats;
}

struct rank8_tuning_choice_t {
    word_t delta_bits;
    word_t value_bits;
    size_t selection_score;
    size_t model_score;
    size_t header_ops;
    size_t base_ops;
    size_t escape_warp_ops;
    size_t delta_escape_warp_ops;
    size_t value_escape_warp_ops;
    size_t pair_slot_ops;
    size_t active_pair_ops;
    size_t x_read_128b_ops;
    size_t escape_bytes;
    size_t shared_table_bytes;
    size_t shared_table_copy_128b_ops;
    size_t global_table_lookup_128b_ops;
    bool model_uses_shared_tables;
    word_t default_distance;
};

bool rank8_is_better_tuning_choice(
    const rank8_tuning_choice_t& candidate,
    const rank8_tuning_choice_t& best
) {
    if (candidate.model_score != best.model_score) return candidate.model_score < best.model_score;
    if (candidate.selection_score != best.selection_score) return candidate.selection_score < best.selection_score;
    if (candidate.escape_warp_ops != best.escape_warp_ops) return candidate.escape_warp_ops < best.escape_warp_ops;
    if (candidate.escape_bytes != best.escape_bytes) return candidate.escape_bytes < best.escape_bytes;
    if (candidate.default_distance != best.default_distance) return candidate.default_distance < best.default_distance;
    return candidate.delta_bits < best.delta_bits;
}

word_t rank_default_delta_bits(const word_t pair_bits) {
    return pair_bits / 2;
}

word_t rank_default_distance(const word_t delta_bits, const word_t pair_bits) {
    const word_t default_delta_bits = rank_default_delta_bits(pair_bits);
    return delta_bits > default_delta_bits
        ? delta_bits - default_delta_bits
        : default_delta_bits - delta_bits;
}

void tune_rank8_bits(
    const std::vector<ranked_payload_t<index_t>>& ranked_deltas,
    const std::vector<ranked_payload_t<value_t>>& ranked_values,
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<index_t>& row_lengths,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_ind,
    const std::vector<index_t>& coo_col_delta_ind,
    const std::vector<value_t>& coo_val,
    const std::vector<index_t>& permutation,
    const word_t pair_bits,
    const word_t rows_per_thread,
    word_t& delta_bits,
    word_t& value_bits
) {
    rank8_tuning_choice_t best {
        .delta_bits = rank_default_delta_bits(pair_bits),
        .value_bits = pair_bits - rank_default_delta_bits(pair_bits),
        .selection_score = std::numeric_limits<size_t>::max(),
        .model_score = std::numeric_limits<size_t>::max(),
        .header_ops = std::numeric_limits<size_t>::max(),
        .base_ops = std::numeric_limits<size_t>::max(),
        .escape_warp_ops = std::numeric_limits<size_t>::max(),
        .delta_escape_warp_ops = std::numeric_limits<size_t>::max(),
        .value_escape_warp_ops = std::numeric_limits<size_t>::max(),
        .pair_slot_ops = std::numeric_limits<size_t>::max(),
        .active_pair_ops = std::numeric_limits<size_t>::max(),
        .x_read_128b_ops = std::numeric_limits<size_t>::max(),
        .escape_bytes = std::numeric_limits<size_t>::max(),
        .shared_table_bytes = std::numeric_limits<size_t>::max(),
        .shared_table_copy_128b_ops = std::numeric_limits<size_t>::max(),
        .global_table_lookup_128b_ops = std::numeric_limits<size_t>::max(),
        .model_uses_shared_tables = false,
        .default_distance = 0
    };

    for (word_t candidate_delta_bits = 0; candidate_delta_bits <= pair_bits; candidate_delta_bits++) {
        const word_t candidate_value_bits = pair_bits - candidate_delta_bits;
        const size_t escaped_deltas = coo_col_delta_ind.size() - covered_payload_count(ranked_deltas, candidate_delta_bits);
        const size_t escaped_values = coo_val.size() - covered_payload_count(ranked_values, candidate_value_bits);
        std::vector<index_t> candidate_delta_decode_table;
        std::vector<value_t> candidate_value_decode_table;
        rank_map_t<index_t> candidate_delta_ranks;
        rank_map_t<value_t> candidate_value_ranks;
        build_rank_tables_from_ranking(ranked_deltas, coo_col_delta_ind, candidate_delta_bits, candidate_delta_decode_table, candidate_delta_ranks);
        build_rank_tables_from_ranking(ranked_values, coo_val, candidate_value_bits, candidate_value_decode_table, candidate_value_ranks);
        const rank8_access_stats_t access_stats = count_rank8_matrix_accesses(
            header,
            row_lengths,
            csr_row_ptr,
            coo_col_ind,
            coo_col_delta_ind,
            coo_val,
            permutation,
            candidate_delta_ranks,
            candidate_value_ranks,
            pair_bits,
            candidate_delta_bits,
            candidate_value_bits,
            rows_per_thread
        );
        const size_t base_ops = access_stats.packed_warp_ops;
        const size_t escape_bytes = escaped_deltas * sizeof(index_t) + escaped_values * sizeof(value_t);
        const rank8_model_stats_t model_stats = estimate_rank8_model_score(
            access_stats,
            coo_col_delta_ind.size(),
            escaped_deltas,
            escaped_values,
            candidate_delta_decode_table.size(),
            candidate_value_decode_table.size(),
            (rank_ceil_div((size_t)header.nrows, rows_per_thread) + BLOCK_SIZE_THREADS - 1) / BLOCK_SIZE_THREADS
        );
        const rank8_tuning_choice_t candidate {
            .delta_bits = candidate_delta_bits,
            .value_bits = candidate_value_bits,
            .selection_score = access_stats.header_warp_ops + base_ops + access_stats.escape_warp_ops,
            .model_score = model_stats.model_score,
            .header_ops = access_stats.header_warp_ops,
            .base_ops = base_ops,
            .escape_warp_ops = access_stats.escape_warp_ops,
            .delta_escape_warp_ops = access_stats.delta_escape_warp_ops,
            .value_escape_warp_ops = access_stats.value_escape_warp_ops,
            .pair_slot_ops = access_stats.pair_slot_ops,
            .active_pair_ops = access_stats.active_pair_ops,
            .x_read_128b_ops = access_stats.x_read_128b_ops,
            .escape_bytes = escape_bytes,
            .shared_table_bytes = model_stats.shared_table_bytes,
            .shared_table_copy_128b_ops = model_stats.shared_table_copy_128b_ops,
            .global_table_lookup_128b_ops = model_stats.global_table_lookup_128b_ops,
            .model_uses_shared_tables = model_stats.use_shared_tables,
            .default_distance = rank_default_distance(candidate_delta_bits, pair_bits)
        };

        if (rank8_is_better_tuning_choice(candidate, best)) {
            best = candidate;
        }
    }

    delta_bits = best.delta_bits;
    value_bits = best.value_bits;
    std::cerr << "rank" << pair_bits << " auto-tuned m=" << delta_bits
              << " n=" << value_bits
              << " base_128B_ops=" << best.base_ops
              << " escape_128B_ops=" << best.escape_warp_ops
              << " delta_escape_warp_ops=" << best.delta_escape_warp_ops
              << " value_escape_warp_ops=" << best.value_escape_warp_ops
              << " pair_slot_ops=" << best.pair_slot_ops
              << " active_pair_ops=" << best.active_pair_ops
              << " x_read_128B_ops=" << best.x_read_128b_ops
              << " total_128B_est=" << best.selection_score
              << " model_score=" << best.model_score
              << " shared_table_B=" << best.shared_table_bytes
              << " use_shared_table_model=" << best.model_uses_shared_tables
              << " shared_copy_128B_ops=" << best.shared_table_copy_128b_ops
              << " global_table_lookup_128B_ops=" << best.global_table_lookup_128b_ops
              << " escape_bytes=" << best.escape_bytes
              << std::endl;
}

bool rank8_bits_are_auto(const word_t delta_bits, const word_t value_bits) {
    return delta_bits == RANK_AUTO_BITS && value_bits == RANK_AUTO_BITS;
}

bool rank_pair_bits_is_supported(const word_t pair_bits) {
    return pair_bits == 0 || pair_bits == 1 || pair_bits == 2 || pair_bits == 4 || pair_bits == 8 || pair_bits == 16 || pair_bits == 32;
}

int validate_rank_bits(const word_t pair_bits, const word_t delta_bits, const word_t value_bits) {
    if (!rank_pair_bits_is_supported(pair_bits)) {
        std::cerr << "rank packed format requires pair_bits in {0,1,2,4,8,16,32}, got "
                  << pair_bits << std::endl;
        return RETURN_ERROR;
    }
    if (delta_bits > pair_bits || value_bits > pair_bits || delta_bits + value_bits != pair_bits) {
        std::cerr << "rank" << pair_bits << " requires delta_bits + value_bits == "
                  << pair_bits << ", got " << delta_bits << " + " << value_bits << std::endl;
        return RETURN_ERROR;
    }
    return 0;
}

} // namespace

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
    std::vector<index_t> permutation,
    size_t* escape_bytes,
    size_t* delta_escape_bytes,
    size_t* value_escape_bytes,
    rank8_compression_stats_t* stats,
    word_t rows_per_thread
) {
    if (rows_per_thread == 0 || rows_per_thread > 8) {
        std::cerr << "rank multi-row requires rows_per_thread in [1,8], got "
                  << rows_per_thread << std::endl;
        return RETURN_ERROR;
    }
    const bool auto_tune_bits = rank8_bits_are_auto(delta_bits, value_bits);
    if (!auto_tune_bits) {
        CHECK_CALL(validate_rank_bits(pair_bits, delta_bits, value_bits));
    } else if (!rank_pair_bits_is_supported(pair_bits)) {
        CHECK_CALL(validate_rank_bits(pair_bits, 0, 0));
    }
    assert(coo_col_ind.size() == coo_val.size());
    assert(row_lengths.size() == header.nrows);
    assert(csr_row_ptr.size() == header.nrows + 1);
    assert(stream.empty());
    assert(offsets.empty());
    assert(delta_decode_table.empty());
    assert(value_decode_table.empty());

    if (permutation.empty()) {
        TimingContext timing("Creating identity permutation");
        permutation.resize(header.nrows);
        std::iota(permutation.begin(), permutation.end(), 0);
    }

    assert(permutation.size() == header.nrows);

    std::vector<index_t> coo_col_delta_ind;
    {
        TimingContext timing("Delta encoding columns");
        CHECK_CALL(delta_encode_columns(header, csr_row_ptr, coo_col_ind, coo_col_delta_ind));
    }

    std::vector<ranked_payload_t<index_t>> ranked_deltas;
    {
        TimingContext timing("Ranking rank" + std::to_string(pair_bits) + " deltas");
        ranked_deltas = rank_payloads_by_frequency(coo_col_delta_ind);
    }

    std::vector<ranked_payload_t<value_t>> ranked_values;
    {
        TimingContext timing("Ranking rank" + std::to_string(pair_bits) + " values");
        ranked_values = rank_payloads_by_frequency(coo_val);
    }

    if (auto_tune_bits) {
        TimingContext timing("Auto-tuning rank" + std::to_string(pair_bits) + " bit split");
        tune_rank8_bits(
            ranked_deltas,
            ranked_values,
            header,
            row_lengths,
            csr_row_ptr,
            coo_col_ind,
            coo_col_delta_ind,
            coo_val,
            permutation,
            pair_bits,
            rows_per_thread,
            delta_bits,
            value_bits
        );
    }
    CHECK_CALL(validate_rank_bits(pair_bits, delta_bits, value_bits));

    const size_t theoretical_base_words = rank_has_packed_base_words(pair_bits)
        ? rank_ceil_div(coo_col_delta_ind.size(), rank_pairs_per_word(pair_bits))
        : 0;
    const size_t escaped_deltas = coo_col_delta_ind.size() - covered_payload_count(ranked_deltas, delta_bits);
    const size_t escaped_values = coo_val.size() - covered_payload_count(ranked_values, value_bits);
    const size_t delta_escape_bytes_local = escaped_deltas * sizeof(index_t);
    const size_t value_escape_bytes_local = escaped_values * sizeof(value_t);
    const size_t escape_bytes_local = delta_escape_bytes_local + value_escape_bytes_local;
    if (escape_bytes) *escape_bytes = escape_bytes_local;
    if (delta_escape_bytes) *delta_escape_bytes = delta_escape_bytes_local;
    if (value_escape_bytes) *value_escape_bytes = value_escape_bytes_local;
    if (stats) {
        stats->pair_bits = pair_bits;
        stats->delta_bits = delta_bits;
        stats->value_bits = value_bits;
        stats->escape_bytes = escape_bytes_local;
        stats->delta_escape_bytes = delta_escape_bytes_local;
        stats->value_escape_bytes = value_escape_bytes_local;
        stats->theoretical_base_words = theoretical_base_words;
    }
    std::cerr << "rank" << pair_bits << " escape breakdown: m=" << delta_bits
              << " n=" << value_bits
              << " escaped_deltas=" << escaped_deltas
              << " delta_escape_bytes=" << delta_escape_bytes_local
              << " escaped_values=" << escaped_values
              << " value_escape_bytes=" << value_escape_bytes_local
              << " total_escape_bytes=" << escape_bytes_local
              << std::endl;

    rank_map_t<index_t> delta_ranks;
    {
        TimingContext timing("Building rank" + std::to_string(pair_bits) + " delta table");
        build_rank_tables_from_ranking(ranked_deltas, coo_col_delta_ind, delta_bits, delta_decode_table, delta_ranks);
    }

    rank_map_t<value_t> value_ranks;
    {
        TimingContext timing("Building rank" + std::to_string(pair_bits) + " value table");
        build_rank_tables_from_ranking(ranked_values, coo_val, value_bits, value_decode_table, value_ranks);
    }

    std::vector<std::vector<word_t>> warps_data;
    std::vector<rank8_access_stats_t> warp_access_stats;
    {
        TimingContext timing("Compressing using rank" + std::to_string(pair_bits));
        const size_t logical_threads = rank_ceil_div((size_t)header.nrows, rows_per_thread);
        blocks = (logical_threads + BLOCK_SIZE_THREADS - 1) / BLOCK_SIZE_THREADS;
        warps_data.resize(blocks * BLOCK_SIZE_WARPS);
        warp_access_stats.resize(blocks * BLOCK_SIZE_WARPS);
        std::for_each(std::execution::par_unseq, counting_iterator(0), counting_iterator(blocks * BLOCK_SIZE_WARPS),
            [&] (index_t warp) {
                std::vector<std::vector<rank8_stream_word_t>> threads_data;
                threads_data.reserve(WARP_SIZE);
                for (index_t thread = WARP_SIZE * warp; thread < WARP_SIZE * (warp + 1); thread++) {
                    std::vector<rank8_stream_word_t> thread_data;
                    const size_t first_row_pos = (size_t)thread * rows_per_thread;
                    rank8_pack_thread_rows_data(
                        first_row_pos,
                        rows_per_thread,
                        header,
                        row_lengths,
                        csr_row_ptr,
                        coo_col_delta_ind,
                        coo_val,
                        permutation,
                        delta_ranks,
                        value_ranks,
                        pair_bits,
                        delta_bits,
                        value_bits,
                        thread_data
                    );
                    threads_data.push_back(std::move(thread_data));
                }
                rank8_interleave_warp_data(threads_data, &warps_data[warp], &warp_access_stats[warp]);
                rank8_add_warp_execution_stats(header, row_lengths, csr_row_ptr, coo_col_ind, permutation, pair_bits, warp, rows_per_thread, warp_access_stats[warp]);
            }
        );
    }

    rank8_access_stats_t total_access_stats;
    for (const rank8_access_stats_t& warp_stats : warp_access_stats) {
        total_access_stats.base_words += warp_stats.base_words;
        total_access_stats.header_warp_ops += warp_stats.header_warp_ops;
        total_access_stats.packed_warp_ops += warp_stats.packed_warp_ops;
        total_access_stats.delta_escape_warp_ops += warp_stats.delta_escape_warp_ops;
        total_access_stats.value_escape_warp_ops += warp_stats.value_escape_warp_ops;
        total_access_stats.escape_warp_ops += warp_stats.escape_warp_ops;
        total_access_stats.pair_slot_ops += warp_stats.pair_slot_ops;
        total_access_stats.active_pair_ops += warp_stats.active_pair_ops;
        total_access_stats.x_read_128b_ops += warp_stats.x_read_128b_ops;
    }
    const rank8_model_stats_t model_stats = estimate_rank8_model_score(
        total_access_stats,
        coo_col_delta_ind.size(),
        escaped_deltas,
        escaped_values,
        delta_decode_table.size(),
        value_decode_table.size(),
        blocks
    );
    if (stats) {
        stats->base_words = total_access_stats.base_words;
        stats->header_warp_ops = total_access_stats.header_warp_ops;
        stats->packed_warp_ops = total_access_stats.packed_warp_ops;
        stats->delta_escape_warp_ops = total_access_stats.delta_escape_warp_ops;
        stats->value_escape_warp_ops = total_access_stats.value_escape_warp_ops;
        stats->escape_warp_ops = total_access_stats.escape_warp_ops;
        stats->pair_slot_ops = total_access_stats.pair_slot_ops;
        stats->active_pair_ops = total_access_stats.active_pair_ops;
        stats->x_read_128b_ops = total_access_stats.x_read_128b_ops;
        stats->shared_table_copy_128b_ops = model_stats.shared_table_copy_128b_ops;
        stats->global_table_lookup_128b_ops = model_stats.global_table_lookup_128b_ops;
        stats->shared_table_lookup_score = model_stats.shared_table_lookup_score;
        stats->selection_score = total_access_stats.header_warp_ops + total_access_stats.packed_warp_ops + total_access_stats.escape_warp_ops;
        stats->model_score = model_stats.model_score;
    }
    std::cerr << "rank" << pair_bits << " access estimate: theoretical_base_words="
              << theoretical_base_words
              << " rows_per_thread=" << rows_per_thread
              << " base_words=" << total_access_stats.base_words
              << " base_128B_ops=" << total_access_stats.packed_warp_ops
              << " escape_128B_ops=" << total_access_stats.escape_warp_ops
              << " delta_escape_warp_ops=" << total_access_stats.delta_escape_warp_ops
              << " value_escape_warp_ops=" << total_access_stats.value_escape_warp_ops
              << " pair_slot_ops=" << total_access_stats.pair_slot_ops
              << " active_pair_ops=" << total_access_stats.active_pair_ops
              << " x_read_128B_ops=" << total_access_stats.x_read_128b_ops
              << " total_128B_est=" << (total_access_stats.header_warp_ops + total_access_stats.packed_warp_ops + total_access_stats.escape_warp_ops)
              << " model_score=" << model_stats.model_score
              << " shared_table_B=" << model_stats.shared_table_bytes
              << " use_shared_table_model=" << model_stats.use_shared_tables
              << " shared_copy_128B_ops=" << model_stats.shared_table_copy_128b_ops
              << " global_table_lookup_128B_ops=" << model_stats.global_table_lookup_128b_ops
              << std::endl;

    size_t stream_size = 0;
    {
        TimingContext timing("Calculating rank" + std::to_string(pair_bits) + " stream size and offsets");
        offsets.reserve(1 + blocks * BLOCK_SIZE_WARPS);
        offsets.push_back(0);
        for (index_t warp = 0; warp < blocks * BLOCK_SIZE_WARPS; warp++) {
            stream_size += warps_data[warp].size();
            offsets.push_back(stream_size);
        }
        assert(warps_data.size() == blocks * BLOCK_SIZE_WARPS);
        assert(offsets.size() == 1 + blocks * BLOCK_SIZE_WARPS);
    }

    {
        TimingContext timing("Merging rank" + std::to_string(pair_bits) + " streams");
        stream.reserve(stream_size);
        for (index_t warp = 0; warp < blocks * BLOCK_SIZE_WARPS; warp++) {
            stream.insert(stream.end(), warps_data[warp].begin(), warps_data[warp].end());
            warps_data[warp].clear();
        }
        assert(stream.size() == stream_size);
    }

    const size_t stream_bytes = stream_size * sizeof(word_t);
    const size_t offsets_bytes = offsets.size() * sizeof(word_t*);
    const size_t delta_table_bytes = delta_decode_table.size() * sizeof(index_t);
    const size_t value_table_bytes = value_decode_table.size() * sizeof(value_t);
    size = stream_bytes + offsets_bytes + delta_table_bytes + value_table_bytes;
    std::cerr << "rank" << pair_bits << " size breakdown: m=" << delta_bits
              << " n=" << value_bits
              << " rows_per_thread=" << rows_per_thread
              << " stream_words=" << stream_size
              << " stream_bytes=" << stream_bytes
              << " offsets=" << offsets.size()
              << " offsets_bytes=" << offsets_bytes
              << " delta_table_entries=" << delta_decode_table.size()
              << " delta_table_bytes=" << delta_table_bytes
              << " value_table_entries=" << value_decode_table.size()
              << " value_table_bytes=" << value_table_bytes
              << " total_bytes=" << size << std::endl;

    return 0;
}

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
    const word_t rows_per_thread
) {
    CHECK_CALL(validate_rank_bits(pair_bits, delta_bits, value_bits));
    if (rows_per_thread == 0 || rows_per_thread > 8) {
        std::cerr << "rank multi-row requires rows_per_thread in [1,8], got "
                  << rows_per_thread << std::endl;
        return RETURN_ERROR;
    }
    assert(delta_decode_table.size() <= WORD_T_MAX);
    assert(value_decode_table.size() <= WORD_T_MAX);

    word_t* d_stream;
    CHECK_CALL(copy_vector_to_device(d_stream, stream));

    word_t** d_streams;
    std::vector<word_t*> streams_with_offset;
    streams_with_offset.reserve(offsets.size());
    for (const auto& offset : offsets) {
        streams_with_offset.push_back(d_stream + offset);
    }
    CHECK_CALL(copy_vector_to_device(d_streams, streams_with_offset));

    index_t* d_delta_decode_table;
    CHECK_CALL(copy_vector_to_device(d_delta_decode_table, delta_decode_table));

    value_t* d_value_decode_table;
    CHECK_CALL(copy_vector_to_device(d_value_decode_table, value_decode_table));

    rank8_mat = rank8_spmat_t {
        .d_delta_decode_table = d_delta_decode_table,
        .d_value_decode_table = d_value_decode_table,
        .d_streams = d_streams,
        .blocks = blocks,
        .nrows = nrows,
        .rows_per_thread = rows_per_thread,
        .pair_bits = pair_bits,
        .delta_bits = delta_bits,
        .value_bits = value_bits,
        .delta_table_size = (word_t)delta_decode_table.size(),
        .value_table_size = (word_t)value_decode_table.size()
    };

    return 0;
}

int destroy_rank8_matrix(rank8_spmat_t& rank8_mat) {
    CHECK_CUDA(cudaFree(rank8_mat.d_delta_decode_table));
    CHECK_CUDA(cudaFree(rank8_mat.d_value_decode_table));
    word_t * d_stream;
    CHECK_CUDA(cudaMemcpy(&d_stream, rank8_mat.d_streams, sizeof(word_t*), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_stream));
    CHECK_CUDA(cudaFree(rank8_mat.d_streams));
    return 0;
}
