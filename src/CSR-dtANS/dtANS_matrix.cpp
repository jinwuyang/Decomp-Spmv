#include <cuda_runtime.h>

#include <cassert>
#include <numeric>
#include <ranges>

#include <fast_matrix_market/fast_matrix_market.hpp>

#include "CSR-dtANS/dtANS_matrix.hpp"
#include "dtANS/decoding_table.hpp"
#include "dtANS/encoding_table.hpp"
#include "check.hpp"
#include "CUDA/cuda_helpers.hpp"
#include "matrix/matrix_helpers.hpp"
#include "dtANS/encode.hpp"
#include "data_structures/counting_iterator.hpp"
#include "data_structures/coding_table_builder.hpp"
#include "timing_context.hpp"

#define DIFF_OR_ZERO(a, b) ((a) > (b) ? (a) - (b) : 0)

template <typename v_element>
inline void pack_value(const EncodingTable<value_t>& encoding_table, std::vector<v_element>& data, const value_t value) {
    const bool is_escaped = encoding_table.is_escaped(value);
    value_word_t value_word { .value = value };

    for (word_t i = 0; i < VALUE_SIZE_WORDS; i++) {
        if (is_escaped)
            data.push_back(value_word.word[i]);
        else   
            data.push_back(std::nullopt);
    }

    static_assert(VALUE_SIZE_WORDS % 1 == 0);
}

template <typename v_element>
inline void pack_delta(const EncodingTable<delta_t>& encoding_table, std::vector<v_element>& data, const index_t delta) {
    if (encoding_table.is_escaped(delta)) {
        data.push_back(delta);
    } else {
        data.push_back(std::nullopt);
    }
}

template<typename delta_container_t, typename value_container_t>
void CSR_dtANS_pack_thread_data(const EncodingTable<delta_t>& delta_encoding_table, const EncodingTable<value_t>& value_encoding_table, const delta_container_t& deltas, const value_container_t& values, std::vector<std::optional<word_t>>& thread_data, std::vector<std::optional<word_t>>& thread_tail) {
    assert(deltas.size() * VALUES_PER_ITERATION == values.size() * DELTAS_PER_ITERATION);
    assert(thread_data.size() == 0);
    assert(thread_tail.size() == 0);

    auto values_cit = values.cbegin();
    auto deltas_cit = deltas.cbegin();

    thread_data.push_back(deltas.size());
    if (deltas.size()) {
        const auto stride1 = deltas | std::views::drop(0) | std::views::stride(4);
        const auto stride2 = values | std::views::drop(0) | std::views::stride(4);
        const auto stride3 = deltas | std::views::drop(1) | std::views::stride(4);
        const auto stride4 = values | std::views::drop(1) | std::views::stride(4);
        const auto stride5 = deltas | std::views::drop(2) | std::views::stride(4);
        const auto stride6 = values | std::views::drop(2) | std::views::stride(4);
        const auto stride7 = deltas | std::views::drop(3) | std::views::stride(4);
        const auto stride8 = values | std::views::drop(3) | std::views::stride(4);
        std::vector<std::optional<word_t>> encoded_stream = encode_stream(stride1, stride2, stride3, stride4, stride5, stride6, stride7, stride8, delta_encoding_table, value_encoding_table, delta_encoding_table, value_encoding_table, delta_encoding_table, value_encoding_table, delta_encoding_table, value_encoding_table);
        word_t iterations = (deltas.size() - 1) / DELTAS_PER_ITERATION;
        thread_data.reserve(1 + encoded_stream.size() + iterations * (VALUES_PER_ITERATION * VALUE_SIZE_WORDS + DELTAS_PER_ITERATION * DELTA_SIZE_WORDS));

        for (word_t i = 0; i < WORDS_PER_ITERATION; i++) {
            thread_data.push_back(encoded_stream[i]);
        }
        for (word_t iteration = 0; iteration < iterations; iteration++) {
            thread_data.push_back(encoded_stream[(iteration + 1) * WORDS_PER_ITERATION]);
            for (word_t i = 0; i < 2; i++) {
                pack_delta(delta_encoding_table, thread_data, *deltas_cit++);
                pack_value(value_encoding_table, thread_data, *values_cit++);
            }
            thread_data.push_back(encoded_stream[(iteration + 1) * WORDS_PER_ITERATION + 1]);
            for (word_t i = 2; i < DELTAS_PER_ITERATION; i++) {
                pack_delta(delta_encoding_table, thread_data, *deltas_cit++);
                pack_value(value_encoding_table, thread_data, *values_cit++);
            }
            thread_data.push_back(encoded_stream[(iteration + 1) * WORDS_PER_ITERATION + 2]);
        }
        assert(values_cit == values.cbegin() + iterations * VALUES_PER_ITERATION);
        assert(deltas_cit == deltas.cbegin() + iterations * DELTAS_PER_ITERATION);

        thread_tail.reserve((VALUE_SIZE_WORDS + DELTA_SIZE_WORDS) * (values.cend() - values_cit));
        while (values_cit < values.cend() && deltas_cit < deltas.cend()) {
            pack_delta(delta_encoding_table, thread_tail, *deltas_cit++);
            pack_value(value_encoding_table, thread_tail, *values_cit++);
        }

        assert(thread_tail.size() == (VALUE_SIZE_WORDS + DELTA_SIZE_WORDS) * (values.size() - iterations * VALUES_PER_ITERATION));
        assert(thread_data.size() == 1 + encoded_stream.size() + iterations * (VALUES_PER_ITERATION * VALUE_SIZE_WORDS + DELTAS_PER_ITERATION * DELTA_SIZE_WORDS));
    }
    assert(values_cit == values.cend());
    assert(deltas_cit == deltas.cend());
}

void dtANS_interleave_warp_data(const std::vector<std::vector<std::optional<word_t>>>& threads_data, const std::vector<std::vector<std::optional<word_t>>>& threads_tails, std::vector<word_t>& warp_data) {
    assert(threads_data.size() == WARP_SIZE);
    assert(threads_tails.size() == WARP_SIZE);
    assert(warp_data.size() == 0);

    word_t longest_stream = 0;
    word_t stream_sum = 0;
    for (const std::vector<std::optional<word_t>>& thread_data : threads_data) {
        longest_stream = std::max(longest_stream, (word_t)thread_data.size());
        stream_sum += thread_data.size();
    }
    word_t longest_tail = 0;
    for (const std::vector<std::optional<word_t>>& thread_tail : threads_tails) {
        longest_tail = std::max(longest_tail, (word_t)thread_tail.size());
        stream_sum += thread_tail.size();
    }

    warp_data.reserve(stream_sum);

    for (size_t i = 0; i < longest_stream; i++)
    {
        for (int thread = 0; thread < WARP_SIZE; thread++) {
            if (i < threads_data[thread].size() && threads_data[thread][i].has_value()) {
                warp_data.push_back(threads_data[thread][i].value());
            }
        }
    }

    for (size_t i = 0; i < longest_tail; i++)
    {
        for (int thread = 0; thread < WARP_SIZE; thread++) {
            if (i < threads_tails[thread].size() && threads_tails[thread][i].has_value()) {
                warp_data.push_back(threads_tails[thread][i].value());
            }
        }
    }

    assert(warp_data.size() <= stream_sum);
}

struct IsInfeasibleDelta {
    constexpr bool operator()(delta_t delta) const noexcept {
        return delta > MAX_PAYLOAD;
    }
};

struct IsInfeasibleValue {
    constexpr bool operator()(value_t value) const noexcept {
        return false;
    }
};

int prepare_dtANS_matrix(const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& row_lengths, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, size_t& size, std::vector<word_t>& stream, std::vector<size_t>& offsets, decoding_table_t<decoding_table_digit_base_payload_entry_t>& delta_digit_base_payload_table, decoding_table_t<decoding_table_digit_base_entry_t>& value_digit_base_table, decoding_table_t<value_t>& value_payload_table, word_t& delta_escape, word_t& value_escape, index_t& blocks, std::vector<index_t> permutation) {
    assert(coo_col_ind.size() == coo_val.size());
    assert(row_lengths.size() == header.nrows);
    assert(csr_row_ptr.size() == header.nrows + 1);
    assert(stream.empty());
    assert(offsets.empty());

    if (permutation.empty()) {
        TimingContext timing("Creating identity permutation");
        permutation.resize(header.nrows);
        std::iota(permutation.begin(), permutation.end(), 0);
    }

    assert(permutation.size() == header.nrows);

    std::vector<word_t> coo_col_delta_ind;
    {
        TimingContext timing("Delta encoding columns");
        CHECK_CALL(delta_encode_columns(header, csr_row_ptr, coo_col_ind, coo_col_delta_ind));
    }

    EncodingTable<word_t> *delta_encoding_table = nullptr;
    {
        TimingContext timing("Building delta distribution and encoding tables");
        CodingTableBuilder<word_t, DECODING_TABLE_SIZE, MAX_RETURNED_DBASE + 1, IsInfeasibleDelta> fast_delta_distribution(coo_col_delta_ind.begin(), coo_col_delta_ind.end());
        CHECK_CALL(fast_delta_distribution.build_encoding_table(delta_encoding_table, DELTA_SIZE_WORDS * 32.0));
        delta_escape = delta_encoding_table->get_escaped();
    }

    EncodingTable<value_t> *value_encoding_table = nullptr;
    {
        TimingContext timing("Building value distribution and encoding tables");
        CodingTableBuilder<value_t, DECODING_TABLE_SIZE, MAX_RETURNED_DBASE + 1, IsInfeasibleValue> fast_value_distribution(coo_val.begin(), coo_val.end());
        CHECK_CALL(fast_value_distribution.build_encoding_table(value_encoding_table, VALUE_SIZE_WORDS * 32.0));
        value_escape = value_encoding_table->get_escaped();
    }

    std::vector<std::vector<word_t>> warps_data;
    {
        TimingContext timing("Compressing using dtANS");
        blocks = (header.nrows + BLOCK_SIZE_THREADS - 1) / BLOCK_SIZE_THREADS;
        warps_data.resize(blocks * BLOCK_SIZE_WARPS);
        std::for_each(std::execution::par_unseq, counting_iterator(0), counting_iterator(blocks * BLOCK_SIZE_WARPS), 
        [&] (index_t warp) {
                std::vector<std::vector<std::optional<word_t>>> threads_data;
                std::vector<std::vector<std::optional<word_t>>> threads_tails;
                for (index_t thread = WARP_SIZE * warp; thread < WARP_SIZE * (warp + 1); thread++) {
                    std::vector<std::optional<word_t>> thread_data;
                    std::vector<std::optional<word_t>> thread_tail;
                    if (thread < header.nrows) {
                        const std::ranges::subrange deltas = coo_col_delta_ind | std::views::drop(csr_row_ptr[permutation[thread]]) | std::views::take(row_lengths[permutation[thread]]);
                        const std::ranges::subrange values = coo_val | std::views::drop(csr_row_ptr[permutation[thread]]) | std::views::take(row_lengths[permutation[thread]]);

                        CSR_dtANS_pack_thread_data(*delta_encoding_table, *value_encoding_table, deltas, values, thread_data, thread_tail);
                    } else CSR_dtANS_pack_thread_data(*delta_encoding_table, *value_encoding_table, std::ranges::empty_view<delta_t>(), std::ranges::empty_view<value_t>(), thread_data, thread_tail);
                    threads_data.push_back(thread_data);
                    threads_tails.push_back(thread_tail);
                }
                dtANS_interleave_warp_data(threads_data, threads_tails, warps_data[warp]);
            }
        );
    }

    size_t stream_size = 0;
    {
        TimingContext timing("Calculating stream size and offsets");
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
        TimingContext timing("Merging streams");
        stream.reserve(stream_size);
        for (index_t warp = 0; warp < blocks * BLOCK_SIZE_WARPS; warp++) {
            stream.insert(stream.end(), warps_data[warp].begin(), warps_data[warp].end());
            warps_data[warp].clear();
        }
        assert(stream.size() == stream_size);
    }

    {
        TimingContext timing("Filling decoding tables");
        CHECK_CALL(delta_encoding_table->fill_decoding_table(delta_digit_base_payload_table, std::function(decoding_table_entry_from_digit_base_payload)));
        CHECK_CALL(value_encoding_table->fill_decoding_table(value_digit_base_table, std::function(decoding_table_entry_from_digit_base)));
        CHECK_CALL(value_encoding_table->fill_decoding_table(value_payload_table, std::function(decoding_table_entry_from_payload)));
    }

    const size_t stream_bytes = stream_size * sizeof(word_t);
    const size_t offsets_bytes = offsets.size() * sizeof(word_t*);
    const size_t table_bytes = sizeof(decoding_table_t<decoding_table_digit_base_payload_entry_t>)
                             + sizeof(decoding_table_t<decoding_table_digit_base_entry_t>)
                             + sizeof(decoding_table_t<value_t>);
    size = stream_bytes + offsets_bytes + table_bytes;
    std::cerr << "dtANS size breakdown: stream_words=" << stream_size
              << " stream_bytes=" << stream_bytes
              << " offsets=" << offsets.size()
              << " offsets_bytes=" << offsets_bytes
              << " table_bytes=" << table_bytes
              << " total_bytes=" << size << std::endl;

    delete delta_encoding_table;
    delete value_encoding_table;

    return 0;
}

int create_dtANS_matrix(dtANS_spmat_t& dtANS_mat, const std::vector<word_t>& stream, const std::vector<size_t>& offsets, const decoding_table_t<decoding_table_digit_base_payload_entry_t>& delta_digit_base_payload_table, const decoding_table_t<decoding_table_digit_base_entry_t>& value_digit_base_table, const decoding_table_t<value_t>& value_payload_table, const word_t delta_escape, const word_t value_escape, const index_t blocks) {
    word_t* d_stream;
    CHECK_CALL(copy_vector_to_device(d_stream, stream));

    word_t** d_streams;
    std::vector<word_t*> streams_with_offset; streams_with_offset.reserve(offsets.size());
    for (const auto& offset : offsets) {
        streams_with_offset.push_back(d_stream + offset);
    }
    CHECK_CALL(copy_vector_to_device(d_streams, streams_with_offset));

    decoding_table_t<decoding_table_digit_base_payload_entry_t>* d_delta_digit_base_payload_table;
    CHECK_CALL(copy_decoding_table_to_device(d_delta_digit_base_payload_table, delta_digit_base_payload_table));

    decoding_table_t<decoding_table_digit_base_entry_t>* d_value_digit_base_table;
    CHECK_CALL(copy_decoding_table_to_device(d_value_digit_base_table, value_digit_base_table));

    decoding_table_t<value_t>* d_value_payload_table;
    CHECK_CALL(copy_decoding_table_to_device(d_value_payload_table, value_payload_table));

    dtANS_mat = dtANS_spmat_t {
        .d_delta_digit_base_payload_table = d_delta_digit_base_payload_table,
        .delta_escape = delta_escape,
        .d_value_digit_base_table = d_value_digit_base_table,
        .d_value_payload_table = d_value_payload_table,
        .value_escape = value_escape,
        .d_streams = d_streams,
        .blocks = blocks
    };

    return 0;
}

int destroy_dtANS_matrix(dtANS_spmat_t& dtANS_mat) {
    CHECK_CUDA(cudaFree(dtANS_mat.d_delta_digit_base_payload_table));
    CHECK_CUDA(cudaFree(dtANS_mat.d_value_digit_base_table));
    CHECK_CUDA(cudaFree(dtANS_mat.d_value_payload_table));
    word_t * d_stream;
    CHECK_CUDA(cudaMemcpy(&d_stream, dtANS_mat.d_streams, sizeof(word_t*), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_stream));
    CHECK_CUDA(cudaFree(dtANS_mat.d_streams));
    return 0;
}
