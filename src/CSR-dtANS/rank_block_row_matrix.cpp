#include <cassert>
#include <limits>
#include <vector>

#include "CSR-dtANS/rank_block_row_matrix.hpp"
#include "CSR-dtANS/rank_row_group_common.hpp"
#include "CUDA/cuda_helpers.hpp"
#include "check.hpp"
#include "return_codes.h"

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
    size_t* escape_bytes,
    size_t* delta_escape_bytes,
    size_t* value_escape_bytes,
    rank8_compression_stats_t* stats
) {
    return rank_row_group_common::prepare_matrix<RANK_BLOCK_ROW_THREADS>(
        "rank block-row",
        header,
        row_lengths,
        csr_row_ptr,
        coo_col_ind,
        coo_val,
        size,
        stream,
        offsets,
        delta_decode_table,
        value_decode_table,
        pair_bits,
        delta_bits,
        value_bits,
        escape_bytes,
        delta_escape_bytes,
        value_escape_bytes,
        stats
    );
}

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
) {
    CHECK_CALL(rank_row_group_common::validate_bits(pair_bits, delta_bits, value_bits, "rank block-row"));
    assert(offsets.size() == (size_t)nrows + 1);
    assert(csr_row_ptr.size() == (size_t)nrows + 1);

    std::vector<word_t> stream_copy = stream.empty() ? std::vector<word_t>{0} : stream;
    word_t* d_stream;
    CHECK_CALL(copy_vector_to_device(d_stream, stream_copy));

    std::vector<word_t*> stream_ptrs;
    stream_ptrs.reserve(offsets.size());
    for (const size_t offset : offsets) stream_ptrs.push_back(d_stream + offset);
    word_t** d_streams;
    CHECK_CALL(copy_vector_to_device(d_streams, stream_ptrs));

    std::vector<index_t> csr_row_ptr_trunc;
    csr_row_ptr_trunc.reserve(csr_row_ptr.size());
    for (const size_t row_ptr : csr_row_ptr) {
        assert(row_ptr <= std::numeric_limits<index_t>::max());
        csr_row_ptr_trunc.push_back((index_t)row_ptr);
    }
    index_t* d_csr_row_ptr;
    CHECK_CALL(copy_vector_to_device(d_csr_row_ptr, csr_row_ptr_trunc));

    index_t* d_delta_decode_table;
    CHECK_CALL(copy_vector_to_device(d_delta_decode_table, delta_decode_table));

    value_t* d_value_decode_table;
    CHECK_CALL(copy_vector_to_device(d_value_decode_table, value_decode_table));

    mat = rank_block_row_spmat_t {
        .d_delta_decode_table = d_delta_decode_table,
        .d_value_decode_table = d_value_decode_table,
        .d_streams = d_streams,
        .d_csr_row_ptr = d_csr_row_ptr,
        .nrows = nrows,
        .pair_bits = pair_bits,
        .delta_bits = delta_bits,
        .value_bits = value_bits,
        .delta_table_size = (word_t)delta_decode_table.size(),
        .value_table_size = (word_t)value_decode_table.size()
    };
    return RETURN_SUCCESS;
}

int destroy_rank_block_row_matrix(rank_block_row_spmat_t& mat) {
    CHECK_CUDA(cudaFree(mat.d_delta_decode_table));
    CHECK_CUDA(cudaFree(mat.d_value_decode_table));
    word_t* d_stream = nullptr;
    CHECK_CUDA(cudaMemcpy(&d_stream, mat.d_streams, sizeof(word_t*), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_stream));
    CHECK_CUDA(cudaFree(mat.d_streams));
    CHECK_CUDA(cudaFree(mat.d_csr_row_ptr));
    return RETURN_SUCCESS;
}
