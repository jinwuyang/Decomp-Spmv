#include <cusparse_v2.h>
#include <iostream>
#include <vector>
#include <cassert>
#include <numeric>
#include <algorithm>
#include <limits>
#include <string>

#include <fast_matrix_market/fast_matrix_market.hpp>

#include "check.hpp"
#include "benchmark_runtime.hpp"
#include "utils.hpp"
#include "utils.h"
#include "configuration.hpp"
#include "matrix/matrix_market.hpp"
#include "matrix/matrix_helpers.hpp"
#include "CUDA/cuda_helpers.hpp"
#include "data_structures/counting_iterator.hpp"


int copy_cusparse_vector_to_device(cusparseDnVecDescr_t& cusparse_vec, const std::vector<value_t>& vec) {
    value_t *d_vec;
    CHECK_CALL(copy_vector_to_device(d_vec, vec));

    CHECK_CUSPARSE(cusparseCreateDnVec(&cusparse_vec, vec.size(), d_vec, VALUE_T));

    return 0;
}

int destroy_cusparse_vector(cusparseDnVecDescr_t& cusparse_vec) {
    value_t *d_vec;
    cudaDataType type;
    long length;
    CHECK_CUSPARSE(cusparseDnVecGet(cusparse_vec, &length, (void**)&d_vec, &type));
    CHECK_CUDA(cudaFree(d_vec));
    CHECK_CUSPARSE(cusparseDestroyDnVec(cusparse_vec));
    return 0;
}

int copy_cusparse_vector_from_device(std::vector<value_t>& vec, const cusparseDnVecDescr_t& cusparse_vec) {
    long length;
    value_t *d_vec;
    cudaDataType type;
    CHECK_CUSPARSE(cusparseDnVecGet(cusparse_vec, &length, (void**)&d_vec, &type));
    assert(vec.size() == 0 || vec.size() == length);

    vec.resize(length);
    CHECK_CALL(copy_vector_from_device(vec, d_vec));

    return 0;
}

int prepare_coo_matrix(const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& coo_row_ind, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, size_t& size) {
    size = coo_val.size() * (sizeof(index_t) + sizeof(index_t) + sizeof(value_t));
    return RETURN_SUCCESS;
}

int create_coo_matrix(cusparseSpMatDescr_t& coo_mat, const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& coo_row_ind, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val) {
    assert(coo_col_ind.size() == coo_val.size());
    assert(coo_row_ind.size() == coo_val.size());
    index_t *d_coo_row_ind;
    index_t *d_coo_col_ind;
    value_t *d_coo_val;

    if (coo_val.size() > 0x7FFFFFFF) {
        std::cerr << "Number of non-zeros exceeds 2^31-1, which is not supported by CUSPARSE COO format (and cusparse fails to report this)." << std::endl;
        return RETURN_ERROR;
    }

    CHECK_CALL(copy_vector_to_device(d_coo_row_ind, coo_row_ind));
    CHECK_CALL(copy_vector_to_device(d_coo_col_ind, coo_col_ind));
    CHECK_CALL(copy_vector_to_device(d_coo_val, coo_val));

    CHECK_CUSPARSE(cusparseCreateCoo(&coo_mat, header.nrows, header.ncols, coo_val.size(),
                      d_coo_row_ind, d_coo_col_ind, d_coo_val,
                      INDEX_T, CUSPARSE_INDEX_BASE_ZERO, VALUE_T));

    return 0;
}

int destroy_coo_matrix(cusparseSpMatDescr_t& coo_mat) {
    int64_t rows, cols, nnz;
    void *d_coo_row_ind, *d_coo_col_ind, *d_coo_val;
    cusparseIndexType_t itype;
    cusparseIndexBase_t ibase;
    cudaDataType dtype;
    cusparseCooGet(coo_mat, &rows, &cols, &nnz, &d_coo_row_ind, &d_coo_col_ind, &d_coo_val, &itype, &ibase, &dtype);
    CHECK_CUDA(cudaFree(d_coo_row_ind));
    CHECK_CUDA(cudaFree(d_coo_col_ind));
    CHECK_CUDA(cudaFree(d_coo_val));
    CHECK_CUSPARSE(cusparseDestroySpMat(coo_mat));
    return 0;
}

int prepare_csr_matrix(const fast_matrix_market::matrix_market_header& header, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, std::vector<index_t>& csr_row_ptr_trunc, size_t& size) {
    assert(csr_row_ptr.size() == header.nrows + 1);
    assert(csr_row_ptr_trunc.empty());
    csr_row_ptr_trunc = std::vector<index_t>(csr_row_ptr.begin(), csr_row_ptr.end());

    size = csr_row_ptr.size() * sizeof(index_t) + coo_val.size() * (sizeof(index_t) + sizeof(value_t));
    std::cerr << "CSR size breakdown: row_ptr_bytes=" << csr_row_ptr.size() * sizeof(index_t)
              << " col_ind_bytes=" << coo_val.size() * sizeof(index_t)
              << " value_bytes=" << coo_val.size() * sizeof(value_t)
              << " total_bytes=" << size << std::endl;
    return 0;
}

int create_csr_matrix(cusparseSpMatDescr_t& csr_mat, const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val) {
    assert(coo_col_ind.size() == coo_val.size());
    assert(csr_row_ptr.size() == header.nrows + 1);

    index_t *d_csr_row_ptr;
    index_t *d_csr_col_ind;
    value_t *d_csr_val;

    if (coo_val.size() > 0x7FFFFFFF) {
        std::cerr << "Number of non-zeros exceeds 2^31-1, which is not supported by CUSPARSE CSR format." << std::endl;
        return RETURN_ERROR;
    }

    CHECK_CALL(copy_vector_to_device(d_csr_row_ptr, csr_row_ptr));
    CHECK_CALL(copy_vector_to_device(d_csr_col_ind, coo_col_ind));
    CHECK_CALL(copy_vector_to_device(d_csr_val, coo_val));

    CHECK_CUSPARSE(cusparseCreateCsr(&csr_mat, header.nrows, header.ncols, coo_val.size(),
                      d_csr_row_ptr, d_csr_col_ind, d_csr_val, INDEX_T,
                      INDEX_T, CUSPARSE_INDEX_BASE_ZERO, VALUE_T));

    return 0;
}

int destroy_csr_matrix(cusparseSpMatDescr_t& csr_mat) {
    int64_t rows, cols, nnz;
    void *d_csr_row_ptr, *d_csr_col_ind, *d_csr_val;
    cusparseIndexType_t ictype, irtype;
    cusparseIndexBase_t ibase;
    cudaDataType dtype;
    cusparseCsrGet(csr_mat, &rows, &cols, &nnz, &d_csr_row_ptr, &d_csr_col_ind, &d_csr_val, &irtype, &ictype, &ibase, &dtype);
    CHECK_CUDA(cudaFree(d_csr_row_ptr));
    CHECK_CUDA(cudaFree(d_csr_col_ind));
    CHECK_CUDA(cudaFree(d_csr_val));
    CHECK_CUSPARSE(cusparseDestroySpMat(csr_mat));
    return 0;
}

int prepare_csc_matrix(const fast_matrix_market::matrix_market_header& header, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, size_t& size, std::vector<index_t>& csc_col_offsets, std::vector<index_t>& csc_row_ind, std::vector<value_t>& csc_val) {
    assert(csr_row_ptr.size() == header.nrows + 1);
    assert(coo_col_ind.size() == coo_val.size());
    assert(csc_col_offsets.empty());
    assert(csc_row_ind.empty());
    assert(csc_val.empty());

    if (header.ncols > std::numeric_limits<index_t>::max() - 1 || coo_val.size() > 0x7FFFFFFF) {
        std::cerr << "Matrix is too large for 32-bit cuSPARSE CSC indices." << std::endl;
        return RETURN_ERROR;
    }

    csc_col_offsets.assign((size_t)header.ncols + 1, 0);
    for (const index_t col : coo_col_ind) {
        if (col < 0 || col >= header.ncols) return RETURN_ERROR;
        csc_col_offsets[(size_t)col + 1]++;
    }
    std::partial_sum(csc_col_offsets.begin(), csc_col_offsets.end(), csc_col_offsets.begin());

    std::vector<index_t> next = csc_col_offsets;
    csc_row_ind.resize(coo_val.size());
    csc_val.resize(coo_val.size());
    for (index_t row = 0; row < header.nrows; row++) {
        for (size_t idx = csr_row_ptr[row]; idx < csr_row_ptr[(size_t)row + 1]; idx++) {
            const index_t col = coo_col_ind[idx];
            const index_t dest = next[col]++;
            csc_row_ind[dest] = row;
            csc_val[dest] = coo_val[idx];
        }
    }

    size = csc_col_offsets.size() * sizeof(index_t) + coo_val.size() * (sizeof(index_t) + sizeof(value_t));
    std::cerr << "CSC size breakdown: col_offsets_bytes=" << csc_col_offsets.size() * sizeof(index_t)
              << " row_ind_bytes=" << coo_val.size() * sizeof(index_t)
              << " value_bytes=" << coo_val.size() * sizeof(value_t)
              << " total_bytes=" << size << std::endl;
    return RETURN_SUCCESS;
}

int create_csc_matrix(cusparseSpMatDescr_t& csc_mat, const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& csc_col_offsets, const std::vector<index_t>& csc_row_ind, const std::vector<value_t>& csc_val) {
    assert(csc_col_offsets.size() == header.ncols + 1);
    assert(csc_row_ind.size() == csc_val.size());

    index_t *d_csc_col_offsets;
    index_t *d_csc_row_ind;
    value_t *d_csc_val;

    CHECK_CALL(copy_vector_to_device(d_csc_col_offsets, csc_col_offsets));
    CHECK_CALL(copy_vector_to_device(d_csc_row_ind, csc_row_ind));
    CHECK_CALL(copy_vector_to_device(d_csc_val, csc_val));

    CHECK_CUSPARSE(cusparseCreateCsc(&csc_mat, header.nrows, header.ncols, csc_val.size(),
                      d_csc_col_offsets, d_csc_row_ind, d_csc_val,
                      INDEX_T, INDEX_T, CUSPARSE_INDEX_BASE_ZERO, VALUE_T));

    return RETURN_SUCCESS;
}

int destroy_csc_matrix(cusparseSpMatDescr_t& csc_mat) {
    int64_t rows, cols, nnz;
    void *d_csc_col_offsets, *d_csc_row_ind, *d_csc_val;
    cusparseIndexType_t offset_type, index_type;
    cusparseIndexBase_t index_base;
    cudaDataType value_type;
    cusparseCscGet(csc_mat, &rows, &cols, &nnz, &d_csc_col_offsets, &d_csc_row_ind, &d_csc_val, &offset_type, &index_type, &index_base, &value_type);
    CHECK_CUDA(cudaFree(d_csc_col_offsets));
    CHECK_CUDA(cudaFree(d_csc_row_ind));
    CHECK_CUDA(cudaFree(d_csc_val));
    CHECK_CUSPARSE(cusparseDestroySpMat(csc_mat));
    return RETURN_SUCCESS;
}

int prepare_sell_matrix(const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& row_lengths, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, size_t& size, index_t slice_size, std::vector<index_t>& sell_slice_offsets, std::vector<index_t>& sell_col_ind, std::vector<value_t>& sell_val) {
    assert(sell_slice_offsets.empty());
    assert(sell_col_ind.empty());
    assert(sell_val.empty());

    assert(coo_col_ind.size() == coo_val.size());
    assert(row_lengths.size() == header.nrows);
    assert(csr_row_ptr.size() == header.nrows + 1);

    index_t slices = (header.nrows + slice_size - 1) / slice_size;

    sell_slice_offsets.reserve(slices + 1);
    sell_slice_offsets.push_back(0);
    size_t total_slice_length = 0;
    std::vector<index_t> slice_lengths; slice_lengths.reserve(slices);
    for (index_t slice = 0; slice < slices; slice++) {
        index_t start_of_slice = slice * slice_size;
        index_t end_of_slice = std::min((long)header.nrows, (long)(slice + 1) * slice_size);
        index_t slice_length = 0;
        for (index_t row = start_of_slice; row < end_of_slice; row++) slice_length = std::max(slice_length, row_lengths[row]);
    
        sell_slice_offsets.push_back(sell_slice_offsets.back() + slice_length * slice_size);
        slice_lengths.push_back(slice_length);
        total_slice_length += slice_length;
    }

    size = sell_slice_offsets.size() * sizeof(index_t) + total_slice_length * slice_size * (sizeof(index_t) + sizeof(value_t));

    CHECK_CALL(check_free_memory(size));

    sell_col_ind.resize(total_slice_length * slice_size);
    sell_val.resize(total_slice_length * slice_size);

    std::for_each(std::execution::par_unseq, counting_iterator(0), counting_iterator(slices), [&](index_t slice) {
        index_t start_of_slice = slice * slice_size;
        index_t end_of_slice = std::min((long)header.nrows, (long)(slice + 1) * slice_size);
        index_t slice_length = slice_lengths[slice];

        for (index_t slice_col = 0; slice_col < slice_length; slice_col++) {
            for (index_t row_pos = 0; row_pos < slice_size; row_pos++) {
                if ((start_of_slice + row_pos < end_of_slice) && (slice_col < row_lengths[start_of_slice + row_pos])) {
                    sell_col_ind[sell_slice_offsets[slice] + slice_col * slice_size + row_pos] = coo_col_ind[csr_row_ptr[start_of_slice + row_pos] + slice_col];
                    sell_val[sell_slice_offsets[slice] + slice_col * slice_size + row_pos] = coo_val[csr_row_ptr[start_of_slice + row_pos] + slice_col];
                } else {
                    sell_col_ind[sell_slice_offsets[slice] + slice_col * slice_size + row_pos] = -1;
                    sell_val[sell_slice_offsets[slice] + slice_col * slice_size + row_pos] = 0;
                }
            }
        }
    });

    return 0;
}

int create_sell_matrix(cusparseSpMatDescr_t& sell_mat, const fast_matrix_market::matrix_market_header& header,const std::vector<value_t>& coo_val, const std::vector<index_t>& sell_slice_offsets, const std::vector<index_t>& sell_col_ind, const std::vector<value_t>& sell_val, index_t slice_size) {
    index_t *d_sell_slice_offsets;
    index_t *d_sell_col_ind;
    value_t *d_sell_val;

    CHECK_CALL(copy_vector_to_device(d_sell_slice_offsets, sell_slice_offsets));
    CHECK_CALL(copy_vector_to_device(d_sell_col_ind, sell_col_ind));
    CHECK_CALL(copy_vector_to_device(d_sell_val, sell_val));

    CHECK_CUSPARSE(cusparseCreateSlicedEll(&sell_mat, header.nrows, header.ncols, coo_val.size(), sell_val.size(), slice_size,
                      d_sell_slice_offsets, d_sell_col_ind, d_sell_val, INDEX_T,
                      INDEX_T, CUSPARSE_INDEX_BASE_ZERO, VALUE_T));

    return 0;
}

int prepare_bsr_matrix(const fast_matrix_market::matrix_market_header& header, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, size_t& size, index_t row_block_size, index_t col_block_size, cusparseOrder_t order, std::vector<index_t>& bsr_row_offsets, std::vector<index_t>& bsr_col_ind, std::vector<value_t>& bsr_val) {
    assert(csr_row_ptr.size() == header.nrows + 1);
    assert(coo_col_ind.size() == coo_val.size());
    assert(bsr_row_offsets.empty());
    assert(bsr_col_ind.empty());
    assert(bsr_val.empty());

    if (row_block_size <= 0 || col_block_size <= 0) return RETURN_ERROR;
    if (header.nrows % row_block_size != 0 || header.ncols % col_block_size != 0) {
        std::cerr << "Skipping BSR rb=" << row_block_size
                  << " cb=" << col_block_size
                  << ": matrix dimensions are not divisible by the block shape." << std::endl;
        return RETURN_ERROR;
    }

    const index_t block_rows = header.nrows / row_block_size;
    const index_t block_cols = header.ncols / col_block_size;
    if (block_rows > std::numeric_limits<index_t>::max() - 1 || block_cols > std::numeric_limits<index_t>::max()) {
        return RETURN_ERROR;
    }

    bsr_row_offsets.reserve((size_t)block_rows + 1);
    bsr_row_offsets.push_back(0);
    bsr_col_ind.reserve(coo_val.size());
    std::vector<index_t> cols;
    for (index_t block_row = 0; block_row < block_rows; block_row++) {
        cols.clear();
        const index_t row_begin = block_row * row_block_size;
        const index_t row_end = row_begin + row_block_size;
        for (index_t row = row_begin; row < row_end; row++) {
            for (size_t idx = csr_row_ptr[row]; idx < csr_row_ptr[(size_t)row + 1]; idx++) {
                const index_t col = coo_col_ind[idx];
                if (col < 0 || col >= header.ncols) return RETURN_ERROR;
                cols.push_back(col / col_block_size);
            }
        }
        std::sort(cols.begin(), cols.end());
        cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
        const size_t block_nnz = bsr_col_ind.size() + cols.size();
        if (block_nnz > 0x7FFFFFFF) {
            std::cerr << "Skipping BSR rb=" << row_block_size
                      << " cb=" << col_block_size
                      << ": block nnz exceeds 32-bit cuSPARSE limits." << std::endl;
            return RETURN_ERROR;
        }
        bsr_col_ind.insert(bsr_col_ind.end(), cols.begin(), cols.end());
        bsr_row_offsets.push_back((index_t)bsr_col_ind.size());
    }

    const size_t block_nnz = bsr_col_ind.size();
    const size_t block_entries = (size_t)row_block_size * (size_t)col_block_size;
    if (block_entries != 0 && block_nnz > std::numeric_limits<size_t>::max() / block_entries) return RETURN_ERROR;
    const size_t value_count = block_nnz * block_entries;
    if (value_count > std::numeric_limits<size_t>::max() / sizeof(value_t)) return RETURN_ERROR;

    const size_t row_offset_bytes = bsr_row_offsets.size() * sizeof(index_t);
    const size_t col_ind_bytes = block_nnz * sizeof(index_t);
    const size_t value_bytes = value_count * sizeof(value_t);
    if (std::numeric_limits<size_t>::max() - row_offset_bytes < col_ind_bytes
        || std::numeric_limits<size_t>::max() - row_offset_bytes - col_ind_bytes < value_bytes) {
        return RETURN_ERROR;
    }
    size = row_offset_bytes + col_ind_bytes + value_bytes;
    CHECK_CALL(check_free_memory(size));

    bsr_val.assign(value_count, (value_t)0);

    for (index_t block_row = 0; block_row < block_rows; block_row++) {
        const auto cols_begin = bsr_col_ind.cbegin() + bsr_row_offsets[block_row];
        const auto cols_end = bsr_col_ind.cbegin() + bsr_row_offsets[(size_t)block_row + 1];
        const index_t row_begin = block_row * row_block_size;
        const index_t row_end = row_begin + row_block_size;
        for (index_t row = row_begin; row < row_end; row++) {
            const index_t local_row = row - row_begin;
            for (size_t idx = csr_row_ptr[row]; idx < csr_row_ptr[(size_t)row + 1]; idx++) {
                const index_t col = coo_col_ind[idx];
                const index_t block_col = col / col_block_size;
                const index_t local_col = col - block_col * col_block_size;
                const auto block_it = std::lower_bound(cols_begin, cols_end, block_col);
                if (block_it == cols_end || *block_it != block_col) return RETURN_ERROR;
                const size_t block_pos = (size_t)std::distance(cols_begin, block_it);
                const size_t block_index = (size_t)bsr_row_offsets[block_row] + block_pos;
                const size_t in_block_index = order == CUSPARSE_ORDER_ROW
                    ? (size_t)local_row * (size_t)col_block_size + (size_t)local_col
                    : (size_t)local_col * (size_t)row_block_size + (size_t)local_row;
                bsr_val[block_index * block_entries + in_block_index] += coo_val[idx];
            }
        }
    }

    std::cerr << "BSR size breakdown: rb=" << row_block_size
              << " cb=" << col_block_size
              << " order=" << (order == CUSPARSE_ORDER_ROW ? "row" : "col")
              << " block_nnz=" << block_nnz
              << " row_offsets_bytes=" << row_offset_bytes
              << " col_ind_bytes=" << col_ind_bytes
              << " value_bytes=" << value_bytes
              << " total_bytes=" << size << std::endl;
    return RETURN_SUCCESS;
}

int create_bsr_matrix(cusparseSpMatDescr_t& bsr_mat, const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& bsr_row_offsets, const std::vector<index_t>& bsr_col_ind, const std::vector<value_t>& bsr_val, index_t row_block_size, index_t col_block_size, cusparseOrder_t order) {
#if defined(CUSPARSE_VERSION) && CUSPARSE_VERSION >= 12100
    index_t *d_bsr_row_offsets;
    index_t *d_bsr_col_ind;
    value_t *d_bsr_val;

    CHECK_CALL(copy_vector_to_device(d_bsr_row_offsets, bsr_row_offsets));
    CHECK_CALL(copy_vector_to_device(d_bsr_col_ind, bsr_col_ind));
    CHECK_CALL(copy_vector_to_device(d_bsr_val, bsr_val));

    CHECK_CUSPARSE(cusparseCreateBsr(&bsr_mat, header.nrows / row_block_size, header.ncols / col_block_size, bsr_col_ind.size(),
                      row_block_size, col_block_size,
                      d_bsr_row_offsets, d_bsr_col_ind, d_bsr_val,
                      INDEX_T, INDEX_T, CUSPARSE_INDEX_BASE_ZERO, VALUE_T, order));

    return RETURN_SUCCESS;
#else
    (void)bsr_mat;
    (void)header;
    (void)bsr_row_offsets;
    (void)bsr_col_ind;
    (void)bsr_val;
    (void)row_block_size;
    (void)col_block_size;
    (void)order;
    std::cerr << "Skipping BSR: cusparseCreateBsr requires cuSPARSE 12.1 or newer." << std::endl;
    return RETURN_ERROR;
#endif
}

int destroy_bsr_matrix(cusparseSpMatDescr_t& bsr_mat) {
    CHECK_CUSPARSE(cusparseDestroySpMat(bsr_mat));
    return RETURN_SUCCESS;
}


int benchmark_cusparse(cusparseHandle_t& handle, value_t& alpha, value_t& beta, const cusparseSpMatDescr_t& spmat, const cusparseDnVecDescr_t& vec_desc, const cusparseDnVecDescr_t& res_desc, const cusparseDnVecDescr_t& scratch_res_desc, const size_t runs, double& kernel_time_seconds, cusparseSpMVAlg_t alg, const char* alg_name, bool use_preprocess) {
    size_t buffer_size;
    CHECK_CUSPARSE(cusparseSpMV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, spmat, vec_desc, &beta, res_desc, VALUE_T, alg, &buffer_size));
    std::cerr << "Allocating buffer of size: " << buffer_size
              << " for cuSPARSE alg " << alg_name << std::endl;

    void* d_buffer;
    CHECK_CUDA(cudaMalloc(&d_buffer, buffer_size));

    if (use_preprocess) {
        std::cerr << "Running cuSPARSE preprocess for alg " << alg_name << std::endl;
        CHECK_CUSPARSE(cusparseSpMV_preprocess(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, spmat, vec_desc, &beta, res_desc, VALUE_T, alg, d_buffer));
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    const size_t measured_runs = 1 + runs;

    {
        TimingContext timing("Launching 1 cold-start run + "
            + std::to_string(measured_runs) + " measured runs");

        cudaEvent_t start, stop;
        CHECK_CUDA(cudaEventCreate(&start));
        CHECK_CUDA(cudaEventCreate(&stop));

        CHECK_CUDA(cudaEventRecord(start));
        CHECK_CUSPARSE(cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, spmat, vec_desc, &beta, res_desc, VALUE_T, alg, d_buffer));
        CHECK_CUDA(cudaPeekAtLastError());
        CHECK_CUDA(cudaEventRecord(stop));
        CHECK_CUDA(cudaEventSynchronize(stop));
        float cold_start_ms;
        CHECK_CUDA(cudaEventElapsedTime(&cold_start_ms, start, stop));
        benchmark_runtime_set_cold_start_seconds(cold_start_ms / 1000.0);

        float elapsed_ms = 0.0f;
        size_t completed_runs = 0;
        for (size_t i = 0; i < measured_runs; i++) {
            CHECK_CUDA(cudaEventRecord(start));
            CHECK_CUSPARSE(cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, spmat, vec_desc, &beta, scratch_res_desc, VALUE_T, alg, d_buffer));
            CHECK_CUDA(cudaPeekAtLastError());
            CHECK_CUDA(cudaEventRecord(stop));
            CHECK_CUDA(cudaEventSynchronize(stop));
            float run_elapsed_ms;
            CHECK_CUDA(cudaEventElapsedTime(&run_elapsed_ms, start, stop));
            elapsed_ms += run_elapsed_ms;
            completed_runs++;
            if (benchmark_runtime_exceeded_cutoff_after_run(elapsed_ms / 1000.0, completed_runs)) {
                std::cerr << "Early stopping cuSPARSE " << alg_name
                          << (use_preprocess ? " preprocessed" : "")
                          << " after " << completed_runs << "/" << measured_runs
                          << " measured runs; elapsed " << elapsed_ms / 1000.0
                          << " seconds exceeded cutoff "
                          << benchmark_runtime_cutoff_seconds() << " seconds." << std::endl;
                break;
            }
        }

        CHECK_CUDA(cudaEventDestroy(start));
        CHECK_CUDA(cudaEventDestroy(stop));
        const double measured_elapsed_seconds = elapsed_ms / 1000.0;
        kernel_time_seconds = benchmark_runtime_estimated_full_seconds(measured_elapsed_seconds, completed_runs, measured_runs);
        const size_t average_runs = completed_runs == 0 ? 1 : completed_runs;
        std::cerr << "Kernel time for " << completed_runs << "/" << measured_runs
                  << " cuSPARSE " << alg_name
                  << (use_preprocess ? " preprocessed" : "")
                  << " spmv runs: "
                  << kernel_time_seconds << " seconds, average "
                  << measured_elapsed_seconds / average_runs
                  << " seconds, cold-start "
                  << benchmark_runtime_cold_start_seconds() << " seconds." << std::endl;
    }

    CHECK_CUDA(cudaFree(d_buffer));

    return 0;
}
