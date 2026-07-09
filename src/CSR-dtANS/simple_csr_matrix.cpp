#include "CSR-dtANS/simple_csr_matrix.hpp"

#include <cassert>
#include <iostream>
#include <limits>

#include "CUDA/cuda_helpers.hpp"
#include "check.hpp"
#include "return_codes.h"

int prepare_simple_csr_matrix(
    const fast_matrix_market::matrix_market_header& header,
    const std::vector<size_t>& csr_row_ptr,
    const std::vector<index_t>& coo_col_ind,
    const std::vector<value_t>& coo_val,
    size_t& size,
    std::vector<index_t>& csr_row_ptr_trunc
) {
    assert(csr_row_ptr.size() == (size_t)(header.nrows + 1));
    assert(coo_col_ind.size() == coo_val.size());
    assert(csr_row_ptr_trunc.empty());

    if (header.nrows > std::numeric_limits<index_t>::max()) {
        std::cerr << "Simple CSR requires nrows to fit index_t, got "
                  << header.nrows << std::endl;
        return RETURN_ERROR;
    }
    if (csr_row_ptr.back() > std::numeric_limits<index_t>::max()) {
        std::cerr << "Simple CSR requires nnz to fit index_t row pointers, got "
                  << csr_row_ptr.back() << std::endl;
        return RETURN_ERROR;
    }

    csr_row_ptr_trunc.reserve(csr_row_ptr.size());
    for (const size_t row_ptr : csr_row_ptr) {
        csr_row_ptr_trunc.push_back((index_t)row_ptr);
    }

    size = csr_row_ptr_trunc.size() * sizeof(index_t)
        + coo_col_ind.size() * sizeof(index_t)
        + coo_val.size() * sizeof(value_t);

    std::cerr << "simple CSR size breakdown: row_ptr_bytes="
              << csr_row_ptr_trunc.size() * sizeof(index_t)
              << " col_ind_bytes=" << coo_col_ind.size() * sizeof(index_t)
              << " val_bytes=" << coo_val.size() * sizeof(value_t)
              << " total_bytes=" << size
              << std::endl;

    return RETURN_SUCCESS;
}

int create_simple_csr_matrix(
    simple_csr_spmat_t& simple_csr_mat,
    const std::vector<index_t>& csr_row_ptr_trunc,
    const std::vector<index_t>& coo_col_ind,
    const std::vector<value_t>& coo_val
) {
    assert(!csr_row_ptr_trunc.empty());
    assert(coo_col_ind.size() == coo_val.size());
    assert((size_t)csr_row_ptr_trunc.back() == coo_col_ind.size());

    index_t* d_row_ptr;
    CHECK_CALL(copy_vector_to_device(d_row_ptr, csr_row_ptr_trunc));

    index_t* d_col_ind;
    CHECK_CALL(copy_vector_to_device(d_col_ind, coo_col_ind));

    value_t* d_val;
    CHECK_CALL(copy_vector_to_device(d_val, coo_val));

    simple_csr_mat = simple_csr_spmat_t {
        .d_row_ptr = d_row_ptr,
        .d_col_ind = d_col_ind,
        .d_val = d_val,
        .nrows = (index_t)(csr_row_ptr_trunc.size() - 1),
        .nnz = coo_col_ind.size()
    };

    return RETURN_SUCCESS;
}

int destroy_simple_csr_matrix(simple_csr_spmat_t& simple_csr_mat) {
    CHECK_CUDA(cudaFree(simple_csr_mat.d_row_ptr));
    CHECK_CUDA(cudaFree(simple_csr_mat.d_col_ind));
    CHECK_CUDA(cudaFree(simple_csr_mat.d_val));
    return RETURN_SUCCESS;
}
