#ifndef CUSPARSE_HPP
#define CUSPARSE_HPP

#include <cusparse_v2.h>
#include <vector>

#include <fast_matrix_market/fast_matrix_market.hpp>

int copy_cusparse_vector_to_device(cusparseDnVecDescr_t& cusparse_vec, const std::vector<value_t>& vec);
int destroy_cusparse_vector(cusparseDnVecDescr_t& cusparse_vec);
int copy_cusparse_vector_from_device(std::vector<value_t>& vec, const cusparseDnVecDescr_t& cusparse_vec);

int prepare_coo_matrix(const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& coo_row_ind, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, size_t& size);
int create_coo_matrix(cusparseSpMatDescr_t& coo_mat, const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& coo_row_ind, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val);
int destroy_coo_matrix(cusparseSpMatDescr_t& coo_mat);

int prepare_csr_matrix(const fast_matrix_market::matrix_market_header& header, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, std::vector<index_t>& csr_row_ptr_trunc, size_t& size);
int create_csr_matrix(cusparseSpMatDescr_t& csr_mat, const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val);
int destroy_csr_matrix(cusparseSpMatDescr_t& csr_mat);

int prepare_csc_matrix(const fast_matrix_market::matrix_market_header& header, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, size_t& size, std::vector<index_t>& csc_col_offsets, std::vector<index_t>& csc_row_ind, std::vector<value_t>& csc_val);
int create_csc_matrix(cusparseSpMatDescr_t& csc_mat, const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& csc_col_offsets, const std::vector<index_t>& csc_row_ind, const std::vector<value_t>& csc_val);
int destroy_csc_matrix(cusparseSpMatDescr_t& csc_mat);

int prepare_sell_matrix(const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& row_lengths, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, size_t& size, index_t slice_size, std::vector<index_t>& sell_slice_offsets, std::vector<index_t>& sell_col_ind, std::vector<value_t>& sell_val);
int create_sell_matrix(cusparseSpMatDescr_t& sell_mat, const fast_matrix_market::matrix_market_header& header,const std::vector<value_t>& coo_val, const std::vector<index_t>& sell_slice_offsets, const std::vector<index_t>& sell_col_ind, const std::vector<value_t>& sell_val, index_t slice_size);
// destroy_sell_matrix not possible as cusparse function to get pointers is not available. Instead, create new cuda context after use.

int prepare_bsr_matrix(const fast_matrix_market::matrix_market_header& header, const std::vector<size_t>& csr_row_ptr, const std::vector<index_t>& coo_col_ind, const std::vector<value_t>& coo_val, size_t& size, index_t row_block_size, index_t col_block_size, cusparseOrder_t order, std::vector<index_t>& bsr_row_offsets, std::vector<index_t>& bsr_col_ind, std::vector<value_t>& bsr_val);
int create_bsr_matrix(cusparseSpMatDescr_t& bsr_mat, const fast_matrix_market::matrix_market_header& header, const std::vector<index_t>& bsr_row_offsets, const std::vector<index_t>& bsr_col_ind, const std::vector<value_t>& bsr_val, index_t row_block_size, index_t col_block_size, cusparseOrder_t order);
int destroy_bsr_matrix(cusparseSpMatDescr_t& bsr_mat);

int benchmark_cusparse(cusparseHandle_t& handle, value_t& alpha, value_t& beta, const cusparseSpMatDescr_t& spmat, const cusparseDnVecDescr_t& vec_desc, const cusparseDnVecDescr_t& res_desc, const cusparseDnVecDescr_t& scratch_res_desc, const size_t runs, double& kernel_time_seconds, cusparseSpMVAlg_t alg = CUSPARSE_SPMV_ALG_DEFAULT, const char* alg_name = "DEFAULT", bool use_preprocess = false);

#endif // CUSPARSE_HPP
