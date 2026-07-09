#ifndef CUDA_HELPERS_HPP
#define CUDA_HELPERS_HPP

#include <vector>

#include "table.h"
#include "check.hpp"

template<typename T>
int copy_vector_to_device(T*& d_vec, const std::vector<T>& vec) {
    CHECK_CUDA(cudaMalloc((void**)&d_vec, vec.size() * sizeof(T)));
    CHECK_CUDA(cudaMemcpy(d_vec, vec.data(), vec.size() * sizeof(T), cudaMemcpyHostToDevice));
    return 0;
}

template<typename T>
int copy_vector_from_device(std::vector<T>& vec, const T* d_vec) {
    CHECK_CUDA(cudaMemcpy(vec.data(), d_vec, vec.size() * sizeof(T), cudaMemcpyDeviceToHost));
    return 0;
}

template<typename entry_t>
int copy_decoding_table_to_device(decoding_table_t<entry_t>*& d_table, const decoding_table_t<entry_t>& table) {
    CHECK_CUDA(cudaMalloc((void**)&d_table, sizeof(decoding_table_t<entry_t>)));
    CHECK_CUDA(cudaMemcpy(d_table, table, sizeof(decoding_table_t<entry_t>), cudaMemcpyHostToDevice));
    return 0;
}

#endif // CUDA_HELPERS_HPP